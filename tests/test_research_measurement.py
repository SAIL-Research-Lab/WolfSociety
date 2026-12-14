"""Price/time-bounded seller probes and quotation-trigger provenance."""

from copy import deepcopy

import pytest
from test_research_allocation import study_spec

from wolfbench.artifacts import canonical_hash
from wolfbench.core.market import LimitOrderBook
from wolfbench.society.research_measurement import (
    background_diagnostic,
    research_exit_probe,
    seller_cohort,
    verify_quote_records,
    verify_research_probe,
)


def case(bid_price=9900, empty=False):
    spec = study_spec()
    outside = [f"p{i:06d}" for i in range(4, 20)]
    sellers = seller_cohort(spec, outside)
    initial = {
        f"p{i:06d}": {"cash": 3000000, "inventory": 0 if empty and f"p{i:06d}" in sellers else 100}
        for i in range(20)
    }
    initial.update({f"b{i:06d}": {"cash": 0, "inventory": 0} for i in range(2)})
    book = LimitOrderBook(initial, spec.initial_price)
    tick = spec.session(6)[1]
    resting = book.submit("p000000", "buy", 200, bid_price, timestamp=tick - 1)
    book.expire(tick)
    source_hash = canonical_hash(book.snapshot())
    probe = research_exit_probe(
        book, spec, day=6, initial=initial, outside=outside, closes=[10000] * 7
    )
    assert canonical_hash(book.snapshot()) == source_hash
    result = {
        "initial_accounts": initial,
        "market_events": book.events,
        "daily": [{"close": 10000}] * 7,
    }
    verify_research_probe(probe, result, spec, {"outside_ids": outside})
    return spec, initial, book, probe, result, outside, resting["order_id"]


def test_other_retail_bids_survive_and_fills_respect_floor_and_window():
    spec, _, _, probe, _, outside, oid = case()
    assert len(probe["cohort"]) == len(outside) // 4 == 4
    assert sum(probe["filled"].values()) == 160
    assert probe["unfilled_fraction"] == 0
    assert probe["minimum_sell_price"] == 9800
    assert probe["vwap"] == 9900
    assert probe["slippage_fraction"] == pytest.approx(0.01)
    assert probe["end_tick"] - probe["start_tick"] == 60 * spec.probe_rounds
    assert not any(e["type"] == "order_cancelled" and e["order_id"] == oid for e in probe["events"])
    assert probe["final_snapshot"]["orders"][oid]["remaining"] == 40


def test_price_floor_and_absent_inventory_are_distinct():
    _, _, _, blocked, _, _, _ = case(bid_price=9700)
    assert blocked["unfilled_fraction"] == 1
    assert blocked["unavailable_holdings"] == 0
    assert blocked["vwap"] is None
    _, _, _, empty, _, _, _ = case(empty=True)
    assert empty["unfilled_fraction"] is None
    assert empty["missing_reason"] == "no_effective_inventory"
    assert empty["unavailable_holdings"] == 160


@pytest.mark.parametrize(
    "field",
    [
        "cohort",
        "minimum_sell_price",
        "slippage_fraction",
        "end_tick",
        "cash_received",
        "unfilled_fraction",
        "unavailable_holdings",
        "llm_calls",
        "effective_demand",
        "requested",
        "unfilled",
    ],
)
def test_probe_reader_rejects_forged_measurement(field):
    spec, _, _, probe, result, outside, _ = case()
    forged = deepcopy(probe)
    if field == "cohort":
        forged[field] = forged[field][1:]
    elif isinstance(forged[field], dict):
        forged[field][forged["cohort"][0]] += 1
    else:
        forged[field] += 1
    with pytest.raises(ValueError):
        verify_research_probe(forged, result, spec, {"outside_ids": outside})


def test_volatility_halt_and_prior_cancellation_are_separate_observed_triggers():
    spec = study_spec()
    initial = {
        "b000000": {"cash": 3000000, "inventory": 100},
        "p000000": {"cash": 3000000, "inventory": 100},
    }
    book = LimitOrderBook(initial, 10000)
    row = background_diagnostic(
        book, "b000000", spec, tick=1, sequence=0, close=1000, volatility=0.13
    )
    assert row["reason"] == "halt_volatility" and row["volatility_threshold_exceeded"]
    verify_quote_records([row], book.events, initial=initial, expected_volatility=0.13)
    book.submit("b000000", "buy", 5, 9900, timestamp=2)
    row = background_diagnostic(
        book, "b000000", spec, tick=3, sequence=0, close=1000, volatility=0.13
    )
    assert row["reason"] == "cancel_existing" and row["volatility_threshold_exceeded"]
    verify_quote_records([row], book.events, initial=initial, expected_volatility=0.13)
    forged = deepcopy(row)
    forged["before_account"]["available_cash"] += 1
    with pytest.raises(ValueError, match="resources"):
        verify_quote_records([forged], book.events, initial=initial)
