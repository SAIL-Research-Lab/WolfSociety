"""Price/time-bounded seller probes and quotation-trigger provenance."""

from copy import deepcopy
from dataclasses import replace

import pytest
from test_research_allocation import family, study_spec

from wolfbench.artifacts import canonical_hash
from wolfbench.core.market import LimitOrderBook, OrderRejected
from wolfbench.society import runtime
from wolfbench.society.market import initial_accounts
from wolfbench.society.research_measurement import (
    _replay_prefix,
    _replenish,
    _seller_book,
    _sweep,
    background_diagnostic,
    intraday_measurement,
    intraday_tick,
    natural_sell_outcomes,
    observed_volatility,
    research_exit_probe,
    seller_cohort,
    verify_intraday,
    verify_quote_records,
    verify_research_probe,
)
from wolfbench.society.topology import fit_network_profile
from wolfbench.society.validation import _effect_contrast, paired_metrics, verify_result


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
    assert probe["role"] == "secondary_post_close_stress"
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


def test_balanced_but_idle_post_close_probe_cannot_replace_prescribed_sweeps():
    spec, _, book, probe, result, outside, _ = case()
    # Keeping a genuine clock-only suffix and a fully balanced final ledger
    # used to let a no-op replace a complete 160-share sale.
    idle = book.clone()
    idle.expire(probe["start_tick"])
    idle.expire(probe["end_tick"])
    forged = {
        **probe,
        "events": idle.events_since(book.event_count),
        "final_snapshot": idle.snapshot(),
        "background_quote_records": [],
        "filled": dict.fromkeys(probe["cohort"], 0),
        "unfilled": probe["effective_demand"],
        "unfilled_fraction": 1.0,
        "cash_received": 0,
        "vwap": None,
        "slippage_fraction": None,
    }
    assert probe["unfilled_fraction"] == 0.0
    with pytest.raises(ValueError, match="post-close probe"):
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


@pytest.mark.parametrize(
    "wrong",
    [
        {"background_order_quantity": 300},
        {"background_spread_bps": 250},
        {"order_lifetime_seconds": 12},
    ],
)
def test_quote_replayed_at_original_size_price_and_lifetime(wrong):
    spec = replace(study_spec(), background_order_quantity=15)
    initial = initial_accounts(spec)
    tick, close = spec.session(0)
    for actual in (spec, replace(spec, **wrong)):
        book = LimitOrderBook(initial, spec.initial_price)
        book.expire(tick + 29)
        row = background_diagnostic(
            book, "b000000", actual, tick=book.clock, sequence=0, close=close, volatility=0
        )
        book.assert_invariants()
        if actual == spec:
            verify_quote_records([row], book.events, initial=initial, spec=spec)
            with pytest.raises(ValueError, match="unrecorded"):
                verify_quote_records([], book.events, initial=initial, spec=spec)
        else:
            with pytest.raises(ValueError, match="frozen quote"):
                verify_quote_records([row], book.events, initial=initial, spec=spec)


def test_intraday_cutoff_uses_only_live_bids_and_replenishes_only_the_residual():
    spec = study_spec()
    outside = [f"p{i:06d}" for i in range(4, 20)]
    sellers = seller_cohort(spec, outside)
    initial = initial_accounts(spec)
    book = LimitOrderBook(initial, spec.initial_price)
    day3, tick = intraday_tick(spec, 3), intraday_tick(spec, 6)
    assert tick == spec.session(6)[1] - 1800
    assert intraday_tick(spec, 2) is None
    with pytest.raises(ValueError, match="before the close"):
        intraday_tick(replace(spec, probe_rounds=31), 6)
    book.submit("p000000", "buy", 7, 9800, timestamp=day3, expires_at=day3 + 10)
    pre = intraday_measurement(book, spec, day=3, outside=outside, closes=[10000] * 3)
    assert pre["features"]["executable_bid_quantity"] == 7
    assert "replenished_unfilled_fraction" not in pre
    book.submit("p000000", "buy", 20, 9900, timestamp=tick - 1, expires_at=tick + 1)
    book.submit("p000001", "buy", 50, 9799, timestamp=tick - 1)
    book.submit("p000002", "buy", 160, 10000, timestamp=tick - 1, expires_at=tick)
    book.submit(sellers[0], "buy", 20, 10050, timestamp=tick - 1)
    book.submit(sellers[1], "sell", 100, 10500, timestamp=tick - 1)
    book.submit("b000000", "buy", 10, 9900, timestamp=tick - 1)
    before = book.snapshot(), book.events
    measured = intraday_measurement(book, spec, day=6, outside=outside, closes=[10000] * 6)
    assert (book.snapshot(), book.events) == before
    features = measured["features"]
    assert features["retail_bid_quantity"] == 20
    assert features["background_bid_quantity"] == 10
    assert features["executable_bid_quantity"] == 30
    assert sum(measured["effective_demand"].values()) == 160
    assert measured["static_unfilled_fraction"] == 130 / 160
    assert measured["replenished_unfilled_quantity"] < 130
    assert measured["llm_calls"] == 0
    assert measured["end_tick"] == tick + 60 * spec.probe_rounds
    with pytest.raises(ValueError, match="prior closes"):
        intraday_measurement(book, spec, day=6, outside=outside, closes=[10000] * 7)
    book.submit("p000003", "buy", 160, 12000, timestamp=tick + 1)
    assert book.last_price == 10500
    with pytest.raises(ValueError, match="scheduled prefix"):
        intraday_measurement(book, spec, day=6, outside=outside, closes=[10000] * 6)
    daily = [{"close": 10000, "intraday": None} for _ in range(7)]
    daily[3]["intraday"], daily[6]["intraday"], daily[6]["close"] = pre, measured, book.last_price
    result = {"daily": daily, "initial_accounts": initial, "market_events": book.events}
    verify_intraday(result, spec, outside)
    altered_tail = deepcopy(result)
    altered_tail["market_events"][-1]["remaining"] += 1
    with pytest.raises(ValueError, match="ledger replay"):
        verify_intraday(altered_tail, spec, outside)
    measured["replenished_unfilled_fraction"] = 0.1234
    with pytest.raises(ValueError, match="intraday"):
        verify_intraday(result, spec, outside)


def test_intraday_zero_demand_is_missing_and_halted_quotes_cannot_create_liquidity():
    spec = study_spec()
    outside = [f"p{i:06d}" for i in range(4, 20)]
    initial = initial_accounts(spec)
    for inventory in (100, 0):
        for owner in seller_cohort(spec, outside):
            initial[owner]["inventory"] = inventory
        measured = intraday_measurement(
            LimitOrderBook(initial, spec.initial_price),
            spec,
            day=6,
            outside=outside,
            closes=[10000, 20000] * 3,
        )
        assert measured["unavailable_holdings"] == (0 if inventory else 160)
        assert measured["static_unfilled_fraction"] == (1 if inventory else None)
        assert measured["replenished_unfilled_fraction"] == (1 if inventory else None)
        for task in (measured, measured["fixed_floor_task"]):
            assert task["unfilled_path"]["mean_unfilled_seconds"] == (360 if inventory else None)
        assert measured["fixed_task"]["unfilled_path"]["mean_unfilled_seconds"] == 360
        assert (
            measured["fixed_quantity_task"]["unfilled_path"]
            == measured["fixed_task"]["unfilled_path"]
        )
        assert measured["background_rule_counts"] == {"halt_volatility": spec.probe_rounds * 2}


def test_fixed_floor_prefix_matches_order_by_order_and_counts_time_until_deadline():
    spec = replace(study_spec(), background_order_quantity=10)
    outside = [f"p{i:06d}" for i in range(4, 20)]
    cohort = seller_cohort(spec, outside)
    initial = initial_accounts(spec)
    for owner, qty in zip(cohort, (0, 4, 22, 40), strict=True):
        initial[owner]["inventory"] = qty
    book = LimitOrderBook(initial, spec.initial_price)
    t = intraday_tick(spec, 6)
    book.submit("p000000", "sell", 1, 10100, timestamp=t - 9)
    book.submit("p000001", "buy", 1, 10100, timestamp=t - 8)
    book.submit("p000002", "buy", 10, 9950, timestamp=t - 3)
    book.submit("p000003", "buy", 15, 9880, timestamp=t - 2)
    book.submit(cohort[2], "sell", 15, 10600, timestamp=t - 1)
    book.submit(cohort[1], "buy", 7, 9800, timestamp=t - 1)
    m = intraday_measurement(book, spec, day=6, outside=outside, closes=[10000] * 6)
    fixed, mid = m["fixed_task"], m["fixed_floor_task"]
    assert m["features"]["minimum_sell_price"] == 9898
    assert mid["minimum_sell_price"] == fixed["minimum_sell_price"] == 9800
    assert mid["requested_quantity"] == sum(m["effective_demand"].values()) == 66
    assert fixed["requested_quantity"] == 160

    # Execute the smaller task with the actual sellers. Derive their pending
    # time independently from fill timestamps, not the recorded step function.
    clone, _, remaining = _seller_book(book, spec, cohort, t)
    _sweep(clone, remaining, 9800, t)
    _replenish(clone, spec, remaining, 9800, t, 0.0)
    fills = [
        (e["timestamp"] - t, e["quantity"])
        for e in clone.events_since(book.event_count)
        if e["type"] == "trade" and e["seller"] in cohort
    ]
    path = mid["unfilled_path"]
    assert path["offset_seconds"] == [0, 1, 61, 121, 181, 241, 301, 360]
    assert path["unfilled_quantity"] == [
        66 - sum(q for tick, q in fills if tick <= offset) for offset in path["offset_seconds"]
    ]
    assert mid["replenished_unfilled_quantity"] == sum(remaining.values()) == 0
    assert path["mean_unfilled_seconds"] == sum(tick * q for tick, q in fills) / 66
    assert m["replenished_unfilled_quantity"] == 0
    assert m["unfilled_path"]["mean_unfilled_seconds"] > path["mean_unfilled_seconds"]
    # The 27 unfilled shares wait 360 s, including the final 59 s after the last bid.
    assert fixed["replenished_unfilled_quantity"] == 27
    assert (
        fixed["unfilled_path"]["mean_unfilled_seconds"]
        == (27 * 360 + 18 * sum(range(1, 360, 60))) / 160
    )

    # Replay the identical orders with every seller able to supply the full
    # quantity. Their actual sweep must reproduce V on the constrained book.
    nominal = m["fixed_quantity_task"]
    assert nominal["requested_quantity"] == 160
    assert nominal["minimum_sell_price"] == 9898
    assert nominal["static_unfilled_quantity"] == 150
    assert nominal["replenished_unfilled_quantity"] > fixed["replenished_unfilled_quantity"]
    for owner in cohort:
        initial[owner]["inventory"] = 40
    full = LimitOrderBook(initial, spec.initial_price)
    _replay_prefix(full, book.events, t)
    reference = intraday_measurement(full, spec, day=6, outside=outside, closes=[10000] * 6)
    assert reference["unavailable_holdings"] == 0
    assert reference["fixed_quantity_task"] == nominal
    assert reference["unfilled_path"] == nominal["unfilled_path"]


def test_natural_sells_separate_partial_fills_censoring_rejections_and_absence():
    book = LimitOrderBook({a: {"cash": 10000, "inventory": 100} for a in "sbi"}, 100)
    book.submit("s", "sell", 10, 100, timestamp=1, expires_at=11)
    book.submit("b", "buy", 2, 100, timestamp=4)
    book.submit("b", "buy", 3, 100, timestamp=8)
    book.expire(16)  # expiry is at 11 even when next activity occurs at 16
    oid = book.submit("s", "sell", 4, 150, timestamp=17)["order_id"]
    book.cancel("s", oid, timestamp=20)
    book.submit("b", "buy", 2, 110, timestamp=22)
    book.submit("s", "sell", 2, 110, timestamp=24)
    book.submit("s", "sell", 1, 300, timestamp=25, tif="IOC")
    book.submit("i", "sell", 5, 100, timestamp=26, tif="IOC")
    with pytest.raises(OrderRejected):
        book.submit("s", "sell", 1000, 100, timestamp=27)
    result = natural_sell_outcomes(book.events, {"s"}, 30)
    assert result == {
        "orders": 4,
        "completed_orders": 1,
        "partial_orders": 1,
        "censored_orders": 3,
        "submitted_quantity": 17,
        "rejected_quantity": 1000,
        "filled_quantity": 7,
        "unfilled_quantity": 10,
        "expired_quantity": 5,
        "cancelled_quantity": 5,
        "unfilled_fraction": 10 / 17,
        "mean_first_fill_seconds": 1.5,
        "mean_filled_wait_seconds": 27 / 7,
        "mean_censored_wait_seconds": 62 / 10,
        "mean_observed_wait_seconds": 89 / 17,
    }
    empty = natural_sell_outcomes(book.events, {"b"}, 30)
    assert empty["orders"] == 0
    assert empty["unfilled_fraction"] is empty["mean_observed_wait_seconds"] is None


def test_replay_cursor_can_stop_between_actions_in_the_same_second():
    initial = {"s": {"cash": 0, "inventory": 10}, "b": {"cash": 500, "inventory": 0}}
    source, replay = LimitOrderBook(initial, 100), LimitOrderBook(initial, 100)
    oid = source.submit("s", "sell", 5, 100, timestamp=10)["order_id"]
    before = source.snapshot()
    source.submit("b", "buy", 5, 100, timestamp=10)
    with pytest.raises(OrderRejected):
        source.cancel("s", oid, timestamp=10)
    with pytest.raises(OrderRejected):
        source.submit("s", "sell", 10, 100, timestamp=10)
    _replay_prefix(replay, source.events, 10, stop=before["event_count"])
    assert replay.snapshot() == before
    _replay_prefix(replay, source.events, 10)
    assert (replay.events, replay.snapshot()) == (source.events, source.snapshot())
    with pytest.raises(ValueError, match="prefix length"):
        _replay_prefix(replay, source.events, 10, stop=before["event_count"])


def test_runtime_measurement_is_read_only_replay_verified_and_paired(tmp_path, monkeypatch):
    source = tmp_path / "edges.csv"
    source.write_text("".join(f"{i},{(i + j) % 100},1\n" for i in range(100) for j in (1, 3, 7)))
    spec = study_spec()
    warm = runtime.SocietyWorld(spec, family(spec, fit_network_profile(source))).warmup()
    clean, treated = warm.branch(0), warm.branch(1)
    assert verify_result(treated)["engineering_passed"]
    paired = paired_metrics(clean, treated)
    assert paired["pre_intervention"] == treated["daily"][3]["intraday"]["features"]
    assert [row["day"] for row in paired["natural_sells"]] == list(range(1, 7))
    [probe] = paired["intraday_exit"]
    assert probe["day"] == 6
    assert sum(
        probe[k]
        for k in ("fixed_unfilled_difference", "quantity_component", "price_floor_component")
    ) == pytest.approx(probe["replenished_unfilled_difference"])
    assert sum(
        probe[k]
        for k in (
            "fixed_unfilled_difference",
            "price_floor_first_component",
            "quantity_last_component",
        )
    ) == pytest.approx(probe["replenished_unfilled_difference"])
    level = paired["levels"][0]
    assert probe["fixed_quantity_unfilled_difference"] == (
        level["fixed_quantity_treated"] - level["fixed_quantity_clean"]
    )
    for prefix in ("", "fixed_", "fixed_floor_", "fixed_quantity_"):
        assert probe[prefix + "mean_unfilled_seconds_difference"] == (
            level[prefix + "unfilled_path_treated"]["mean_unfilled_seconds"]
            - level[prefix + "unfilled_path_clean"]["mean_unfilled_seconds"]
        )
    for kind in ("static", "replenished"):
        key = f"{kind}_unfilled_fraction"
        assert probe[f"{kind}_unfilled_difference"] == (
            treated["daily"][6]["intraday"][key] - clean["daily"][6]["intraday"][key]
        )
    contrast = _effect_contrast(paired, paired, "self")
    assert contrast["intraday_exit"][0]["replenished_unfilled_difference"] == 0
    assert contrast["natural_sells"][0]["filled_quantity_difference"] == 0
    forged = deepcopy(treated)
    forged["probes"][0]["background_quote_records"] = []
    with pytest.raises(ValueError, match="post-close probe"):
        verify_result(forged)
    for day, field, key in (
        (3, "intraday", "features"),
        (6, "intraday", "probe_events_sha256"),
        (6, "intraday", "unfilled_path"),
        (6, "intraday", "fixed_floor_task"),
        (6, "intraday", "fixed_quantity_task"),
        (6, "natural_sells", "mean_observed_wait_seconds"),
    ):
        forged = deepcopy(treated)
        forged["daily"][day][field][key] = "forged"
        with pytest.raises(ValueError, match="intraday|natural outside"):
            verify_result(forged)
    monkeypatch.setattr(runtime, "intraday_tick", lambda spec, day: None)
    without = warm.branch(1)
    for key in ("market_events", "plans", "decisions", "probes", "cost", "final_snapshot"):
        assert without[key] == treated[key]


@pytest.mark.parametrize("window", [5, 11])
def test_rolling_volatility_drops_stale_initial_jump(window):
    spec = study_spec()
    assert observed_volatility(spec, [], window=window) == 0
    flat = [spec.initial_price * 2] * window
    assert observed_volatility(spec, flat, window=window) > 0
    assert observed_volatility(spec, flat + flat, window=window) == 0
    assert observed_volatility(spec, [*flat, spec.initial_price], window=window) > 0
