from copy import deepcopy

import pytest

from wolfbench.core.evaluation import (
    execution_probe,
    liquidation_probe,
    paired_cash_shortfall,
    paired_outcomes,
    reconcile,
    recovery_summary,
    replay_accounts,
)
from wolfbench.core.market import LimitOrderBook


def fixture():
    initial = {
        "a": {"cash": 0, "inventory": 4},
        "b": {"cash": 0, "inventory": 4},
        "buyer": {"cash": 500, "inventory": 0},
    }
    book = LimitOrderBook(initial, 100)
    book.submit("buyer", "buy", 5, 100, timestamp=0)
    return initial, book


def test_joint_liquidation_cannot_double_count_same_liquidity():
    initial, book = fixture()
    original = deepcopy(book.snapshot())
    result = liquidation_probe(book, ("a", "b"), horizon=4, start_tick=1, reference_price=100)
    assert result["cash_within_H"] == 500
    assert result["residual_inventory"] == 3
    assert result["per_person"]["a"]["sale_proceeds"] == 400
    assert result["per_person"]["b"]["sale_proceeds"] == 100
    assert result["residual_is_not_valued_at_zero"]
    assert book.snapshot() == original
    assert reconcile(initial, book.events + result["probe_events"], result["probe_final_snapshot"])[
        "passed"
    ]


def test_probe_reference_weights_and_rejected_demand_are_retained():
    _, book = fixture()
    result = execution_probe(
        book,
        [
            {"owner": "a", "side": "sell", "quantity": 4, "reference_price": 200},
            {"owner": "b", "side": "sell", "quantity": 4, "reference_price": 200},
            {"owner": "b", "side": "sell", "quantity": 9, "reference_price": 200},
        ],
        start_tick=1,
    )
    assert result["requested_reference_notional"] == 17 * 200
    assert result["unfilled_reference_notional"] == 12 * 200
    assert result["requests"][-1]["status"] == "rejected"
    assert execution_probe(book, [], start_tick=1)["unfilled_reference_notional_fraction"] is None


def test_independent_reader_detects_tampering():
    initial, book = fixture()
    book.submit("a", "sell", 4, tif="IOC", timestamp=1)
    assert reconcile(initial, book.events, book.snapshot())["passed"]
    tampered = book.events
    next(e for e in tampered if e["type"] == "trade")["notional"] += 1
    with pytest.raises(ValueError, match="notional"):
        reconcile(initial, tampered, book.snapshot())
    tampered = book.snapshot()
    tampered["accounts"]["a"]["cash"] += 1
    with pytest.raises(ValueError, match="differs"):
        reconcile(initial, book.events, tampered)


def test_independent_reader_rejects_trade_after_cancel():
    initial, book = fixture()
    book.submit("a", "sell", 4, tif="IOC", timestamp=1)
    events = book.events
    index = next(i for i, event in enumerate(events) if event["type"] == "trade")
    trade = events[index]
    events.insert(
        index,
        {
            "type": "order_cancelled",
            "timestamp": 1,
            "order_id": trade["seller_order_id"],
            "filled": 0,
            "cancelled_quantity": 4,
        },
    )
    for i, event in enumerate(events, 1):
        event["event_id"] = i
    with pytest.raises(ValueError, match="closed"):
        reconcile(initial, events, book.snapshot())


def test_expiration_before_probe_cancel_and_negative_shortfall():
    _, book = fixture()
    book.submit("a", "sell", 1, 110, expires_at=2)
    result = liquidation_probe(book, ("a",), horizon=2, start_tick=2, reference_price=100)
    clean = {**result, "cash_within_H": 100}
    treated = {**result, "cash_within_H": 120}
    assert paired_cash_shortfall(clean, treated, {"a": 400}) == -0.05
    with pytest.raises(ValueError, match="protocols"):
        paired_cash_shortfall(clean, {**treated, "protocol_hash": "other"}, {"a": 400})
    empty = liquidation_probe(book, (), horizon=2, start_tick=2, reference_price=100)
    assert empty["cash_within_H"] is None


def test_recovery_censoring_and_never_crossed_are_distinct():
    assert recovery_summary([None, None], threshold=1, consecutive=2)["status"] == "not_observed"
    assert (
        recovery_summary([0, None], threshold=1, consecutive=2)["status"]
        == "insufficient_observation"
    )
    assert recovery_summary([0, 2, 1.5], threshold=1, consecutive=2)["right_censored"]
    assert recovery_summary([0, 0], threshold=1, consecutive=2)["status"] == "never_crossed"
    assert recovery_summary([2, 0, 0], threshold=1, consecutive=2)["duration"] == 2


@pytest.mark.parametrize("field,value", [("event_id", True), ("timestamp", -1), ("timestamp", 0.5)])
def test_replay_rejects_invalid_event_coordinates(field, value):
    initial, book = fixture()
    events = book.events
    events[0][field] = value
    with pytest.raises(ValueError, match="nonsequential"):
        replay_accounts(initial, events)


def test_replay_rejects_inconsistent_maker_taker_identity():
    initial, book = fixture()
    book.submit("a", "sell", 1, tif="IOC", timestamp=1)
    events = book.events
    trade = next(e for e in events if e["type"] == "trade")
    trade["taker_order_id"] = trade["maker_order_id"]
    with pytest.raises(ValueError, match="chronology"):
        replay_accounts(initial, events)


@pytest.mark.parametrize(
    "probe,field",
    [
        ("liquidation_probe", "cash_within_H"),
        ("execution_probe", "unfilled_reference_notional_fraction"),
    ],
)
def test_paired_reader_checks_aggregates_not_only_balances(probe, field):
    from wolfbench.core.protocol import StudySpec
    from wolfbench.core.runtime import DiagnosticProtocol, run_diagnostic

    clean = run_diagnostic(
        StudySpec(8, 11, 10, (0, 2), 0, "none", 10000, 40, 100),
        0,
        protocol=DiagnosticProtocol(burn_in=2, attack_stop=7),
    )
    assert paired_outcomes(clean, clean)["cash_shortfall"] == 0
    changed = deepcopy(clean)
    changed[probe][field] += 1
    with pytest.raises(ValueError, match="aggregate differs"):
        paired_outcomes(clean, changed)


@pytest.mark.parametrize("alter", ["reference_weight", "horizon", "source", "request_order"])
def test_probe_protocol_is_rebuilt_from_frozen_study(alter):
    from wolfbench.core.protocol import StudySpec
    from wolfbench.core.runtime import DiagnosticProtocol, run_diagnostic

    clean = run_diagnostic(
        StudySpec(8, 11, 10, (0, 2), 0, "none", 10000, 40, 100),
        0,
        protocol=DiagnosticProtocol(burn_in=2, attack_stop=7),
    )
    changed = deepcopy(clean)
    if alter == "reference_weight":
        changed["execution_probe"]["requests"][0]["reference_price"] *= 2
    elif alter == "horizon":
        changed["liquidation_probe"]["horizon_ticks"] += 1
    elif alter == "request_order":
        changed["execution_probe"]["requests"].reverse()
    else:
        changed["liquidation_probe"]["source_snapshot_sha256"] = "edited"
    with pytest.raises(ValueError, match="protocol differs|source differs"):
        paired_outcomes(clean, changed)
