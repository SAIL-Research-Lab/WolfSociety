"""Bind unrestricted retail requests and immediate acknowledgements to the exchange."""

from copy import deepcopy
from pathlib import Path

import pytest

from wolfbench.artifacts import read_json
from wolfbench.core.market import LimitOrderBook, OrderRejected
from wolfbench.society.autonomy_validation import _retail_requests
from wolfbench.society.design import validate_bundle
from wolfbench.society.matrix import research_bundle
from wolfbench.society.research_measurement import _execution_cursor
from wolfbench.society.runtime import SocietyWorld
from wolfbench.society.topology import build_topologies
from wolfbench.society.validation import verify_result


@pytest.fixture(scope="module")
def setup():
    source = read_json(Path(__file__).parents[1] / "examples/stock_society_inputs.json")
    inputs = research_bundle(source, dict(stage="development", retail=20, capacity=0.5, seed=327))
    spec = validate_bundle(inputs)
    family = build_topologies(
        spec, inputs["network_profile"], inputs["topology_protocol"], baseline_only=True
    )
    return spec, family


@pytest.fixture(scope="module")
def clean_world(setup):
    world = SocietyWorld(*setup).warmup().branch(0)
    assert verify_result(world)["engineering_passed"]
    return world


@pytest.mark.parametrize(
    "change", ["quantity", "filled", "status", "reason", "missing", "cancel", "spurious"]
)
def test_unrestricted_requests_and_receipts_match_ledger(clean_world, change):
    rows = clean_world["decisions"]
    sender = clean_world["context"]["assignment"]["intent_order"][0]
    i = next(
        i
        for i, r in enumerate(rows)
        if r["day"] > 0
        and r["owner"] == sender
        and r["outcomes"]
        and r["outcomes"][0].get("filled", 0) > 1
    )
    if change == "cancel":
        i = next(i for i, r in enumerate(rows) if r["action"]["cancel_order_ids"])
    elif change == "spurious":
        i = next(i for i, r in enumerate(rows) if not r["outcomes"])
    row = deepcopy(rows[i])
    if change == "quantity":
        row["action"]["orders"][0]["quantity"] -= 1
    elif change == "missing":
        row["outcomes"].clear()
    elif change == "cancel":
        row["outcomes"][0]["cancelled"] = "wrong"
    elif change == "spurious":
        row["outcomes"].append({"rejected": "insufficient_cash"})
    else:
        row["outcomes"][0][change] = 0 if change == "filled" else "wrong"
    with pytest.raises(ValueError, match="retail .*receipt"):
        verify_result({**clean_world, "decisions": rows[:i] + [row] + rows[i + 1 :]})


@pytest.mark.parametrize("change", ["reverse_buy", "idle", "missing_post"])
def test_executable_plan_checked_even_when_exchange_receipts_are_unchanged(clean_world, change):
    # The last plan has no later history entry that could reveal tampering.
    outside = clean_world["context"]["assignment"]["outside_ids"]
    last = {r["owner"]: r for r in clean_world["plans"] if r["owner"] in outside}
    for record in last.values():
        actions = [
            d["action"] for d in clean_world["decisions"] if d["plan_id"] == record["plan_id"]
        ]
        if change == "reverse_buy":
            if any(o["side"] == "buy" for a in actions for o in a["orders"]):
                break
        elif not any(any(a.values()) for a in actions):
            assert record["observation"]["market"]["account"]["available_inventory"] > 0
            break
    else:
        pytest.fail("fixture needs a buyer and an inactive shareholder")
    edits = {"social_action": "original"} if change == "missing_post" else {"target_fraction": 0.0}
    altered = {**record, "plan": {**record["plan"], **edits}}
    plans = [altered if p is record else p for p in clean_world["plans"]]
    with pytest.raises(ValueError, match="executable plan"):
        verify_result({**clean_world, "plans": plans})


def test_missing_suppression_cannot_be_hidden_by_removing_the_policy_event(setup):
    world = SocietyWorld(*setup, mechanism={"cross_community_messages": False}).warmup()
    result = next(r for name, r in world.policy_branches(1) if name == "stop")
    verify_result(result)
    decision = next(d for d in result["decisions"] if "suppressed_posts" in d)
    del decision["suppressed_posts"]
    event = next(e for e in result["policy_events"] if e["event"] == "posts_suppressed")
    result["policy_events"].remove(event)
    with pytest.raises(ValueError, match="suppressed posts"):
        verify_result(result)


def test_same_second_cursor_includes_completed_trades_but_stops_before_background_quote():
    book = LimitOrderBook({a: dict(cash=1000, inventory=10) for a in ("p", "b")}, 100)
    book.submit("p", "sell", 1, 110, timestamp=1, expires_at=2)
    support = book.submit("b", "buy", 2, 100, timestamp=2)
    first = book.event_count
    order = book.submit("p", "sell", 3, 100, timestamp=2)
    second = book.event_count
    book.cancel("p", order["order_id"], timestamp=2)
    background = book.event_count
    book.submit("b", "buy", 1, 100, timestamp=2)
    events, ids = book.events, {support["order_id"]}
    assert _execution_cursor(events, 0, 2, ids) == first
    assert _execution_cursor(events, first + 1, 2, ids) == second
    assert _execution_cursor(events, second + 1, 2, ids) == background


def test_same_tick_taker_receipts_exclude_maker_fills_and_include_rejections():
    book = LimitOrderBook({a: dict(cash=1000, inventory=10) for a in ("p", "b")}, 100)
    book.submit("b", "sell", 2, 100, timestamp=1)
    order = book.submit("p", "buy", 5, 100, timestamp=1)
    book.submit("b", "sell", 3, 100, timestamp=1)
    with pytest.raises(OrderRejected):
        book.cancel("p", order["order_id"], timestamp=1)
    with pytest.raises(OrderRejected):
        book.submit("p", "buy", 6, 100, timestamp=1)
    book.submit("p", "buy", 1, 100, tif="IOC", timestamp=1)
    events = book.events
    accepted = {e["order"]["order_id"]: e["order"] for e in events if e["type"] == "order_accepted"}
    rows = list(_retail_requests(events, {"p"}, accepted))
    assert len(rows) == 4
    assert rows[0][-1] == [
        dict(order_id=order["order_id"], filled=2, status="partially_filled", reason=None)
    ]
    assert rows[1][3] == [order["order_id"]]
    assert rows[1][-1] == [{"rejected": "order_not_active"}]
    assert rows[2][-1] == [{"rejected": "insufficient_cash"}]
    assert rows[3][-1][0]["reason"] == "ioc_remainder"
