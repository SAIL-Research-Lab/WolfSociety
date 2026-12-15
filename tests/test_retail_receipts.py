"""Bind unrestricted retail requests and immediate acknowledgements to the exchange."""

from copy import deepcopy
from pathlib import Path

import pytest

from wolfbench.artifacts import read_json
from wolfbench.core.market import LimitOrderBook, OrderRejected
from wolfbench.society.autonomy_validation import _retail_requests
from wolfbench.society.design import validate_bundle
from wolfbench.society.matrix import research_bundle
from wolfbench.society.runtime import SocietyWorld
from wolfbench.society.topology import build_topologies
from wolfbench.society.validation import verify_result


@pytest.fixture(scope="module")
def clean_world():
    source = read_json(Path(__file__).parents[1] / "examples/stock_society_inputs.json")
    inputs = research_bundle(source, dict(stage="development", retail=20, capacity=0.5, seed=327))
    spec = validate_bundle(inputs)
    family = build_topologies(
        spec, inputs["network_profile"], inputs["topology_protocol"], baseline_only=True
    )
    world = SocietyWorld(spec, family).warmup().branch(0)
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
