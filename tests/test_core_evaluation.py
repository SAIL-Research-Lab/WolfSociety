import pytest

from wolfbench.core.evaluation import reconcile, replay_accounts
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
