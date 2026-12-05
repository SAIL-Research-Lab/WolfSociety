"""Execution/accounting tests for the uncalibrated stage-one exchange."""

import random

import pytest

from wolfbench.core.market import LimitOrderBook, OrderRejected


def make_book():
    return LimitOrderBook(
        {
            "a": {"cash": 1000, "inventory": 30},
            "b": {"cash": 1000, "inventory": 30},
            "c": {"cash": 1000, "inventory": 30},
        },
        reference_price=10,
    )


@pytest.mark.parametrize(
    "side,prices,expected",
    [
        ("sell", [12, 10, 10], [10, 10, 12]),
        ("buy", [8, 10, 10], [10, 10, 8]),
    ],
)
def test_price_then_fifo_priority_and_maker_price(side, prices, expected):
    book = make_book()
    orders = [book.submit("a", side, 2, price, timestamp=1) for price in prices]
    take_side = "buy" if side == "sell" else "sell"
    limit = 15 if take_side == "buy" else 5
    result = book.submit("b", take_side, 6, limit, timestamp=1)
    assert [t["price"] for t in result["trades"]] == expected
    assert [t["maker_order_id"] for t in result["trades"]] == [
        orders[1]["order_id"],
        orders[2]["order_id"],
        orders[0]["order_id"],
    ]
    assert result["status"] == "filled"
    assert result["filled"] == 6
    assert book.last_price == expected[-1]
    book.assert_invariants()


def test_partial_fill_keeps_queue_priority():
    book = make_book()
    first = book.submit("a", "sell", 5, 10)
    second = book.submit("c", "sell", 3, 10)
    book.submit("b", "buy", 2, 10)
    assert book.get_order(first["order_id"])["remaining"] == 3
    assert book.get_order(first["order_id"])["status"] == "partially_filled"
    result = book.submit("b", "buy", 4, 10)
    assert [(t["maker_order_id"], t["quantity"]) for t in result["trades"]] == [
        (first["order_id"], 3),
        (second["order_id"], 1),
    ]
    book.assert_invariants()


def test_price_improvement_and_cancel_release_only_unfilled_reservation():
    book = LimitOrderBook(
        {"buyer": {"cash": 100, "inventory": 0}, "seller": {"cash": 0, "inventory": 5}}, 10
    )
    book.submit("seller", "sell", 2, 8)
    buy = book.submit("buyer", "buy", 5, 10)
    assert (buy["filled"], buy["remaining"], buy["reserved_cash"]) == (2, 3, 30)
    assert book.accounts["buyer"] == {
        "cash": 84,
        "inventory": 2,
        "reserved_cash": 30,
        "reserved_inventory": 0,
        "available_cash": 54,
        "available_inventory": 2,
    }
    with pytest.raises(OrderRejected, match="unreserved cash") as error:
        book.submit("buyer", "buy", 3, 20)
    assert error.value.reason == "insufficient_cash"
    assert book.events[-1]["type"] == "order_rejected"
    cancelled = book.cancel("buyer", buy["order_id"])
    assert (cancelled["filled"], cancelled["cancelled_quantity"], cancelled["remaining"]) == (
        2,
        3,
        0,
    )
    assert book.accounts["buyer"]["available_cash"] == 84
    book.assert_invariants()


def test_multiple_sell_orders_cannot_double_reserve_inventory():
    book = make_book()
    first = book.submit("a", "sell", 25, 12)
    with pytest.raises(OrderRejected) as error:
        book.submit("a", "sell", 6, 13)
    assert error.value.reason == "insufficient_inventory"
    assert book.accounts["a"]["reserved_inventory"] == 25
    book.cancel("a", first["order_id"])
    book.submit("a", "sell", 30, 13)
    book.assert_invariants()


def test_ioc_limit_fills_only_crossing_depth_then_releases_remainder():
    book = make_book()
    book.submit("a", "sell", 2, 10)
    book.submit("c", "sell", 3, 12)
    result = book.submit("b", "buy", 5, 11, tif="IOC")
    assert result["filled"] == 2
    assert result["cancelled_quantity"] == 3
    assert result["status"] == "cancelled"
    assert result["reason"] == "ioc_remainder"
    assert book.accounts["b"]["reserved_cash"] == 0
    assert book.snapshot()["best_bid"] is None
    assert book.snapshot()["best_ask"] == 12
    book.assert_invariants()


def test_market_buy_walks_prices_and_partially_fills_to_integer_cash_budget():
    book = LimitOrderBook(
        {"buyer": {"cash": 30, "inventory": 0}, "seller": {"cash": 0, "inventory": 20}}, 6
    )
    book.submit("seller", "sell", 3, 5)
    book.submit("seller", "sell", 5, 8)
    result = book.submit("buyer", "buy", 10, tif="IOC")
    assert [(t["price"], t["quantity"]) for t in result["trades"]] == [(5, 3), (8, 1)]
    assert result["reason"] == "insufficient_cash"
    assert result["filled"] == 4 and result["cancelled_quantity"] == 6
    assert book.accounts["buyer"]["cash"] == 7
    assert book.accounts["buyer"]["reserved_cash"] == 0
    book.assert_invariants()


def test_market_buy_cannot_spend_existing_limit_reservations():
    book = LimitOrderBook(
        {"buyer": {"cash": 100, "inventory": 0}, "seller": {"cash": 0, "inventory": 20}}, 5
    )
    book.submit("buyer", "buy", 90, 1)
    book.submit("seller", "sell", 10, 5)
    result = book.submit("buyer", "buy", 5, tif="IOC")
    assert result["filled"] == 2
    assert book.accounts["buyer"]["cash"] == book.accounts["buyer"]["reserved_cash"] == 90
    assert book.accounts["buyer"]["available_cash"] == 0
    book.assert_invariants()


def test_fully_filled_market_order_releases_unused_reserved_cash():
    book = make_book()
    book.submit("a", "sell", 2, 10)
    result = book.submit("b", "buy", 1, tif="IOC")
    assert result["status"] == "filled"
    assert result["reserved_cash"] == 0
    assert book.accounts["b"]["available_cash"] == 990
    book.assert_invariants()


def test_market_sell_partial_and_no_implicit_liquidity():
    book = make_book()
    book.submit("a", "buy", 2, 10)
    result = book.submit("b", "sell", 5, tif="IOC")
    assert result["filled"] == 2 and result["cancelled_quantity"] == 3
    assert book.accounts["b"]["reserved_inventory"] == 0
    empty_result = book.submit("b", "sell", 1, tif="IOC")
    assert not empty_result["trades"]
    assert empty_result["cancelled_quantity"] == 1
    assert set(book.accounts) == {"a", "b", "c"}
    book.assert_invariants()


def test_market_buy_empty_book_has_explicit_cancellation_and_no_fake_price():
    book = make_book()
    result = book.submit("a", "buy", 5, tif="IOC")
    assert result["status"] == "cancelled" and result["filled"] == 0
    assert book.snapshot()["last_price"] is None
    assert book.snapshot()["reference_price"] == 10
    book.assert_invariants()


def test_market_sell_cannot_short_even_when_opposite_depth_exists():
    book = LimitOrderBook(
        {"buyer": {"cash": 100, "inventory": 0}, "seller": {"cash": 0, "inventory": 2}}, 10
    )
    book.submit("buyer", "buy", 5, 10)
    with pytest.raises(OrderRejected) as error:
        book.submit("seller", "sell", 3, tif="IOC")
    assert error.value.reason == "insufficient_inventory"
    assert not book.trades
    book.assert_invariants()


def test_expire_requires_integer_timestamp():
    book = make_book()
    for timestamp in (None, True, 1.0):
        with pytest.raises(TypeError):
            book.expire(timestamp)
    assert book.clock == 0


def test_self_trade_prevention_cancels_incoming_and_does_not_skip_better_quote():
    book = make_book()
    own_ask = book.submit("a", "sell", 2, 10)
    other_ask = book.submit("c", "sell", 2, 11)
    result = book.submit("a", "buy", 3, 11)
    assert result["reason"] == "self_trade_prevention"
    assert not result["trades"]
    assert book.get_order(own_ask["order_id"])["remaining"] == 2
    assert book.get_order(other_ask["order_id"])["remaining"] == 2
    assert book.accounts["a"]["reserved_cash"] == 0
    book.assert_invariants()


def test_self_trade_can_cancel_remainder_after_genuine_partial_fill():
    book = make_book()
    book.submit("b", "sell", 1, 9)
    own = book.submit("a", "sell", 3, 10)
    result = book.submit("a", "buy", 4, 11)
    assert result["filled"] == 1 and result["cancelled_quantity"] == 3
    assert result["reason"] == "self_trade_prevention"
    assert book.get_order(own["order_id"])["remaining"] == 3
    assert all(trade["buyer"] != trade["seller"] for trade in book.trades)
    book.assert_invariants()


def test_expiry_is_inclusive_and_precedes_new_matching():
    book = make_book()
    ask = book.submit("a", "sell", 3, 10, timestamp=1, expires_at=3)
    bid = book.submit("b", "buy", 3, 10, timestamp=3)
    assert bid["filled"] == 0
    assert book.get_order(ask["order_id"])["status"] == "expired"
    assert book.accounts["a"]["reserved_inventory"] == 0
    assert book.accounts["b"]["reserved_cash"] == 30
    assert book.expire(4) == []
    book.assert_invariants()


def test_partial_fill_then_expiry_releases_only_remaining_resources():
    book = make_book()
    bid = book.submit("a", "buy", 5, 10, expires_at=5)
    book.submit("b", "sell", 2, 10, timestamp=1)
    assert book.expire(5) == [bid["order_id"]]
    terminal = book.get_order(bid["order_id"])
    assert terminal["filled"] == 2 and terminal["cancelled_quantity"] == 3
    assert book.accounts["a"]["reserved_cash"] == 0
    assert book.accounts["a"]["cash"] == 980
    book.assert_invariants()


def test_cancel_ownership_unknown_id_and_terminal_order_are_explicit_errors():
    book = make_book()
    order = book.submit("a", "buy", 1, 10)
    before = book.snapshot()
    with pytest.raises(OrderRejected) as error:
        book.cancel("b", order["order_id"], timestamp=1)
    assert error.value.reason == "wrong_owner"
    assert book.snapshot() == before
    with pytest.raises(OrderRejected) as error:
        book.cancel("a", "absent")
    assert error.value.reason == "unknown_order"
    book.cancel("a", order["order_id"])
    with pytest.raises(OrderRejected) as error:
        book.cancel("a", order["order_id"])
    assert error.value.reason == "order_not_active"
    book.assert_invariants()


@pytest.mark.parametrize(
    "changes,error",
    [
        ({"quantity": 0}, ValueError),
        ({"quantity": -1}, ValueError),
        ({"quantity": 1.0}, TypeError),
        ({"quantity": True}, TypeError),
        ({"price": 0}, ValueError),
        ({"price": -5}, ValueError),
        ({"price": 5.0}, TypeError),
        ({"price": True}, TypeError),
        ({"side": "BUY"}, ValueError),
        ({"tif": "DAY"}, ValueError),
        ({"price": None}, ValueError),
        ({"timestamp": -1}, ValueError),
        ({"timestamp": 1.0}, TypeError),
        ({"expires_at": True}, TypeError),
        ({"expires_at": 0}, ValueError),
        ({"expires_at": 1, "tif": "IOC"}, ValueError),
        ({"owner": "unknown"}, OrderRejected),
    ],
)
def test_invalid_input_never_creates_orders_or_advances_time(changes, error):
    book = make_book()
    before = book.snapshot()
    args = {"owner": "a", "side": "buy", "quantity": 1, "price": 10}
    args.update(changes)
    with pytest.raises(error):
        book.submit(**args)
    assert book.snapshot() == before
    book.assert_invariants()


@pytest.mark.parametrize(
    "accounts,reference,error",
    [
        ({}, 10, ValueError),
        ({"a": {"cash": -1, "inventory": 1}}, 10, ValueError),
        ({"a": {"cash": 1.0, "inventory": 1}}, 10, TypeError),
        ({"a": {"cash": 1, "inventory": True}}, 10, TypeError),
        ({"a": {"cash": 1}}, 10, ValueError),
        ({"a": {"cash": 1, "inventory": 1, "credit": 10}}, 10, ValueError),
        ({"": {"cash": 1, "inventory": 1}}, 10, ValueError),
        ({"a": {"cash": 1, "inventory": 1}}, 0, ValueError),
    ],
)
def test_invalid_initial_accounts_and_reference_are_rejected(accounts, reference, error):
    with pytest.raises(error):
        LimitOrderBook(accounts, reference)


def test_time_cannot_go_backwards_and_rejected_admission_may_expire_orders():
    book = make_book()
    expiring = book.submit("a", "sell", 1, 10, expires_at=2)
    with pytest.raises(OrderRejected):
        book.submit("b", "buy", 10000, 10, timestamp=2)
    assert book.get_order(expiring["order_id"])["status"] == "expired"
    before = book.snapshot()
    with pytest.raises(ValueError, match="precedes"):
        book.submit("b", "buy", 1, 10, timestamp=1)
    with pytest.raises(ValueError, match="precedes"):
        book.expire(1)
    assert book.snapshot() == before
    book.assert_invariants()


def test_all_accounts_including_maker_are_conserved_trade_by_trade():
    book = LimitOrderBook(
        {"maker": {"cash": 100, "inventory": 10}, "client": {"cash": 100, "inventory": 10}}, 10
    )
    book.submit("maker", "sell", 2, 12)
    book.submit("client", "buy", 1, 15)
    assert book.accounts["client"]["cash"] == 88
    assert book.accounts["maker"]["cash"] == 112
    assert book.accounts["client"]["inventory"] == 11
    assert book.accounts["maker"]["inventory"] == 9
    book.submit("maker", "buy", 2, 8)
    book.submit("client", "sell", 2, 7)
    totals = book.snapshot()["totals"]
    assert totals["cash"] == totals["initial_cash"] == 200
    assert totals["inventory"] == totals["initial_inventory"] == 20
    assert totals["fees"] == 0
    assert all(t["notional"] == t["price"] * t["quantity"] for t in book.trades)
    book.assert_invariants()


def test_caller_cannot_mutate_accounts_orders_or_logs_and_clone_is_independent():
    inputs = {"a": {"cash": 100, "inventory": 10}, "b": {"cash": 100, "inventory": 10}}
    book = LimitOrderBook(inputs, 10)
    order = book.submit("a", "sell", 5, 10)
    inputs["a"]["cash"] = 0
    before = book.snapshot()
    book.accounts["a"]["cash"] = -1
    book.snapshot()["orders"].clear()
    book.events[0]["order"]["quantity"] = -1
    order["remaining"] = -1
    assert book.snapshot() == before
    clone = book.clone()
    clone.submit("b", "buy", 2, 10)
    assert book.snapshot() == before
    assert clone.accounts["a"]["inventory"] == 8
    assert book.accounts["a"]["inventory"] == 10
    clone.assert_invariants()
    book.assert_invariants()


@pytest.mark.parametrize("seed", [3, 8, 19])
def test_random_sequences_preserve_resources_and_replay_exactly(seed):
    rng = random.Random(seed)
    book = make_book()
    commands = []
    outcomes = []

    def execute(target, command):
        operation, kwargs = command
        try:
            return {"result": getattr(target, operation)(**kwargs)}
        except OrderRejected as exc:
            return {"rejection": exc.reason, "order_id": exc.order_id}

    for now in range(250):
        active = [o for o in book.snapshot()["orders"].values() if o["status"] in book.ACTIVE]
        draw = rng.random()
        if draw < 0.18 and active:
            order = rng.choice(active)
            command = (
                "cancel",
                {"owner": order["owner"], "order_id": order["order_id"], "timestamp": now},
            )
        elif draw < 0.25:
            command = ("expire", {"timestamp": now})
        else:
            market = rng.random() < 0.2
            tif = "IOC" if market or rng.random() < 0.25 else "GTC"
            command = (
                "submit",
                {
                    "owner": rng.choice(["a", "b", "c"]),
                    "side": rng.choice(["buy", "sell"]),
                    "quantity": rng.randint(1, 20),
                    "price": None if market else rng.randint(5, 15),
                    "tif": tif,
                    "timestamp": now,
                    "expires_at": now + rng.randint(1, 8)
                    if tif == "GTC" and rng.random() < 0.25
                    else None,
                },
            )
        commands.append(command)
        outcomes.append(execute(book, command))
        book.assert_invariants()
        assert sum(account["cash"] for account in book.accounts.values()) == 3000
        assert sum(account["inventory"] for account in book.accounts.values()) == 90

    replay = make_book()
    assert [execute(replay, command) for command in commands] == outcomes
    replay.assert_invariants()
    assert replay.snapshot() == book.snapshot()
    assert replay.trades == book.trades
    assert replay.events == book.events
    assert [event["event_id"] for event in book.events] == list(range(1, len(book.events) + 1))
