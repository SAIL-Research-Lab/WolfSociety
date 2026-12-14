"""Independent reconstruction of account balances from recorded market events."""

from .social import canonical_hash


def replay_accounts(initial_accounts: dict, events: list[dict]) -> dict:
    """Rebuild balances from raw executions without consulting engine state.

    Also verify accepted-order quantities, direction, limit prices, unique IDs
    and event chronology. This is an accounting reader, not a second matcher.
    """
    if not initial_accounts or any(
        not isinstance(key, str)
        or not key
        or set(value) != {"cash", "inventory"}
        or any(type(v) is not int or v < 0 for v in value.values())
        for key, value in initial_accounts.items()
    ):
        raise ValueError("invalid initial account resources")
    accounts = {
        key: {"cash": value["cash"], "inventory": value["inventory"]}
        for key, value in initial_accounts.items()
    }
    orders, fills, closed, trades = {}, {}, set(), set()
    previous_time = -1
    for index, event in enumerate(events, 1):
        if (
            type(event["event_id"]) is not int
            or event["event_id"] != index
            or type(event["timestamp"]) is not int
            or event["timestamp"] < max(previous_time, 0)
        ):
            raise ValueError("nonsequential event log")
        previous_time = event["timestamp"]
        kind = event["type"]
        if kind not in {
            "order_accepted",
            "order_rejected",
            "order_resting",
            "clock_advanced",
            "trade",
            "order_filled",
            "order_cancelled",
            "order_expired",
        }:
            raise ValueError("unknown ledger event type")
        if kind == "order_accepted":
            order = event["order"]
            oid = order["order_id"]
            if oid in orders or order["owner"] not in accounts:
                raise ValueError("duplicate order or unknown owner")
            if (
                not isinstance(oid, str)
                or not oid
                or order["side"] not in {"buy", "sell"}
                or type(order["quantity"]) is not int
                or order["quantity"] <= 0
                or order["timestamp"] != event["timestamp"]
                or type(order["sequence"]) is not int
                or order["sequence"] != len(orders) + 1
                or order["tif"] not in {"GTC", "IOC"}
                or (order["price"] is None and order["tif"] != "IOC")
                or (
                    order["price"] is not None
                    and (type(order["price"]) is not int or order["price"] <= 0)
                )
                or (
                    order["expires_at"] is not None
                    and (
                        type(order["expires_at"]) is not int
                        or order["expires_at"] <= event["timestamp"]
                    )
                )
            ):
                raise ValueError("invalid accepted order")
            orders[oid], fills[oid] = order, 0
        if kind in {"order_cancelled", "order_expired", "order_filled"}:
            oid = event["order_id"]
            order = orders.get(oid)
            if order is None or oid in closed:
                raise ValueError("unknown or already closed order")
            remaining = order["quantity"] - fills[oid]
            if event["filled"] != fills[oid]:
                raise ValueError("closure fill count disagrees with executions")
            if kind == "order_filled":
                if remaining != 0:
                    raise ValueError("premature filled event")
            elif remaining <= 0 or event["cancelled_quantity"] != remaining:
                raise ValueError("invalid cancelled remainder")
            if kind == "order_expired" and (
                order["expires_at"] is None or event["timestamp"] < order["expires_at"]
            ):
                raise ValueError("order expired before declared time")
            closed.add(oid)
        if kind != "trade":
            continue
        tid, buyer, seller = event["trade_id"], event["buyer"], event["seller"]
        price, quantity = event["price"], event["quantity"]
        if tid in trades or buyer == seller or buyer not in accounts or seller not in accounts:
            raise ValueError("duplicate trade or invalid counterparties")
        if type(price) is not int or type(quantity) is not int or min(price, quantity) <= 0:
            raise ValueError("invalid trade units")
        if event["notional"] != price * quantity or event["fees"] != 0:
            raise ValueError("invalid trade notional or unsupported fee")
        trades.add(tid)
        for role, owner in (("buyer", buyer), ("seller", seller)):
            oid = event[f"{role}_order_id"]
            order = orders.get(oid)
            side = "buy" if role == "buyer" else "sell"
            if order is None or order["owner"] != owner or order["side"] != side:
                raise ValueError("trade has no corresponding accepted order")
            if oid in closed or (
                order["expires_at"] is not None and event["timestamp"] >= order["expires_at"]
            ):
                raise ValueError("trade used a closed or expired order")
            fills[oid] += quantity
            if fills[oid] > order["quantity"]:
                raise ValueError("overfilled order")
            limit = order["price"]
            if limit is not None and (
                (side == "buy" and price > limit) or (side == "sell" and price < limit)
            ):
                raise ValueError("limit price violated")
        if event["maker_order_id"] not in {event["buyer_order_id"], event["seller_order_id"]}:
            raise ValueError("unknown maker")
        if {event["maker_order_id"], event["taker_order_id"]} != {
            event["buyer_order_id"],
            event["seller_order_id"],
        } or orders[event["maker_order_id"]]["sequence"] >= orders[event["taker_order_id"]][
            "sequence"
        ]:
            raise ValueError("invalid maker/taker order chronology")
        if orders[event["maker_order_id"]]["price"] != price:
            raise ValueError("execution differs from resting price")
        accounts[buyer]["cash"] -= price * quantity
        accounts[seller]["cash"] += price * quantity
        accounts[buyer]["inventory"] += quantity
        accounts[seller]["inventory"] -= quantity
        # All starting balances were checked above. A positive trade can only
        # decrease the buyer's cash and seller's inventory; every other balance
        # is unchanged or increases. Check each debit immediately, without an
        # O(number of accounts) rescan after every execution.
        if accounts[buyer]["cash"] < 0 or accounts[seller]["inventory"] < 0:
            raise ValueError("negative reconstructed resources")
    return accounts


def reconcile(initial_accounts, events, final_snapshot):
    rebuilt = replay_accounts(initial_accounts, events)
    expected = {
        key: {"cash": value["cash"], "inventory": value["inventory"]}
        for key, value in final_snapshot["accounts"].items()
    }
    if rebuilt != expected:
        raise ValueError("independent replay differs from final accounts")
    return {"passed": True, "accounts": len(rebuilt), "sha256": canonical_hash(rebuilt)}
