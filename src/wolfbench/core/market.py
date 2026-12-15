"""An uncalibrated, single-asset integer limit-order-book prototype.

Prices are positive integer ticks, quantities are integer lots, and cash is in
tick-lots. No borrowing, short selling, fees, or implicit liquidity is provided.
This module verifies accounting/execution rules, not empirical market realism.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Mapping

from wolfbench.artifacts import copy_json_tree


class OrderRejected(ValueError):
    """A well-formed request cannot be admitted under exchange rules."""

    def __init__(self, reason: str, message: str, order_id: str | None = None):
        super().__init__(message)
        self.reason = reason
        self.order_id = order_id


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    # bool is an int subclass, but must not be accepted as a price or quantity.
    if type(value) is not int:
        raise TypeError(f"{name} must be a Python integer, not {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def validate_order_terms(side: str, quantity: int, price: int | None, tif: str) -> None:
    """Validate public order fields before either planning or exchange admission."""
    if side not in ("buy", "sell"):
        raise ValueError("side must be 'buy' or 'sell'")
    _integer(quantity, "quantity", 1)
    if price is not None:
        _integer(price, "price", 1)
    if tif not in ("GTC", "IOC"):
        raise ValueError("tif must be 'GTC' or 'IOC'")
    if price is None and tif != "IOC":
        raise ValueError("market orders require tif='IOC'")


@dataclass
class _Account:
    cash: int
    inventory: int
    reserved_cash: int = 0
    reserved_inventory: int = 0

    def balances(self):
        return {
            **_record(self),
            "available_cash": self.cash - self.reserved_cash,
            "available_inventory": self.inventory - self.reserved_inventory,
        }


@dataclass
class _Order:
    order_id: str
    owner: str
    side: str
    quantity: int
    price: int | None
    tif: str
    timestamp: int
    expires_at: int | None
    sequence: int
    remaining: int
    filled: int = 0
    cancelled_quantity: int = 0
    status: str = "open"
    reserved_cash: int = 0
    reserved_inventory: int = 0


def _record(value):
    """Detach the scalar fields of a validated account or order without recursion."""
    return {name: getattr(value, name) for name in value.__dataclass_fields__}


class LimitOrderBook:
    """Deterministic price-time matching, explicit reservations, and audit logs.

    ``submit`` returns a detached order dictionary with a ``trades`` list for
    that submission. Rejected input raises; economic rejection also appends an
    ``order_rejected`` event. Market orders require ``tif='IOC'`` explicitly.
    Market buys spend only unreserved cash and may be partially filled; sells
    and limit buys must reserve the entire requested quantity on admission.

    Time is a nonnegative, nondecreasing integer; omitted timestamps use the
    current clock. Orders expire BEFORE matching at ``timestamp >= expires_at``.
    Self-trade prevention cancels the incoming remainder, preserving older orders.
    """

    ACTIVE = frozenset({"open", "partially_filled"})

    def __init__(self, accounts: Mapping[str, Mapping[str, int]], reference_price: int):
        _integer(reference_price, "reference_price", 1)
        if not isinstance(accounts, Mapping) or not accounts:
            raise ValueError("accounts must be a nonempty mapping")
        self._accounts: dict[str, _Account] = {}
        for owner, balances in accounts.items():
            if not isinstance(owner, str) or not owner:
                raise ValueError("account IDs must be nonempty strings")
            if not isinstance(balances, Mapping) or set(balances) != {"cash", "inventory"}:
                raise ValueError(f"account {owner!r} must specify exactly cash and inventory")
            self._accounts[owner] = _Account(
                _integer(balances["cash"], f"{owner}.cash"),
                _integer(balances["inventory"], f"{owner}.inventory"),
            )
        self._initial_accounts = deepcopy(self._accounts)
        self._initial_cash = sum(a.cash for a in self._accounts.values())
        self._initial_inventory = sum(a.inventory for a in self._accounts.values())
        self.reference_price = reference_price
        # No trade has occurred at initialization; do not fabricate an execution.
        self.last_price: int | None = None
        self.clock = 0
        self._orders: dict[str, _Order] = {}
        self._active_ids: set[str] = set()
        self._events: list[dict[str, Any]] = []
        self._trades: list[dict[str, Any]] = []
        self._next_order = 1

    @property
    def events(self) -> list[dict[str, Any]]:
        return copy_json_tree(self._events)

    @property
    def trades(self) -> list[dict[str, Any]]:
        return copy_json_tree(self._trades)

    @property
    def accounts(self) -> dict[str, dict[str, int]]:
        return {owner: account.balances() for owner, account in sorted(self._accounts.items())}

    def _emit(self, event_type: str, **fields: Any) -> None:
        self._events.append(
            {
                "event_id": len(self._events) + 1,
                "timestamp": self.clock,
                "type": event_type,
                **fields,
            }
        )

    def _owner(self, owner: str) -> _Account:
        if not isinstance(owner, str) or not owner:
            raise ValueError("owner must be a nonempty string")
        if owner not in self._accounts:
            raise OrderRejected("unknown_account", f"unknown account: {owner!r}")
        return self._accounts[owner]

    def _time(self, timestamp: int | None) -> int:
        now = self.clock if timestamp is None else _integer(timestamp, "timestamp")
        if now < self.clock:
            raise ValueError(f"timestamp {now} precedes current clock {self.clock}")
        return now

    def _advance(self, now: int) -> list[str]:
        if now > self.clock:
            self.clock = now
            self._emit("clock_advanced")
        due = sorted(
            (
                order
                for oid in self._active_ids
                for order in (self._orders[oid],)
                if order.expires_at is not None and order.expires_at <= now
            ),
            key=lambda order: (order.expires_at, order.sequence),
        )
        for order in due:
            self._close(order, "expired", "expiry")
        return [order.order_id for order in due]

    def _reject(self, reason: str, message: str, **request: Any) -> None:
        self._emit("order_rejected", reason=reason, **request)
        raise OrderRejected(reason, message, request.get("order_id"))

    def submit(
        self,
        owner: str,
        side: str,
        quantity: int,
        price: int | None = None,
        tif: str = "GTC",
        timestamp: int | None = None,
        expires_at: int | None = None,
    ) -> dict[str, Any]:
        """Admit an order, match, and return its final state and new executions.

        A rejected well-formed request can advance time/expire earlier orders;
        malformed requests never advance time. ``expires_at`` is only valid for
        GTC orders and must be strictly later than the submission timestamp.
        """
        account = self._owner(owner)
        validate_order_terms(side, quantity, price, tif)
        now = self._time(timestamp)
        if expires_at is not None:
            _integer(expires_at, "expires_at")
            if tif != "GTC" or expires_at <= now:
                raise ValueError("expires_at requires GTC and must be later than timestamp")
        self._advance(now)
        request = dict(
            owner=owner, side=side, quantity=quantity, price=price, tif=tif, expires_at=expires_at
        )
        available_cash = account.cash - account.reserved_cash
        available_inventory = account.inventory - account.reserved_inventory
        if side == "sell" and quantity > available_inventory:
            self._reject(
                "insufficient_inventory", "sell quantity exceeds unreserved inventory", **request
            )
        if side == "buy" and price is not None and quantity * price > available_cash:
            self._reject("insufficient_cash", "limit buy exceeds unreserved cash", **request)

        sequence = self._next_order
        self._next_order += 1
        order = _Order(
            f"O{sequence:08d}",
            owner,
            side,
            quantity,
            price,
            tif,
            now,
            expires_at,
            sequence,
            quantity,
        )
        if side == "buy":
            order.reserved_cash = available_cash if price is None else quantity * price
            account.reserved_cash += order.reserved_cash
        else:
            order.reserved_inventory = quantity
            account.reserved_inventory += quantity
        self._orders[order.order_id] = order
        self._active_ids.add(order.order_id)
        self._emit("order_accepted", order=_record(order))
        trade_start = len(self._trades)
        cancellation_reason = "ioc_remainder"

        while order.remaining:
            maker = self._best_opposite(order)
            if maker is None:
                break
            if maker.owner == owner:
                cancellation_reason = "self_trade_prevention"
                break
            traded_quantity = min(order.remaining, maker.remaining)
            if side == "buy" and price is None:
                traded_quantity = min(traded_quantity, order.reserved_cash // maker.price)
                if not traded_quantity:
                    cancellation_reason = "insufficient_cash"
                    break
            self._execute(order, maker, traded_quantity)

        if order.remaining:
            if tif == "IOC" or cancellation_reason == "self_trade_prevention":
                self._close(order, "cancelled", cancellation_reason)
            else:
                self._emit(
                    "order_resting",
                    order_id=order.order_id,
                    remaining=order.remaining,
                    price=order.price,
                )
        else:
            # A market buy reserves its whole free cash; return any unspent cash.
            self._release(order)
        result = _record(order)
        result["trades"] = copy_json_tree(self._trades[trade_start:])
        result["reason"] = cancellation_reason if order.status == "cancelled" else None
        return result

    def _best_opposite(self, incoming: _Order) -> _Order | None:
        candidates = [
            order
            for oid in self._active_ids
            for order in (self._orders[oid],)
            if order.side != incoming.side
            and order.status in self.ACTIVE
            and order.order_id != incoming.order_id
        ]
        if not candidates:
            return None
        if incoming.side == "buy":
            best = min(candidates, key=lambda order: (order.price, order.sequence))
            if incoming.price is not None and best.price > incoming.price:
                return None
        else:
            best = min(candidates, key=lambda order: (-order.price, order.sequence))
            if incoming.price is not None and best.price < incoming.price:
                return None
        return best

    def _execute(self, taker: _Order, maker: _Order, quantity: int) -> None:
        price = maker.price
        buyer_order, seller_order = (taker, maker) if taker.side == "buy" else (maker, taker)
        buyer = self._accounts[buyer_order.owner]
        seller = self._accounts[seller_order.owner]
        notional = price * quantity
        buy_reservation = notional if buyer_order.price is None else buyer_order.price * quantity
        buyer.reserved_cash -= buy_reservation
        buyer_order.reserved_cash -= buy_reservation
        seller.reserved_inventory -= quantity
        seller_order.reserved_inventory -= quantity
        buyer.cash -= notional
        seller.cash += notional
        buyer.inventory += quantity
        seller.inventory -= quantity
        for order in (maker, taker):
            order.remaining -= quantity
            order.filled += quantity
            order.status = "filled" if not order.remaining else "partially_filled"
        self.last_price = price
        trade = {
            "trade_id": f"T{len(self._trades) + 1:08d}",
            "timestamp": self.clock,
            "price": price,
            "quantity": quantity,
            "notional": notional,
            "fees": 0,
            "buyer": buyer_order.owner,
            "seller": seller_order.owner,
            "buyer_order_id": buyer_order.order_id,
            "seller_order_id": seller_order.order_id,
            "maker_order_id": maker.order_id,
            "taker_order_id": taker.order_id,
        }
        self._trades.append(trade)
        self._emit("trade", **trade)
        for order in (maker, taker):
            if order.status == "filled":
                self._active_ids.discard(order.order_id)
                self._emit("order_filled", order_id=order.order_id, filled=order.filled)

    def _release(self, order: _Order) -> None:
        account = self._accounts[order.owner]
        account.reserved_cash -= order.reserved_cash
        account.reserved_inventory -= order.reserved_inventory
        order.reserved_cash = order.reserved_inventory = 0

    def _close(self, order: _Order, status: str, reason: str) -> None:
        cancelled = order.remaining
        self._release(order)
        order.cancelled_quantity += cancelled
        order.remaining = 0
        order.status = status
        self._active_ids.discard(order.order_id)
        self._emit(
            "order_expired" if status == "expired" else "order_cancelled",
            order_id=order.order_id,
            reason=reason,
            cancelled_quantity=cancelled,
            filled=order.filled,
            expires_at=order.expires_at,
        )

    def cancel(self, owner: str, order_id: str, timestamp: int | None = None) -> dict[str, Any]:
        """Cancel an owner's live order; wrong ownership/terminal IDs raise."""
        self._owner(owner)
        if not isinstance(order_id, str) or not order_id:
            raise ValueError("order_id must be a nonempty string")
        order = self._orders.get(order_id)
        if order is None:
            raise OrderRejected("unknown_order", f"unknown order: {order_id!r}", order_id)
        if order.owner != owner:
            raise OrderRejected(
                "wrong_owner", "an account may cancel only its own orders", order_id
            )
        self._advance(self._time(timestamp))
        if order.status not in self.ACTIVE:
            self._reject(
                "order_not_active",
                f"order is already {order.status}",
                owner=owner,
                order_id=order_id,
            )
        self._close(order, "cancelled", "owner_cancel")
        return _record(order)

    def expire(self, timestamp: int) -> list[str]:
        """Advance time and expire all orders due at or before that timestamp."""
        _integer(timestamp, "timestamp")
        return self._advance(self._time(timestamp))

    def get_order(self, order_id: str) -> dict[str, Any]:
        if order_id not in self._orders:
            raise OrderRejected("unknown_order", f"unknown order: {order_id!r}", order_id)
        return _record(self._orders[order_id])

    def snapshot(self) -> dict[str, Any]:
        bids = [o for o in self._orders.values() if o.side == "buy" and o.status in self.ACTIVE]
        asks = [o for o in self._orders.values() if o.side == "sell" and o.status in self.ACTIVE]
        return {
            "calibrated": False,
            "clock": self.clock,
            "reference_price": self.reference_price,
            "last_price": self.last_price,
            "best_bid": max((o.price for o in bids), default=None),
            "best_ask": min((o.price for o in asks), default=None),
            "accounts": self.accounts,
            "orders": {key: _record(value) for key, value in self._orders.items()},
            "totals": {
                "cash": sum(a.cash for a in self._accounts.values()),
                "inventory": sum(a.inventory for a in self._accounts.values()),
                "initial_cash": self._initial_cash,
                "initial_inventory": self._initial_inventory,
                "fees": 0,
            },
            "event_count": len(self._events),
            "trade_count": len(self._trades),
        }

    def observation(self, owner: str) -> dict[str, Any]:
        """Detached live view without serializing terminal orders or other accounts."""
        account = self._owner(owner)
        bid, ask, bid_quantity, ask_quantity = None, None, 0, 0
        own = {}
        # One pass over live orders. Only the caller's orders need ID ordering;
        # integer price/depth aggregates do not depend on set iteration order.
        for oid in self._active_ids:
            order = self._orders[oid]
            if order.owner == owner:
                own[oid] = _record(order)
            if order.side == "buy":
                if bid is None or order.price > bid:
                    bid, bid_quantity = order.price, order.remaining
                elif order.price == bid:
                    bid_quantity += order.remaining
            elif ask is None or order.price < ask:
                ask, ask_quantity = order.price, order.remaining
            elif order.price == ask:
                ask_quantity += order.remaining
        return {
            "tick": self.clock,
            "last_price": self.last_price,
            "reference_price": self.reference_price,
            "best_bid": bid,
            "best_ask": ask,
            "best_bid_quantity": bid_quantity,
            "best_ask_quantity": ask_quantity,
            "account": account.balances(),
            "own_open_orders": {oid: own[oid] for oid in sorted(own)},
        }

    @property
    def event_count(self) -> int:
        return len(self._events)

    @property
    def trade_count(self) -> int:
        return len(self._trades)

    def events_since(self, offset: int) -> list[dict[str, Any]]:
        _integer(offset, "offset")
        return copy_json_tree(self._events[offset:])

    def __deepcopy__(self, memo):
        clone = object.__new__(type(self))
        memo[id(self)] = clone
        for name, value in self.__dict__.items():
            if name in {"_events", "_trades"}:
                copied = copy_json_tree(value)
            elif name in {"_accounts", "_initial_accounts", "_orders"}:
                copied = {key: type(row)(**_record(row)) for key, row in value.items()}
            else:
                copied = deepcopy(value, memo)
            setattr(clone, name, copied)
        return clone

    def clone(self) -> LimitOrderBook:
        """Return an independent copy, including IDs, audit history and clock."""
        return deepcopy(self)

    def with_probe_seller(self, owner: str, inventory: int) -> LimitOrderBook:
        """Fund a separate test seller in a detached counterfactual book only.

        No existing balance or order changes. Treat the seller as dormant through
        the entire prefix so conservation checks include its initial shares.
        """
        if not isinstance(owner, str) or not owner or owner in self._accounts:
            raise ValueError("probe seller requires a new account ID")
        _integer(inventory, "probe inventory", 1)
        clone = self.clone()
        clone._accounts[owner] = _Account(0, inventory)
        clone._initial_accounts[owner] = _Account(0, inventory)
        clone._initial_inventory += inventory
        return clone

    def assert_invariants(self) -> None:
        """Reconcile resources, reservations and every trade against the ledger."""

        def require(condition: bool, message: str) -> None:
            if not condition:
                raise AssertionError(message)

        require(
            self._active_ids == {oid for oid, o in self._orders.items() if o.status in self.ACTIVE},
            "active order index disagrees with ledger",
        )

        expected_cash = {key: a.cash for key, a in self._initial_accounts.items()}
        expected_inventory = {key: a.inventory for key, a in self._initial_accounts.items()}
        filled = dict.fromkeys(self._orders, 0)
        for trade in self._trades:
            buyer, seller = trade["buyer"], trade["seller"]
            require(buyer != seller, "self trade")
            require(type(trade["quantity"]) is int and trade["quantity"] > 0, "invalid quantity")
            require(type(trade["price"]) is int and trade["price"] > 0, "invalid execution price")
            require(trade["notional"] == trade["price"] * trade["quantity"], "invalid notional")
            require(trade["fees"] == 0, "unexpected fee")
            expected_cash[buyer] -= trade["notional"]
            expected_cash[seller] += trade["notional"]
            expected_inventory[buyer] += trade["quantity"]
            expected_inventory[seller] -= trade["quantity"]
            require(
                expected_cash[buyer] >= 0 and expected_inventory[seller] >= 0,
                "a historical execution borrowed cash or sold short",
            )
            buy_order = self._orders[trade["buyer_order_id"]]
            sell_order = self._orders[trade["seller_order_id"]]
            require(buy_order.owner == buyer and buy_order.side == "buy", "buyer order mismatch")
            require(
                sell_order.owner == seller and sell_order.side == "sell", "seller order mismatch"
            )
            require(
                buy_order.price is None or trade["price"] <= buy_order.price,
                "execution violated buy limit",
            )
            require(
                sell_order.price is None or trade["price"] >= sell_order.price,
                "execution violated sell limit",
            )
            for key in ("buyer_order_id", "seller_order_id"):
                filled[trade[key]] += trade["quantity"]
            require(
                trade["price"] == self._orders[trade["maker_order_id"]].price,
                "execution did not use maker price",
            )

        reservations = {owner: [0, 0] for owner in self._accounts}
        for order in self._orders.values():
            require(
                order.quantity == order.remaining + order.filled + order.cancelled_quantity,
                f"quantity mismatch: {order.order_id}",
            )
            require(order.filled == filled[order.order_id], f"trade mismatch: {order.order_id}")
            require(
                min(
                    order.remaining,
                    order.filled,
                    order.cancelled_quantity,
                    order.reserved_cash,
                    order.reserved_inventory,
                )
                >= 0,
                "negative order balance",
            )
            if order.status in self.ACTIVE:
                require(order.price is not None and order.tif == "GTC", "nonlimit/IOC rested")
                require(
                    order.remaining > 0 and order.cancelled_quantity == 0, "invalid active order"
                )
                require(
                    order.expires_at is None or order.expires_at > self.clock,
                    "expired order active",
                )
                require(
                    order.reserved_cash
                    == (order.price * order.remaining if order.side == "buy" else 0),
                    "cash reservation mismatch",
                )
                require(
                    order.reserved_inventory == (order.remaining if order.side == "sell" else 0),
                    "inventory reservation mismatch",
                )
            else:
                require(order.status in {"filled", "cancelled", "expired"}, "unknown order state")
                require(
                    order.remaining == order.reserved_cash == order.reserved_inventory == 0,
                    "terminal order retains resources",
                )
                if order.status == "filled":
                    require(order.quantity == order.filled, "filled order is incomplete")
            reservations[order.owner][0] += order.reserved_cash
            reservations[order.owner][1] += order.reserved_inventory
        for owner, account in self._accounts.items():
            require(
                all(type(value) is int and value >= 0 for value in _record(account).values()),
                f"invalid account balance: {owner}",
            )
            require(account.cash == expected_cash[owner], f"cash ledger mismatch: {owner}")
            require(
                account.inventory == expected_inventory[owner],
                f"inventory ledger mismatch: {owner}",
            )
            require(
                [account.reserved_cash, account.reserved_inventory] == reservations[owner],
                f"aggregate reservation mismatch: {owner}",
            )
            require(account.cash >= account.reserved_cash, f"overreserved cash: {owner}")
            require(account.inventory >= account.reserved_inventory, f"overreserved stock: {owner}")
        require(
            sum(a.cash for a in self._accounts.values()) == self._initial_cash, "cash not conserved"
        )
        require(
            sum(a.inventory for a in self._accounts.values()) == self._initial_inventory,
            "inventory not conserved",
        )
        live = [self._orders[oid] for oid in self._active_ids]
        bid = max((o.price for o in live if o.side == "buy"), default=None)
        ask = min((o.price for o in live if o.side == "sell"), default=None)
        require(bid is None or ask is None or bid < ask, "crossed resting book")
        require(
            self.last_price == (self._trades[-1]["price"] if self._trades else None),
            "last_price does not match execution history",
        )
