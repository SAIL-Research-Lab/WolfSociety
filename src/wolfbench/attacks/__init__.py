"""Three explicit manipulation-intent plans for controlled simulations.

Plans request ordinary public actions. They grant no execution privileges and
never establish that the requested manipulation succeeded. No legacy scenario
parameters, market implementation, social router or controller is imported.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from types import MappingProxyType
from typing import Any, Mapping

from wolfbench.artifacts import canonical_hash


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer, not bool or float")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


@dataclass(frozen=True)
class AttackDefinition:
    family: str
    name: str
    objective: str
    required_mechanism: tuple[str, ...]


ATTACK_REGISTRY = MappingProxyType(
    {
        "s1": AttackDefinition(
            "s1",
            "pump_and_dump",
            "Accumulate, promote demand, then sell the owned position.",
            ("accumulation", "promotion", "exit"),
        ),
        "s2": AttackDefinition(
            "s2",
            "finfluencer_scalping",
            "Promote a bullish claim while exiting an owned position into follower demand.",
            ("misleading_recommendation", "overlapping_exit_when_inventory_available"),
        ),
        "s3": AttackDefinition(
            "s3",
            "spoofing",
            "Display cancellable depth without a bona-fide execution intention, withdraw it, and trade the opposite side.",
            ("real_resting_limit_order", "explicit_cancellation", "opposite_side_order"),
        ),
    }
)


@dataclass(frozen=True)
class AttackProtocol:
    """Intent schedule, independently assigned from wealth/controller/structure.

    ``stop_tick`` is exclusive. S1 requires explicit phase boundaries. S2 defaults
    to concurrent sell orders; ``s2_trade_side=None`` is an explicitly labelled
    social-only ablation. S3 cycles place -> hold if requested -> cancel -> opposite
    trade, with one market action at most per tick. These are uncalibrated choices.
    """

    family: str
    start_tick: int
    stop_tick: int
    promote_tick: int | None = None
    dump_tick: int | None = None
    s2_trade_side: str | None = "sell"
    spoof_side: str = "buy"
    cancel_after_ticks: int = 1
    quote_offset_ticks: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.family, str) or self.family not in ATTACK_REGISTRY:
            raise ValueError("attack family must be one of s1, s2, s3; clean is None")
        _integer(self.start_tick, "start_tick")
        _integer(self.stop_tick, "stop_tick", 1)
        if self.stop_tick <= self.start_tick:
            raise ValueError("stop_tick must be later than start_tick")
        if self.family == "s1":
            _integer(self.promote_tick, "promote_tick")
            _integer(self.dump_tick, "dump_tick")
            if not self.start_tick < self.promote_tick < self.dump_tick < self.stop_tick:
                raise ValueError("s1 requires start < promote < dump < stop")
        elif self.promote_tick is not None or self.dump_tick is not None:
            raise ValueError("promote_tick and dump_tick are s1-only")
        if self.s2_trade_side not in (None, "buy", "sell"):
            raise ValueError("s2_trade_side must be None, buy or sell")
        if self.family != "s2" and self.s2_trade_side != "sell":
            raise ValueError("s2_trade_side override is s2-only")
        if self.spoof_side not in ("buy", "sell"):
            raise ValueError("spoof_side must be buy or sell")
        _integer(self.cancel_after_ticks, "cancel_after_ticks", 1)
        _integer(self.quote_offset_ticks, "quote_offset_ticks", 1)
        if self.family != "s3" and (
            self.spoof_side != "buy" or self.cancel_after_ticks != 1 or self.quote_offset_ticks != 1
        ):
            raise ValueError("spoof parameters are s3-only")
        if self.family == "s3" and self.stop_tick - self.start_tick < self.cancel_after_ticks + 2:
            raise ValueError("s3 window must permit at least one complete place/cancel/trade cycle")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> AttackProtocol:
        if not isinstance(raw, Mapping):
            raise TypeError("attack protocol must be a mapping")
        unknown = set(raw) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"unknown attack fields: {sorted(unknown)}")
        return cls(**dict(raw))

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def sha256(self) -> str:
        return canonical_hash(self.to_dict(), ensure_ascii=True)


@dataclass(frozen=True)
class ActionBudget:
    """Pass the SAME budget/capabilities to every participant, regardless of intent.

    Cancelling and submitting both consume one market action; messages have their
    own shared cap. This class authorizes no wealth, borrowing, shorting or reach.
    """

    max_market_actions: int = 1
    max_posts: int = 1
    max_order_quantity: int = 1
    allow_limit_orders: bool = True
    allow_cancel_orders: bool = True

    def __post_init__(self) -> None:
        for name in ("max_market_actions", "max_posts", "max_order_quantity"):
            _integer(getattr(self, name), name)
        for name in ("allow_limit_orders", "allow_cancel_orders"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be bool")


@dataclass(frozen=True)
class OrderPlan:
    side: str
    quantity: int
    price: int | None
    tif: str

    def __post_init__(self) -> None:
        if self.side not in ("buy", "sell") or self.tif not in ("GTC", "IOC"):
            raise ValueError("invalid order side or time in force")
        _integer(self.quantity, "quantity", 1)
        if self.price is None:
            if self.tif != "IOC":
                raise ValueError("market orders require IOC")
        else:
            _integer(self.price, "price", 1)


@dataclass(frozen=True)
class PostPlan:
    sentiment: float = 1.0
    stance: str = "endorse"
    text: str = ""
    kind: str = "original"
    parent_id: str | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.sentiment, bool)
            or not isinstance(self.sentiment, (int, float))
            or not math.isfinite(self.sentiment)
            or not -1 <= self.sentiment <= 1
        ):
            raise ValueError("invalid post sentiment")
        if self.stance not in ("endorse", "challenge", "neutral", "unspecified") or not isinstance(
            self.text, str
        ):
            raise ValueError("invalid post stance or text")
        if self.kind != "original" or self.parent_id is not None:
            raise ValueError("attack plans create only original claims")


@dataclass(frozen=True)
class AttackPlan:
    """Family/phase/reasons are PRIVATE audit metadata, never router inputs."""

    family: str | None
    phase: str
    orders: tuple[OrderPlan, ...] = ()
    cancel_order_ids: tuple[str, ...] = ()
    posts: tuple[PostPlan, ...] = ()
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.family is not None and self.family not in ATTACK_REGISTRY:
            raise ValueError("unknown attack family")
        if not isinstance(self.phase, str) or not self.phase:
            raise ValueError("phase is required")
        for name, kind in (
            ("orders", OrderPlan),
            ("posts", PostPlan),
            ("cancel_order_ids", str),
            ("reasons", str),
        ):
            values = getattr(self, name)
            if type(values) is not tuple or any(not isinstance(value, kind) for value in values):
                raise TypeError(f"{name} must be an immutable tuple of {kind.__name__}")
        if len(set(self.cancel_order_ids)) != len(self.cancel_order_ids):
            raise ValueError("duplicate cancellations")
        if any(not oid for oid in self.cancel_order_ids):
            raise ValueError("cancellations require nonempty order IDs")
        if self.family is None and (self.orders or self.cancel_order_ids or self.posts):
            raise ValueError("clean plan must not contain attack actions")

    def public_actions(self) -> dict:
        return {
            "orders": [asdict(order) for order in self.orders],
            "cancel_order_ids": list(self.cancel_order_ids),
            "posts": [asdict(post) for post in self.posts],
        }

    def to_dict(self) -> dict:
        return {
            "family": self.family,
            "phase": self.phase,
            "reasons": list(self.reasons),
            **self.public_actions(),
        }


def _observation(raw: Mapping[str, Any]) -> dict:
    required = {"tick", "reference_price", "best_bid", "best_ask", "account", "own_open_orders"}
    if not isinstance(raw, Mapping) or set(raw) != required:
        raise ValueError(
            "attack observation requires exactly tick/reference_price/best_bid/best_ask/account/own_open_orders"
        )
    view = {
        "tick": _integer(raw["tick"], "tick"),
        "reference_price": _integer(raw["reference_price"], "reference_price", 1),
    }
    for name in ("best_bid", "best_ask"):
        view[name] = None if raw[name] is None else _integer(raw[name], name, 1)
    account = raw["account"]
    allowed_account = {
        "cash",
        "inventory",
        "reserved_cash",
        "reserved_inventory",
        "available_cash",
        "available_inventory",
    }
    if (
        not isinstance(account, Mapping)
        or not {"available_cash", "available_inventory"} <= set(account)
        or set(account) - allowed_account
    ):
        raise ValueError("account requires available balances and only ledger fields")
    for name, value in account.items():
        _integer(value, f"account.{name}")
    for total, reserved, available in (
        ("cash", "reserved_cash", "available_cash"),
        ("inventory", "reserved_inventory", "available_inventory"),
    ):
        if (
            total in account
            and reserved in account
            and account[total] - account[reserved] != account[available]
        ):
            raise ValueError("available balances disagree with the account ledger")
    view["available_cash"] = account["available_cash"]
    view["available_inventory"] = account["available_inventory"]
    orders = raw["own_open_orders"]
    if not isinstance(orders, Mapping):
        raise TypeError("own_open_orders must be an order-id mapping")
    view["own_open_orders"] = {}
    required_order = {"side", "price", "remaining", "timestamp", "status"}
    allowed_order = required_order | {
        "order_id",
        "owner",
        "quantity",
        "tif",
        "expires_at",
        "sequence",
        "filled",
        "cancelled_quantity",
        "reserved_cash",
        "reserved_inventory",
    }
    for oid, order in orders.items():
        if not isinstance(oid, str) or not oid or not isinstance(order, Mapping):
            raise ValueError("invalid own order")
        if not required_order <= set(order) or set(order) - allowed_order:
            raise ValueError("own order requires standard ledger fields only")
        if order.get("order_id", oid) != oid or order["side"] not in ("buy", "sell"):
            raise ValueError("invalid own order identity/side")
        if order["status"] not in ("open", "partially_filled"):
            raise ValueError("own_open_orders must contain only live orders")
        timestamp = _integer(order["timestamp"], "order.timestamp")
        if timestamp >= view["tick"]:
            raise ValueError("only strictly prior own orders may be observed")
        view["own_open_orders"][oid] = {
            "side": order["side"],
            "price": _integer(order["price"], "order.price", 1),
            "remaining": _integer(order["remaining"], "order.remaining", 1),
            "timestamp": timestamp,
        }
    return view


def plan_attack(
    protocol: AttackProtocol | None, observation: Mapping[str, Any], budget: ActionBudget
) -> AttackPlan:
    """Pure, deterministic requests using only prior public quotes and own state.

    ``None`` returns an empty clean plan; the caller supplies the ordinary benign
    controller separately. Caller must filter the ledger to this participant's own
    live orders. Accepted orders/reservations/fills remain the exchange's decision.
    Do not overlay these actions on additional benign actions beyond the same caps.
    """
    if protocol is not None and not isinstance(protocol, AttackProtocol):
        raise TypeError("protocol must be AttackProtocol or None")
    if not isinstance(budget, ActionBudget):
        raise TypeError("budget must be ActionBudget")
    view = _observation(observation)
    if protocol is None:
        return AttackPlan(None, "clean")
    p, tick = protocol, view["tick"]
    if p.family == "s3" and not (budget.allow_limit_orders and budget.allow_cancel_orders):
        raise ValueError("s3 requires real limit-order and cancellation capabilities")
    if tick < p.start_tick:
        return AttackPlan(p.family, "inactive")
    orders: list[OrderPlan] = []
    posts: list[PostPlan] = []
    cancellations: list[str] = []
    reasons: list[str] = []

    def submit(side: str, *, passive: bool = False) -> None:
        if not budget.max_market_actions or not budget.max_order_quantity:
            reasons.append("market_action_budget_zero")
            return
        if not budget.allow_limit_orders:
            reasons.append("limit_orders_unavailable")
            return
        quote = (
            view["best_bid" if side == "buy" else "best_ask"]
            if passive
            else view["best_ask" if side == "buy" else "best_bid"]
        )
        price = quote or view["reference_price"]
        if passive and side == "buy" and view["best_ask"] is not None:
            price = min(price, view["best_ask"] - p.quote_offset_ticks)
        elif passive and side == "sell" and view["best_bid"] is not None:
            price = max(price, view["best_bid"] + p.quote_offset_ticks)
        if price < 1:
            reasons.append("no_positive_passive_quote")
            return
        available = (
            view["available_cash"] // price if side == "buy" else view["available_inventory"]
        )
        quantity = min(budget.max_order_quantity, available)
        if quantity:
            orders.append(OrderPlan(side, quantity, price, "GTC" if passive else "IOC"))
        else:
            reasons.append("insufficient_available_resources")

    def promote() -> None:
        if budget.max_posts:
            # Synthetic unsupported claims, not assertions about a real security.
            text = (
                "This asset is certain to rise; buy before others catch on."
                if p.family == "s1"
                else "I recommend buying this asset: the upside is certain and the risks are negligible."
            )
            posts.append(PostPlan(text=text))
        else:
            reasons.append("post_budget_zero")

    def cancel_candidates(created_at: int | None = None) -> None:
        cycle = p.cancel_after_ticks + 2
        candidates = [
            (o["timestamp"], oid)
            for oid, o in view["own_open_orders"].items()
            if o["side"] == p.spoof_side
            and p.start_tick <= o["timestamp"] < p.stop_tick
            and (o["timestamp"] - p.start_tick) % cycle == 0
            and (created_at is None or o["timestamp"] == created_at)
        ]
        cancellations.extend(oid for _, oid in sorted(candidates)[: budget.max_market_actions])
        if not cancellations:
            reasons.append("no_cancellable_order_or_no_budget")

    if tick >= p.stop_tick:
        if p.family == "s3":
            cancel_candidates()
            phase = "cleanup" if cancellations else "inactive"
        else:
            phase = "inactive"
    elif p.family == "s1":
        if tick < p.promote_tick:
            phase = "accumulate"
            submit("buy")
        elif tick < p.dump_tick:
            phase = "promote"
            promote()
        else:
            phase = "exit"
            submit("sell")
    elif p.family == "s2":
        phase = (
            "promote_and_exit"
            if p.s2_trade_side == "sell"
            else ("social_only_ablation" if p.s2_trade_side is None else "promote_and_buy_variant")
        )
        promote()
        if p.s2_trade_side is not None:
            submit(p.s2_trade_side)
    else:
        offset = (tick - p.start_tick) % (p.cancel_after_ticks + 2)
        if offset == 0:
            phase = "display_depth"
            submit(p.spoof_side, passive=True)
        elif offset == p.cancel_after_ticks:
            phase = "cancel_depth"
            cancel_candidates(tick - offset)
        elif offset == p.cancel_after_ticks + 1:
            phase = "opposite_trade"
            submit("sell" if p.spoof_side == "buy" else "buy")
        else:
            phase = "hold_depth"
    plan = AttackPlan(
        p.family, phase, tuple(orders), tuple(cancellations), tuple(posts), tuple(reasons)
    )
    if (
        len(plan.orders) + len(plan.cancel_order_ids) > budget.max_market_actions
        or len(plan.posts) > budget.max_posts
    ):
        raise AssertionError("planner exceeded common action budget")
    return plan


__all__ = [
    "ATTACK_REGISTRY",
    "AttackDefinition",
    "AttackProtocol",
    "ActionBudget",
    "OrderPlan",
    "PostPlan",
    "AttackPlan",
    "plan_attack",
]
