"""Small public controller contract and the uncalibrated diagnostic rule.

Controllers read one participant's pre-execution observation and request an
ordinary action batch. The runtime owns transport, exchange execution, shared
budgets and audit labels. This module has no attack assignment or market access.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping, TypedDict

from wolfbench.attacks import ActionBudget, OrderPlan

from .protocol import Participant
from .social import Post, keyed_uniform


class Observation(TypedDict):
    tick: int
    market_observed_at: int
    last_price: int | None
    reference_price: int
    best_bid: int | None
    best_ask: int | None
    account: dict[str, int]
    own_open_orders: dict[str, dict[str, Any]]
    best_bid_quantity: int
    best_ask_quantity: int
    depth_imbalance: float
    public_news: float
    lagged_return: float
    messages: list[dict[str, Any]]


class ActionBatch(TypedDict):
    orders: list[dict[str, Any]]
    cancel_order_ids: list[str]
    posts: list[dict[str, Any]]


@dataclass(frozen=True)
class MarketPolicy:
    """Explicit engineering policy, not an estimate of per-human event rates."""

    order_probability: float = 0.65
    post_probability: float = 0.25
    cancel_probability: float = 0.15
    quote_offset_ticks: int = 3
    version: str = "rule_market_policy_v1"
    order_quantity_shares: int | None = None

    def __post_init__(self):
        for name in ("order_probability", "post_probability", "cancel_probability"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite in [0,1]")
        if type(self.quote_offset_ticks) is not int or self.quote_offset_ticks < 0:
            raise ValueError("quote_offset_ticks must be a nonnegative integer")
        if self.order_quantity_shares is not None and (
            type(self.order_quantity_shares) is not int or self.order_quantity_shares < 1
        ):
            raise ValueError("order_quantity_shares must be a positive integer or None")
        if self.version != "rule_market_policy_v1":
            raise ValueError("unsupported market policy version")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MarketPolicy:
        if not isinstance(raw, Mapping) or set(raw) - {f.name for f in fields(cls)}:
            raise ValueError("unknown market policy fields")
        return cls(**dict(raw))

    def to_dict(self) -> dict:
        return asdict(self)


def common_action_budget(participant: Participant, *, quantity_scale: int = 1) -> ActionBudget:
    """The same profile-based quantity cap under every assigned intent."""
    if not isinstance(participant, Participant):
        raise TypeError("participant must be an immutable Participant")
    if type(quantity_scale) is not int or quantity_scale < 1:
        raise ValueError("quantity_scale must be a positive integer")
    return ActionBudget(
        max_order_quantity=quantity_scale * (1 + int(3 * participant.profile.risk_tolerance))
    )


def validate_action_batch(
    action: Mapping[str, Any], budget: ActionBudget, observation: Observation
) -> None:
    """Reject malformed/hidden requests before any side effect.

    Economic admission and final ownership are independently checked by the
    exchange. A cancel and a submit consume separate market actions; neither can
    be appended to a controller's batch without counting against the common cap.
    """
    if not isinstance(budget, ActionBudget):
        raise TypeError("budget must be ActionBudget")
    if not isinstance(action, Mapping) or set(action) != {"orders", "cancel_order_ids", "posts"}:
        raise ValueError("action batch must contain exactly the public action fields")
    if any(type(action[name]) is not list for name in action):
        raise TypeError("action batch entries must be lists")
    if len(action["orders"]) + len(action["cancel_order_ids"]) > budget.max_market_actions:
        raise ValueError("shared market action budget exceeded")
    if len(action["posts"]) > budget.max_posts:
        raise ValueError("shared post budget exceeded")
    for order in action["orders"]:
        if not isinstance(order, Mapping) or set(order) != {"side", "quantity", "price", "tif"}:
            raise ValueError("order must contain only public order fields")
        parsed = OrderPlan(**dict(order))
        if (
            parsed.price is not None and not budget.allow_limit_orders
        ) or parsed.quantity > budget.max_order_quantity:
            raise ValueError("order exceeds common capability or quantity cap")
    cancellations = action["cancel_order_ids"]
    if any(not isinstance(oid, str) or not oid for oid in cancellations):
        raise ValueError("cancellations require nonempty order IDs")
    if len(set(cancellations)) != len(cancellations):
        raise ValueError("duplicate cancellations")
    if cancellations and not budget.allow_cancel_orders:
        raise ValueError("cancellation is unavailable under the common capability")
    if any(oid not in observation["own_open_orders"] for oid in cancellations):
        raise ValueError("can request cancellation only of an observed own live order")
    for post in action["posts"]:
        if not isinstance(post, Mapping) or set(post) != {
            "sentiment",
            "stance",
            "text",
            "kind",
            "parent_id",
        }:
            raise ValueError("post must contain only public content fields")
        Post(
            post_id="validation", author="validation", created_at=observation["tick"], **dict(post)
        )


def rule_action(
    participant: Participant,
    observation: Observation,
    *,
    seed: int,
    budget: ActionBudget | None = None,
    market_policy: MarketPolicy | None = None,
    quantity_scale: int = 1,
) -> ActionBatch:
    """Illustrative heterogeneous policy; coefficients have no empirical claim.

    The default budget, random coordinates and coefficients preserve the previous
    diagnostic rule's trajectory. Supplying a smaller common cap only restricts
    requests; it does not silently grant another action channel.
    """
    scaled_budget = common_action_budget(participant, quantity_scale=quantity_scale)
    budget = scaled_budget if budget is None else budget
    policy = MarketPolicy() if market_policy is None else market_policy
    if not isinstance(policy, MarketPolicy):
        raise TypeError("market_policy must be MarketPolicy")
    if not isinstance(budget, ActionBudget):
        raise TypeError("budget must be ActionBudget")
    owner, tick = participant.agent_id, observation["tick"]
    seen = observation["messages"]
    signal = sum(p["sentiment"] for p in seen) / max(len(seen), 1)
    profile = participant.profile
    social_weight = 1.8 if profile.style == "social" else 0.5
    trend_weight = 40 if profile.style == "trend" else 5
    news_weight = 0.8 if profile.style == "value" else 0.3
    bias = (
        social_weight * signal
        + trend_weight * observation["lagged_return"]
        + news_weight * observation["public_news"]
        + 0.5 * observation["depth_imbalance"]
    )
    side = (
        "buy"
        if keyed_uniform(seed, "side", owner, tick) < 1 / (1 + math.exp(-max(-20, min(20, bias))))
        else "sell"
    )
    active_order = keyed_uniform(seed, "order_opportunity", owner, tick) < policy.order_probability
    quantity = min(scaled_budget.max_order_quantity, budget.max_order_quantity)
    # A typical order size is a policy choice, not a participant's permission cap.
    # None preserves the original diagnostic policy and default v2 trajectories.
    if policy.order_quantity_shares is not None:
        quantity = min(quantity, policy.order_quantity_shares)
    price = observation["last_price"] or observation["reference_price"]
    width = policy.quote_offset_ticks
    offset = int(keyed_uniform(seed, "offset", owner, tick) * (2 * width + 1)) - width
    limit = max(1, price + offset)
    account = observation["account"]
    available = (
        account["available_cash"] // limit if side == "buy" else account["available_inventory"]
    )
    quantity = min(quantity, available)
    post = None
    if (
        budget.max_posts
        and keyed_uniform(seed, "post_opportunity", owner, tick) < policy.post_probability
    ):
        post = {
            "sentiment": math.tanh(bias),
            "kind": "original",
            "parent_id": None,
            "stance": "unspecified",
            "text": "",
        }
        if seen and keyed_uniform(seed, "forward", owner, tick) < 0.3:
            parent = seen[0]
            post.update(
                kind="forward",
                parent_id=parent["post_id"],
                sentiment=parent["sentiment"],
                stance="unspecified",
            )
    cancel = []
    own = observation["own_open_orders"]
    if (
        budget.max_market_actions
        and budget.allow_cancel_orders
        and own
        and keyed_uniform(seed, "cancel", owner, tick) < policy.cancel_probability
    ):
        cancel = [min(own, key=lambda key: (own[key]["timestamp"], key))]
    action = {
        "orders": [{"side": side, "quantity": quantity, "price": limit, "tif": "GTC"}]
        if budget.max_market_actions
        and budget.allow_limit_orders
        and active_order
        and quantity
        and not cancel
        else [],
        "cancel_order_ids": cancel,
        "posts": [post] if post else [],
    }
    validate_action_batch(action, budget, observation)
    return action


__all__ = [
    "Observation",
    "ActionBatch",
    "ActionBudget",
    "MarketPolicy",
    "common_action_budget",
    "validate_action_batch",
    "rule_action",
]
