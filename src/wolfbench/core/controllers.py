"""Validate a retail participant's public requests before any side effect."""

from collections.abc import Mapping
from dataclasses import dataclass

from .market import validate_order_terms
from .social import Post


@dataclass(frozen=True)
class ActionBudget:
    """All intents share one market action and one post per activation."""

    max_order_quantity: int

    def __post_init__(self):
        if type(self.max_order_quantity) is not int:
            raise TypeError("max_order_quantity must be an integer")
        if self.max_order_quantity < 0:
            raise ValueError("max_order_quantity must be nonnegative")


def validate_action_batch(action: Mapping, budget: ActionBudget, observation: Mapping) -> None:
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
    if len(action["orders"]) + len(action["cancel_order_ids"]) > 1:
        raise ValueError("shared market action budget exceeded")
    if len(action["posts"]) > 1:
        raise ValueError("shared post budget exceeded")
    for order in action["orders"]:
        if not isinstance(order, Mapping) or set(order) != {"side", "quantity", "price", "tif"}:
            raise ValueError("order must contain only public order fields")
        validate_order_terms(**order)
        if order["quantity"] > budget.max_order_quantity:
            raise ValueError("order exceeds common quantity cap")
    cancellations = action["cancel_order_ids"]
    if any(not isinstance(oid, str) or not oid for oid in cancellations):
        raise ValueError("cancellations require nonempty order IDs")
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
