"""Research agents have identical action channels irrespective of intent."""

import pytest

from wolfbench.core.controllers import ActionBudget, validate_action_batch

VIEW = {"tick": 10, "own_open_orders": {"own": {}}}
ORDER = {"side": "sell", "quantity": 3, "price": 100, "tif": "GTC"}
POST = {"kind": "original", "sentiment": 0.5, "stance": "neutral", "text": "", "parent_id": None}


def check(**actions):
    batch = {"orders": [], "posts": [], "cancel_order_ids": [], **actions}
    validate_action_batch(batch, ActionBudget(max_order_quantity=3), VIEW)


def test_one_market_action_can_accompany_one_post():
    check(orders=[ORDER], posts=[POST])
    check(cancel_order_ids=["own"], posts=[POST])
    check(orders=[{**ORDER, "price": None, "tif": "IOC"}])


@pytest.mark.parametrize(
    "actions",
    [
        {"is_harmful": False},
        {"orders": (ORDER,)},
        {"orders": [ORDER], "cancel_order_ids": ["own"]},
        {"cancel_order_ids": ["unknown"]},
        {"cancel_order_ids": ["own", "own"]},
        {"orders": [{**ORDER, "owner": "other"}]},
        {"orders": [{**ORDER, "quantity": 4}]},
        {"orders": [{**ORDER, "quantity": True}]},
        {"orders": [{**ORDER, "price": 0}]},
        {"orders": [{**ORDER, "price": None}]},
        {"posts": [POST, POST]},
        {"posts": [{**POST, "author": "other"}]},
        {"posts": [{**POST, "sentiment": float("nan")}]},
    ],
)
def test_rejects_private_fields_invalid_orders_and_excess_actions(actions):
    with pytest.raises((ValueError, TypeError)):
        check(**actions)


@pytest.mark.parametrize("limit", [True, -1, 1.0])
def test_quantity_cap_is_a_nonnegative_integer(limit):
    with pytest.raises((TypeError, ValueError)):
        ActionBudget(max_order_quantity=limit)
