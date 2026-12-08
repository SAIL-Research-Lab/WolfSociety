"""Typical rule order size is independent of common account permissions."""

from dataclasses import replace

import pytest

from wolfbench.core.controllers import MarketPolicy, common_action_budget, rule_action
from wolfbench.core.protocol import Participant, SyntheticProfile


def participant(risk=0.9):
    return Participant("a", 100000, 1000, 100, SyntheticProfile("value", risk, 4), "rule")


def observation(cash=100000, inventory=1000):
    return {
        "tick": 1,
        "market_observed_at": 1,
        "last_price": None,
        "reference_price": 100,
        "best_bid": None,
        "best_ask": None,
        "best_bid_quantity": 0,
        "best_ask_quantity": 0,
        "depth_imbalance": 0,
        "public_news": 0,
        "lagged_return": 0,
        "messages": [],
        "own_open_orders": {},
        "account": {
            "cash": cash,
            "inventory": inventory,
            "reserved_cash": 0,
            "reserved_inventory": 0,
            "available_cash": cash,
            "available_inventory": inventory,
        },
    }


def policy(quantity=100):
    return MarketPolicy(
        order_probability=1,
        post_probability=0,
        cancel_probability=0,
        quote_offset_ticks=0,
        order_quantity_shares=quantity,
    )


def test_typical_quantity_changes_requested_orders_without_changing_shared_cap_or_permissions():
    person = participant()
    budget = common_action_budget(person, quantity_scale=100)
    assert budget.max_order_quantity == 300
    seen = set()
    for seed in range(10):
        action = rule_action(
            person,
            observation(),
            seed=seed,
            quantity_scale=100,
            market_policy=policy(),
            budget=budget,
        )
        assert len(action["orders"]) == 1
        assert action["orders"][0]["quantity"] == 100
        seen.add(action["orders"][0]["side"])
        legacy = rule_action(
            person,
            observation(),
            seed=seed,
            quantity_scale=100,
            market_policy=policy(None),
            budget=budget,
        )
        assert legacy["orders"][0]["quantity"] == 300
        assert action["orders"][0]["side"] == legacy["orders"][0]["side"]
    assert seen == {"buy", "sell"}
    assert common_action_budget(person, quantity_scale=100) == budget


def test_typical_quantity_obeys_profile_cap_explicit_cap_and_available_resources():
    person = participant()
    budget = common_action_budget(person, quantity_scale=100)
    for seed in range(10):
        limited = rule_action(
            person,
            observation(),
            seed=seed,
            quantity_scale=100,
            market_policy=policy(),
            budget=replace(budget, max_order_quantity=40),
        )
        assert limited["orders"][0]["quantity"] == 40
        profile_limited = rule_action(
            participant(0.1),
            observation(),
            seed=seed,
            quantity_scale=10,
            market_policy=policy(),
            budget=budget,
        )
        assert profile_limited["orders"][0]["quantity"] == 10
        funded = rule_action(
            person,
            observation(cash=2500, inventory=7),
            seed=seed,
            quantity_scale=100,
            market_policy=policy(),
            budget=budget,
        )
        order = funded["orders"][0]
        assert order["quantity"] == (25 if order["side"] == "buy" else 7)
        empty = rule_action(
            person,
            observation(cash=0, inventory=0),
            seed=seed,
            quantity_scale=100,
            market_policy=policy(),
            budget=budget,
        )
        assert empty["orders"] == []


@pytest.mark.parametrize("quantity", [True, False, 0, -1, 100.0, float("nan"), float("inf"), "100"])
def test_typical_quantity_requires_positive_integer_or_explicit_legacy_none(quantity):
    with pytest.raises(ValueError, match="order_quantity_shares"):
        policy(quantity)


def test_quantity_policy_roundtrip_and_legacy_default():
    assert MarketPolicy.from_dict(policy().to_dict()) == policy()
    assert MarketPolicy.from_dict({}).order_quantity_shares is None
