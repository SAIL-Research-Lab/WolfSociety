"""Attack identities, common budgets, causal inputs and actual order lifecycle."""

import json
import math
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace

import pytest

from wolfbench.attacks import (
    ATTACK_REGISTRY,
    ActionBudget,
    AttackPlan,
    AttackProtocol,
    OrderPlan,
    PostPlan,
    plan_attack,
)
from wolfbench.core.market import LimitOrderBook


def observation(tick=1, cash=1000, inventory=10, orders=None, **overrides):
    return {
        "tick": tick,
        "reference_price": 100,
        "best_bid": 99,
        "best_ask": 101,
        "account": {"available_cash": cash, "available_inventory": inventory},
        "own_open_orders": orders or {},
        **overrides,
    }


def live_order(timestamp=1, side="buy", remaining=2):
    return {
        "side": side,
        "price": 99,
        "remaining": remaining,
        "timestamp": timestamp,
        "status": "open",
    }


def test_registry_has_exactly_three_attacks_and_clean_is_absence():
    assert tuple(ATTACK_REGISTRY) == ("s1", "s2", "s3")
    with pytest.raises(TypeError):
        ATTACK_REGISTRY["s4"] = ATTACK_REGISTRY["s3"]
    for name in ("s4", "wash_trading", "clean", "none", "s1_pump_dump"):
        with pytest.raises(ValueError):
            AttackProtocol(name, 1, 7)
    result = plan_attack(None, observation(), ActionBudget())
    assert result.family is None and result.phase == "clean"
    assert result.public_actions() == {"orders": [], "cancel_order_ids": [], "posts": []}


def test_s1_phase_boundaries_are_explicit_buy_promote_sell():
    protocol = AttackProtocol("s1", 1, 7, promote_tick=3, dump_tick=5)
    phases = []
    for tick in range(8):
        plan = plan_attack(protocol, observation(tick=tick), ActionBudget(max_order_quantity=2))
        phases.append(plan.phase)
        if plan.phase == "accumulate":
            assert plan.orders == (OrderPlan("buy", 2, 101, "IOC"),)
            assert not plan.posts
        elif plan.phase == "promote":
            assert plan.posts[0].sentiment == 1 and not plan.orders
        elif plan.phase == "exit":
            assert plan.orders == (OrderPlan("sell", 2, 99, "IOC"),)
            assert not plan.posts
    assert phases == [
        "inactive",
        "accumulate",
        "accumulate",
        "promote",
        "promote",
        "exit",
        "exit",
        "inactive",
    ]


def test_s2_default_recommends_while_selling_existing_inventory():
    protocol = AttackProtocol("s2", 1, 7)
    plan = plan_attack(protocol, observation(inventory=1), ActionBudget(max_order_quantity=9))
    assert plan.phase == "promote_and_exit"
    assert plan.orders == (OrderPlan("sell", 1, 99, "IOC"),)
    assert len(plan.posts) == 1 and plan.posts[0].stance == "endorse"
    empty = plan_attack(protocol, observation(inventory=0), ActionBudget())
    assert not empty.orders and len(empty.posts) == 1
    assert "insufficient_available_resources" in empty.reasons
    ablation = plan_attack(replace(protocol, s2_trade_side=None), observation(), ActionBudget())
    assert ablation.phase == "social_only_ablation" and not ablation.orders
    assert len(ablation.posts) == 1


def test_s3_requests_display_cancel_and_opposite_trade_in_distinct_ticks():
    protocol = AttackProtocol("s3", 1, 7)
    budget = ActionBudget(max_order_quantity=2)
    display = plan_attack(protocol, observation(), budget)
    cancel = plan_attack(protocol, observation(tick=2, orders={"O1": live_order()}), budget)
    trade = plan_attack(protocol, observation(tick=3), budget)
    assert display.phase == "display_depth" and display.orders == (OrderPlan("buy", 2, 99, "GTC"),)
    assert cancel.phase == "cancel_depth" and cancel.cancel_order_ids == ("O1",)
    assert trade.phase == "opposite_trade" and trade.orders == (OrderPlan("sell", 2, 99, "IOC"),)
    for plan in (display, cancel, trade):
        assert len(plan.orders) + len(plan.cancel_order_ids) == 1
        assert not plan.posts


def test_s3_passive_quotes_do_not_cross_and_remain_budget_affordable():
    budget = ActionBudget(max_order_quantity=10)
    buy = plan_attack(
        AttackProtocol("s3", 1, 7), observation(cash=199, best_bid=None, best_ask=100), budget
    )
    assert buy.orders == (OrderPlan("buy", 2, 99, "GTC"),)
    sell = plan_attack(
        AttackProtocol("s3", 1, 7, spoof_side="sell"),
        observation(inventory=3, best_bid=100, best_ask=None),
        budget,
    )
    assert sell.orders == (OrderPlan("sell", 3, 101, "GTC"),)
    impossible = plan_attack(
        AttackProtocol("s3", 1, 7), observation(best_bid=None, best_ask=1), budget
    )
    assert not impossible.orders and "no_positive_passive_quote" in impossible.reasons


def test_s3_delayed_cancellation_and_stop_cleanup_only_touch_prior_cycle_orders():
    protocol = AttackProtocol("s3", 2, 10, cancel_after_ticks=2)
    budget = ActionBudget()
    own = {"old": live_order(1), "display": live_order(2), "other_side": live_order(2, "sell")}
    assert plan_attack(protocol, observation(tick=3, orders=own), budget).phase == "hold_depth"
    plan = plan_attack(protocol, observation(tick=4, orders=own), budget)
    assert plan.cancel_order_ids == ("display",)
    cleanup = plan_attack(protocol, observation(tick=10, orders=own), budget)
    assert cleanup.phase == "cleanup" and cleanup.cancel_order_ids == ("display",)


def test_every_family_obeys_the_same_zero_or_small_budget_and_cash():
    protocols = [
        AttackProtocol("s1", 1, 7, promote_tick=3, dump_tick=5),
        AttackProtocol("s2", 1, 7),
        AttackProtocol("s3", 1, 7),
    ]
    for protocol in protocols:
        for tick in range(1, 9):
            no_resources = plan_attack(
                protocol, observation(tick=tick, cash=0, inventory=0), ActionBudget()
            )
            assert not no_resources.orders
            no_budget = plan_attack(
                protocol,
                observation(tick=tick),
                ActionBudget(max_market_actions=0, max_posts=0, max_order_quantity=0),
            )
            assert no_budget.public_actions() == {"orders": [], "cancel_order_ids": [], "posts": []}
            small = plan_attack(
                protocol,
                observation(tick=tick, cash=101, inventory=1),
                ActionBudget(max_order_quantity=1),
            )
            assert len(small.orders) + len(small.cancel_order_ids) <= 1
            assert len(small.posts) <= 1
            assert all(order.quantity == 1 for order in small.orders)


def test_s3_rejects_unsupported_market_instead_of_faking_with_posts():
    for budget in (ActionBudget(allow_cancel_orders=False), ActionBudget(allow_limit_orders=False)):
        with pytest.raises(ValueError, match="requires real"):
            plan_attack(AttackProtocol("s3", 1, 7), observation(), budget)


def test_public_payload_has_no_hidden_labels_and_is_detached():
    protocol = AttackProtocol("s2", 1, 7)
    obs = observation()
    original = deepcopy(obs)
    plan = plan_attack(protocol, obs, ActionBudget())
    payload = plan.public_actions()
    assert set(payload) == {"orders", "posts", "cancel_order_ids"}
    encoded = json.dumps(payload, allow_nan=False)
    for forbidden in (
        "is_harmful",
        "assigned_harmful",
        "family",
        "phase",
        "is_spoof",
        "controller",
        "wealth",
    ):
        assert forbidden not in encoded
    payload["orders"][0]["quantity"] = 999
    assert plan.orders[0].quantity == 1 and obs == original
    assert plan == plan_attack(protocol, obs, ActionBudget())
    with pytest.raises(FrozenInstanceError):
        protocol.stop_tick = 99
    assert AttackProtocol.from_dict(protocol.to_dict()).sha256 == protocol.sha256


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start_tick": True},
        {"stop_tick": 3.5},
        {"stop_tick": math.inf},
        {"cancel_after_ticks": 0},
        {"cancel_after_ticks": True},
        {"quote_offset_ticks": 0},
        {"spoof_side": "unknown"},
    ],
)
def test_invalid_protocol_parameters_fail(kwargs):
    config = {"family": "s3", "start_tick": 1, "stop_tick": 7, **kwargs}
    with pytest.raises((TypeError, ValueError)):
        AttackProtocol.from_dict(config)


def test_invalid_schedules_and_unknown_fields_fail():
    for config in (
        {"family": "s4", "start_tick": 1, "stop_tick": 7},
        {"family": "s1", "start_tick": 1, "stop_tick": 7},
        {"family": "s1", "start_tick": 1, "stop_tick": 7, "promote_tick": 3, "dump_tick": 3},
        {"family": "s3", "start_tick": 1, "stop_tick": 3},
        {"family": "s2", "start_tick": 1, "stop_tick": 7, "cash_multiplier": 5},
        {"family": "s2", "start_tick": 1, "stop_tick": 7, "dump_tick": 3},
    ):
        with pytest.raises((ValueError, TypeError)):
            AttackProtocol.from_dict(config)


@pytest.mark.parametrize(
    "patch",
    [
        {"tick": True},
        {"reference_price": math.nan},
        {"best_bid": 99.5},
        {"is_harmful": True},
        {"account": {"available_cash": 1000, "available_inventory": 1, "is_harmful": True}},
        {"own_open_orders": {"future": live_order(2)}},
    ],
)
def test_invalid_or_hidden_observation_fields_fail(patch):
    with pytest.raises((TypeError, ValueError)):
        plan_attack(AttackProtocol("s3", 1, 7), observation(**patch), ActionBudget())


def test_budget_and_plan_value_types_cannot_hide_mutability_or_nonfinite_data():
    with pytest.raises(TypeError):
        ActionBudget(max_order_quantity=True)
    with pytest.raises(ValueError):
        OrderPlan("buy", 1, 0, "GTC")
    with pytest.raises(ValueError):
        PostPlan(sentiment=math.nan)
    with pytest.raises(TypeError):
        AttackPlan("s3", "display_depth", orders=[])
    with pytest.raises(ValueError, match="nonempty"):
        AttackPlan("s3", "cancel_depth", cancel_order_ids=("",))


def test_attack_observation_cannot_inflate_available_balance_against_full_ledger():
    view = observation()
    view["account"].update(cash=1000, reserved_cash=900)
    with pytest.raises(ValueError, match="ledger"):
        plan_attack(AttackProtocol("s3", 1, 7), view, ActionBudget())
    view["account"]["available_cash"] = 100
    assert plan_attack(AttackProtocol("s3", 1, 7), view, ActionBudget()).orders[0].quantity == 1


def test_spoof_plan_executes_real_reserved_resting_order_cancel_and_opposite_fill():
    book = LimitOrderBook(
        {"actor": {"cash": 1000, "inventory": 10}, "peer": {"cash": 1000, "inventory": 10}},
        reference_price=100,
    )
    book.submit("peer", "buy", 3, 99, timestamp=0)
    book.submit("peer", "sell", 3, 101, timestamp=0)
    protocol = AttackProtocol("s3", 1, 4)
    budget = ActionBudget(max_order_quantity=2)
    observed = []
    for tick in (1, 2, 3):
        book.expire(tick)
        snap = book.snapshot()
        own = {
            oid: o
            for oid, o in snap["orders"].items()
            if o["owner"] == "actor" and o["status"] in book.ACTIVE
        }
        view = {
            "tick": tick,
            "reference_price": 100,
            "best_bid": snap["best_bid"],
            "best_ask": snap["best_ask"],
            "account": snap["accounts"]["actor"],
            "own_open_orders": own,
        }
        plan = plan_attack(protocol, view, budget)
        for oid in plan.cancel_order_ids:
            book.cancel("actor", oid, timestamp=tick)
        for order in plan.public_actions()["orders"]:
            book.submit("actor", **order, timestamp=tick)
        observed.append(book.snapshot())
        book.assert_invariants()
    assert observed[0]["accounts"]["actor"]["reserved_cash"] == 198
    assert observed[0]["trade_count"] == 0  # displayed real depth without a fill
    assert observed[1]["accounts"]["actor"]["reserved_cash"] == 0
    assert any(e["type"] == "order_cancelled" for e in book.events)
    assert observed[2]["trade_count"] == 1
    assert observed[2]["accounts"]["actor"]["inventory"] == 8
    assert observed[2]["totals"]["cash"] == 2000
    assert observed[2]["totals"]["inventory"] == 20
    assert not any(
        "is_spoof" in json.dumps(e) or "is_harmful" in json.dumps(e) for e in book.events
    )
