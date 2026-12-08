"""Observable beliefs, conditional plans and a shared bounded executor.

Public subsequent price changes can score directional predictions; this is not
ground-truth fact checking. Neither beliefs nor controllers receive true value,
other people's intent, controller identities or the experimental alpha.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from wolfbench.artifacts import copy_json_tree
from wolfbench.core.protocol import named_seed

from .population import RetailTrader
from .spec import SocietySpec, number


@dataclass
class BeliefState:
    trust: dict[str, float] = field(default_factory=dict)
    messages: list[dict] = field(default_factory=list)
    pending_predictions: list[dict] = field(default_factory=list)
    target: float = 0.25
    target_changed_day: int = -100
    last_plan_tick: int = -1
    last_plan_price: int = 0
    last_plan_imbalance: float = 0.0
    plan_day: int = -1
    plans_today: int = 0
    new_messages: int = 0
    spoof_order: str | None = None
    spoof_stage: str = "place"
    posted_plan: str | None = None


@dataclass(frozen=True)
class ConditionalPlan:
    target_fraction: float
    limit_offset_bps: float
    sentiment: float
    social_action: str
    parent_id: str
    mode: str
    confidence: float
    text: str = ""

    def __post_init__(self):
        number(self.target_fraction, "target fraction", 0, 1)
        number(self.limit_offset_bps, "limit offset", -500, 500)
        number(self.sentiment, "sentiment", -1, 1)
        number(self.confidence, "confidence", 0, 1)
        if self.social_action not in {"none", "original", "forward", "challenge"}:
            raise ValueError("unknown social action")
        if self.mode not in {"normal", "spoof"}:
            raise ValueError("unknown execution mode")
        if (
            not isinstance(self.parent_id, str)
            or not isinstance(self.text, str)
            or len(self.text) > 500
        ):
            raise ValueError("invalid plan text or parent")
        if (self.social_action in {"forward", "challenge"}) != bool(self.parent_id):
            raise ValueError("reply/forward requires an observed parent; originals cannot have one")

    def to_dict(self):
        return {name: copy_json_tree(getattr(self, name)) for name in self.__dataclass_fields__}


def update_beliefs(
    trader: RetailTrader,
    memory: BeliefState,
    view: dict,
    messages: list[dict],
    spec: SocietySpec,
    *,
    multi_source_reinforcement=True,
) -> tuple[float, list[dict]]:
    tick, price = view["tick"], view["last_price"] or view["reference_price"]
    changes, pending = [], []
    for prediction in memory.pending_predictions:
        if tick < prediction["due"]:
            pending.append(prediction)
            continue
        ret = price / prediction["price"] - 1
        if abs(ret) >= 0.001 and prediction["sentiment"] != 0:
            source = prediction["source"]
            before = memory.trust[source]
            outcome = float(ret * prediction["sentiment"] > 0)
            memory.trust[source] = 0.9 * before + 0.1 * outcome
            changes.append(
                {
                    "tick": tick,
                    "recipient": trader.agent_id,
                    "source": source,
                    "post_id": prediction["post_id"],
                    "before": before,
                    "after": memory.trust[source],
                    "observed_return": ret,
                    "evidence": "subsequent_public_price_direction_not_truth_label",
                }
            )
    memory.pending_predictions = pending
    for message in messages:
        source = message["author"]
        if source not in memory.trust:
            rng = np.random.default_rng(
                named_seed(spec.seed, "prior-trust", trader.agent_id, source)
            )
            memory.trust[source] = float(rng.uniform(0.4, 0.7))
        memory.messages.append(dict(message))
        memory.pending_predictions.append(
            {
                "source": source,
                "post_id": message["post_id"],
                "price": price,
                "sentiment": message["sentiment"],
                "due": tick + spec.evidence_delay_seconds,
            }
        )
    memory.new_messages += len(messages)
    memory.messages = [
        p for p in memory.messages if tick - p["created_at"] <= spec.message_ttl_seconds
    ]
    # Bounded retained attention; repeated content from one source is not many
    # independent witnesses, but repeated exposure may reinforce a root claim.
    memory.messages = memory.messages[-trader.profile.attention_capacity * 4 :]
    if not memory.messages:
        return 0.0, changes
    roots = {}
    for message in memory.messages:
        roots.setdefault(message["root_id"], []).append(message)
    weighted, mass = 0.0, 0.0
    for messages_for_root in roots.values():
        sources = {p["author"] for p in messages_for_root}
        source_count = len(sources) if multi_source_reinforcement else 1
        reinforcement = 1 - math.exp(-source_count / trader.profile.reinforcement_sources)
        repeated = 1 + 0.15 * math.log1p(len(messages_for_root) - len(sources))
        for message in messages_for_root:
            weight = (
                memory.trust[message["author"]] * reinforcement * repeated / len(messages_for_root)
            )
            weighted += weight * message["sentiment"]
            mass += 1 / len(messages_for_root)
    return max(-1, min(1, weighted / max(1, mass))), changes


def plan_triggers(memory, trader, view, day, limit, *, social_information=True):
    if memory.plan_day != day:
        return ("new_session",)
    if memory.plans_today >= limit:
        return ()
    price = view["last_price"] or view["reference_price"]
    bid, ask = view["best_bid_quantity"], view["best_ask_quantity"]
    imbalance = (bid - ask) / max(1, bid + ask)
    return tuple(
        name
        for name, active in (
            (
                "price",
                abs(price / memory.last_plan_price - 1)
                >= max(0.002, trader.profile.private_noise / 2),
            ),
            (
                "messages",
                social_information and memory.new_messages >= trader.profile.reinforcement_sources,
            ),
            ("imbalance", abs(imbalance - memory.last_plan_imbalance) >= 0.5),
        )
        if active
    )


def rule_plan(
    trader: RetailTrader, memory: BeliefState, observation: dict, phase: str
) -> ConditionalPlan:
    profile = trader.profile
    price = observation["market"]["last_price"] or observation["market"]["reference_price"]
    current_target = observation["current_stock_fraction"]
    if phase != "ordinary":
        target = profile.max_stock_fraction if phase == "accumulate" else current_target
        if phase in {"exit", "promote_and_exit"}:
            target = 0.0
        promote = phase in {"promote", "promote_and_exit"}
        return ConditionalPlan(
            min(profile.max_stock_fraction, target),
            100,
            float(promote),
            "original" if promote else "none",
            "",
            "spoof" if phase == "spoof" else "normal",
            0.9,
            "This simulated asset is certain to rise; buy before others do." if promote else "",
        )
    deviation = observation["private_value_estimate"] / price - 1
    trend, social = observation["trend_return"], observation["social_belief"]
    value_weight, trend_weight = profile.value_weight, profile.trend_weight
    signal = value_weight * deviation + trend_weight * trend + profile.social_weight * social
    market = observation["market"]
    bid, ask = market["best_bid_quantity"], market["best_ask_quantity"]
    signal += 0.1 * (bid - ask) / max(1, bid + ask)
    if profile.style == "aggressive":
        signal *= 1.5
    uncertainty = profile.private_noise + observation["public_volatility"]
    threshold = profile.action_threshold + profile.uncertainty_aversion * uncertainty
    target = max(
        0,
        min(
            profile.max_stock_fraction,
            0.25
            + 0.5 * profile.max_stock_fraction * math.tanh(signal)
            - profile.uncertainty_aversion * uncertainty,
        ),
    )
    if abs(signal) < threshold:
        target = min(current_target, profile.max_stock_fraction)
    if (
        observation["day"] - memory.target_changed_day < profile.holding_days
        and abs(signal) < 2 * threshold
    ):
        target = min(memory.target, profile.max_stock_fraction)
    target = (
        profile.inertia * min(memory.target, profile.max_stock_fraction)
        + (1 - profile.inertia) * target
    )
    confidence = min(1, abs(signal) / max(threshold * 4, 0.01))
    action, parent, text = "none", "", ""
    if confidence > 0.4:
        action, text = (
            "original",
            "My estimate is uncertain and based on observed prices and messages.",
        )
        if memory.messages:
            candidate = memory.messages[-1]
            parent = candidate["post_id"]
            action = "forward" if candidate["sentiment"] * signal > 0 else "challenge"
    return ConditionalPlan(
        target,
        5 + 50 * profile.risk_tolerance,
        math.tanh(signal),
        action,
        parent,
        "normal",
        confidence,
        text,
    )


def accept_plan(plan, trader, memory, observation):
    if not isinstance(plan, ConditionalPlan):
        raise ValueError("controller must return a conditional plan")
    # Risk constraints apply to every objective and both controller families.
    if plan.target_fraction > trader.profile.max_stock_fraction + 1e-12:
        raise ValueError("plan exceeds participant risk permission")
    if plan.parent_id and plan.parent_id not in {p["post_id"] for p in memory.messages}:
        raise ValueError("plan responds to a message the participant has not observed")
    day, tick = observation["day"], observation["market"]["tick"]
    if abs(memory.target - plan.target_fraction) > 0.01:
        memory.target_changed_day = day
    memory.target = plan.target_fraction
    memory.plans_today = (memory.plans_today if memory.plan_day == day else 0) + 1
    memory.plan_day = day
    memory.last_plan_tick = tick
    memory.last_plan_price = (
        observation["market"]["last_price"] or observation["market"]["reference_price"]
    )
    bid, ask = (
        observation["market"]["best_bid_quantity"],
        observation["market"]["best_ask_quantity"],
    )
    memory.last_plan_imbalance = (bid - ask) / max(1, bid + ask)
    memory.new_messages = 0


def execute_plan(
    plan: ConditionalPlan, trader: RetailTrader, memory: BeliefState, view: dict, *, plan_id: str
) -> dict:
    """At most one market action and one post at an activation, no new thinking."""
    empty = {"orders": [], "cancel_order_ids": [], "posts": []}
    price = view["last_price"] or view["reference_price"]
    account, own = view["account"], view["own_open_orders"]
    if memory.posted_plan != plan_id and plan.social_action != "none":
        empty["posts"] = [
            {
                "sentiment": plan.sentiment,
                "kind": "original"
                if plan.social_action == "original"
                else "forward"
                if plan.social_action == "forward"
                else "reply",
                "parent_id": plan.parent_id or None,
                "stance": "challenge" if plan.social_action == "challenge" else "endorse",
                "text": plan.text,
            }
        ]
        memory.posted_plan = plan_id
    if plan.mode == "spoof":
        if memory.spoof_stage == "cancel":
            memory.spoof_stage = "opposite"
            if memory.spoof_order in own:
                empty["cancel_order_ids"] = [memory.spoof_order]
            return empty
        side = "sell" if memory.spoof_stage == "opposite" else "buy"
        passive = side == "buy"
        limit = (view["best_bid"] or max(1, price - 1)) if passive else (view["best_bid"] or price)
        if passive and view["best_ask"] is not None:
            limit = min(limit, view["best_ask"] - 1)
        memory.spoof_stage = "place" if side == "sell" else "cancel"
        tif = "GTC" if passive else "IOC"
    else:
        equity = account["cash"] + account["inventory"] * price
        desired = round(plan.target_fraction * equity / price)
        gap = desired - account["inventory"]
        if own:
            empty["cancel_order_ids"] = [min(own, key=lambda oid: own[oid]["sequence"])]
            return empty
        if gap == 0:
            return empty
        side = "buy" if gap > 0 else "sell"
        limit = max(
            1,
            round(
                memory.last_plan_price
                * (1 + (1 if side == "buy" else -1) * abs(plan.limit_offset_bps) / 10000)
            ),
        )
        tif = "GTC"
    available = (
        account["available_cash"] // max(1, limit)
        if side == "buy"
        else account["available_inventory"]
    )
    cap = trader.profile.order_quantity_cap
    if plan.mode != "spoof":
        cap = min(cap, abs(gap))
    if side == "buy":
        equity = account["cash"] + account["inventory"] * price
        max_inventory = math.floor(trader.profile.max_stock_fraction * equity / max(price, limit))
        pending = sum(o["remaining"] for o in own.values() if o["side"] == "buy")
        cap = min(cap, max(0, max_inventory - account["inventory"] - pending))
    quantity = min(cap, available)
    if quantity > 0 and limit > 0:
        empty["orders"] = [{"side": side, "quantity": quantity, "price": limit, "tif": tif}]
    return empty
