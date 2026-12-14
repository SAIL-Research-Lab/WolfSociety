"""Explicit, bounded interventions on genuine day-three checkpoints.

These are idealized diagnostics: identity-based publication prevention, a
truthful retrospective fundamental announcement, and redeployment of existing
external cash into bids. They neither erase misinformation nor identify pure
psychological mechanisms. Rule controllers currently ignore the announcement.
"""

from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np

from wolfbench.artifacts import canonical_hash, copy_json_tree
from wolfbench.core.evaluation import reconcile, replay_accounts
from wolfbench.core.protocol import named_seed

from .spec import SocietySpec

POLICY_NAMES = ("continue", "stop", "stop_correct", "stop_support", "stop_correct_support")
_PREFIX_LISTS = ("daily", "decisions", "trust_events", "probes", "plans", "belief_observations")
_CORRECTION_TEXT = (
    "Official audited fundamental at the stated past timestamp. This is not a promise of "
    "execution, a guaranteed price, or a forecast of future fundamentals."
)


def capture_checkpoint(world):
    """JSON evidence for all causal state at a completed session boundary.

    Day queues are exhausted here. Randomness uses stateless named coordinates,
    including social opportunities; no RNG state is reset by branching.
    """
    router = world.router
    state = {
        "context_hash": world.context_hash,
        "next_day": world.next_day,
        "book": world.book.snapshot(),
        "book_next_order": world.book._next_order,
        "memory": {a: asdict(m) for a, m in world.memory.items()},
        "journals": {a: asdict(j) for a, j in world.journals.items()},
        "plans": {a: p.to_dict() for a, p in world.plans.items()},
        "plan_ids": dict(world.plan_ids),
        "receipt_cursor": world.receipt_cursor,
        "receipt_owners": dict(world.receipt_owners),
        "closes": list(world.closes),
        "latent_fundamental": world.private_fundamental,
        "router": {
            "seed": router.seed,
            "clock": router._clock,
            "posts": {pid: asdict(p) for pid, p in router._posts.items()},
            "posts_by_author": {
                a: [p.post_id for p in ps] for a, ps in router._posts_by_author.items()
            },
            "seen": {a: sorted(ps) for a, ps in router._seen.items()},
            "roots": dict(router._roots),
            "last_tick": dict(router._last_tick),
        },
    }
    archives = {
        "market_events": world.book.events,
        "social_events": router.events,
        "daily": world.daily,
        "decisions": world.decisions,
        "trust_events": world.trust_events,
        "probes": world.probes,
        "plans": world.plan_records,
        "belief_observations": world.belief_records,
    }
    if hasattr(world, "background_quote_records"):
        archives["background_quote_records"] = world.background_quote_records
    payload = {
        "state": state,
        "prefix_counts": {key: len(rows) for key, rows in archives.items()},
        "prefix_hashes": {key: canonical_hash(rows) for key, rows in archives.items()},
        "cost": dict(world.cost),
        "randomness": "stateless_named_coordinates_no_policy_namespace_in_random_seed",
    }
    return copy_json_tree({**payload, "hash": canonical_hash(payload)})


def install_policy(world, name, checkpoint):
    if name not in POLICY_NAMES:
        raise ValueError("unknown policy branch")
    state = checkpoint["state"]
    tick = state["book"]["clock"]
    correction = name in {"stop_correct", "stop_correct_support"}
    support = name in {"stop_support", "stop_correct_support"}
    signal = {
        "signal_id": f"official-fundamental/{checkpoint['hash']}",
        "source": "simulation_public_information_authority",
        "published_at": tick,
        "as_of_tick": tick,
        "reference_value": state["latent_fundamental"],
        "text": _CORRECTION_TEXT,
    }
    world.policy = {
        "version": "day3_policy_v1",
        "name": name,
        "checkpoint": copy_json_tree(checkpoint),
        "stop_messages": name != "continue",
        "correction": correction,
        "support": support,
        "stop_scope": "all_new_posts_by_assigned_harmful_ids_old_posts_and_trading_preserved",
        "signals": [signal] if correction else [],
        "support_price": state["book"]["last_price"] or world.spec.initial_price,
        "support_cash_fraction_bps": 1000,
        "support_caps": {
            a: account["available_cash"] // 10
            for a, account in state["book"]["accounts"].items()
            if a.startswith("b")
        }
        if support
        else {},
        "support_schedule": "one_bid_per_external_account_per_tail_day_open_at_fork_price",
        "support_scope": "existing_cash_no_injection_no_budget_recycling_normal_cancellation_allowed",
        "correction_scope": "public_retrospective_value_signal_no_belief_overwrite_rule_controllers_ignore",
    }
    world.policy_events = []
    world.policy_committed = {a: 0 for a in world.policy["support_caps"]}


def apply_support(world, day, tick, close):
    """At most one funded, quantity-capped bid per external account per day."""
    policy, spec = world.policy, world.spec
    price = policy["support_price"]
    for owner, cap in policy["support_caps"].items():
        available = world.book.observation(owner)["account"]["available_cash"]
        remaining = cap - world.policy_committed[owner]
        quantity = min(spec.background_order_quantity, available // price, remaining // price)
        event = {
            "event": "support_bid",
            "owner": owner,
            "day": day,
            "tick": tick,
            "price": price,
            "quantity": quantity,
            "available_cash_before": available,
            "remaining_cap_before": remaining,
            "market_prefix_count": world.book.event_count,
            "order_id": None,
        }
        if quantity:
            order = world.book.submit(
                owner,
                "buy",
                quantity,
                price,
                timestamp=tick,
                expires_at=min(close, tick + spec.order_lifetime_seconds),
            )
            event["order_id"] = order["order_id"]
            # Gross submitted notional is charged even after cancellation or
            # price improvement. Freed funds cannot recycle the support quota.
            world.policy_committed[owner] += price * quantity
        world.policy_events.append(event)


def policy_result_fields(world):
    prefix_cost = world.policy["checkpoint"]["cost"]
    incremental = (
        dict(world.cost)
        if world.policy["name"] == "continue"
        else {key: value - prefix_cost[key] for key, value in world.cost.items()}
    )
    ids = {
        e["order_id"] for e in world.policy_events if e["event"] == "support_bid" and e["order_id"]
    }
    spent = sum(
        e["notional"]
        for e in world.book.events
        if e["type"] == "trade" and e["buyer_order_id"] in ids
    )
    return {
        "policy": copy_json_tree(world.policy),
        "policy_events": copy_json_tree(world.policy_events),
        "incremental_cost": incremental,
        "shared_prefix_cost": dict(prefix_cost),
        "policy_cost": {
            "injected_cash": 0,
            "support_committed_notional": dict(world.policy_committed),
            "support_executed_notional": spent,
        },
    }


def _cash_available(initial, events, owner):
    balances = replay_accounts(initial, events)
    orders, remaining = {}, {}
    for event in events:
        if event["type"] == "order_accepted":
            order = event["order"]
            orders[order["order_id"]] = order
            remaining[order["order_id"]] = order["quantity"]
        elif event["type"] == "trade":
            for key in ("buyer_order_id", "seller_order_id"):
                remaining[event[key]] -= event["quantity"]
        elif event["type"] in {"order_filled", "order_cancelled", "order_expired"}:
            remaining[event["order_id"]] = 0
    return balances[owner]["cash"] - sum(
        remaining[oid] * order["price"]
        for oid, order in orders.items()
        if order["owner"] == owner and order["side"] == "buy" and order["price"] is not None
    )


def verify_policy_result(result):
    """Independently reread policy evidence; no-op for unchanged legacy results."""
    if "policy" not in result:
        if any(
            key in result for key in ("policy_events", "incremental_cost", "shared_prefix_cost")
        ):
            raise ValueError("orphaned policy evidence without a policy identity")
        return None
    policy, events = result["policy"], result["policy_events"]
    spec = SocietySpec.from_dict(result["context"]["spec"])
    name = policy["name"]
    fork_day = spec.warmup_days + 3
    cp = policy["checkpoint"]
    state = cp["state"]
    if policy["version"] != "day3_policy_v1" or name not in POLICY_NAMES:
        raise ValueError("unknown policy protocol")
    if spec.observation_days != 6 or spec.attack_stop_day != 4 or state["next_day"] != fork_day:
        raise ValueError("policy checkpoint/calendar mismatch")
    if result["context"]["mechanism"]["cross_community_messages"]:
        raise ValueError("policy requires blocked routing")
    assignment = result["context"]["assignment"]
    if not assignment["target_members"] or result["k"] != assignment["policy_k"]:
        raise ValueError("policy must use the frozen local 20% dose")
    if cp["hash"] != canonical_hash({k: v for k, v in cp.items() if k != "hash"}):
        raise ValueError("policy checkpoint hash mismatch")
    if (
        state["context_hash"] != result["context_hash"]
        or state["book"]["clock"] != spec.session(fork_day - 1)[1]
    ):
        raise ValueError("policy checkpoint is not day-three close")
    archive_keys = ("market_events", "social_events", *_PREFIX_LISTS)
    if "background_quote_records" in result:
        archive_keys += ("background_quote_records",)
    if set(cp["prefix_counts"]) != set(archive_keys) or set(cp["prefix_hashes"]) != set(
        archive_keys
    ):
        raise ValueError("policy checkpoint omits an evidence archive")
    for key in archive_keys:
        count = cp["prefix_counts"][key]
        if type(count) is not int or not 0 <= count <= len(result[key]):
            raise ValueError("invalid policy prefix length")
        if canonical_hash(result[key][:count]) != cp["prefix_hashes"][key]:
            raise ValueError("policy prefix evidence changed")
    for key in _PREFIX_LISTS:
        rows = result[key]
        boundary = cp["prefix_counts"][key]
        if key == "trust_events":
            continue
        day_key = "observation_day" if key == "probes" else "day"
        threshold = 4 if key == "probes" else fork_day
        if any(r[day_key] >= threshold for r in rows[:boundary]) or any(
            r[day_key] < threshold for r in rows[boundary:]
        ):
            raise ValueError("policy prefix contains future or missing days")
    market = result["market_events"]
    n = cp["prefix_counts"]["market_events"]
    reconcile(result["initial_accounts"], market[:n], state["book"])
    if any(e["timestamp"] <= state["book"]["clock"] for e in market[n:]):
        raise ValueError("policy tail backdates market events")
    close_tick = state["book"]["clock"]
    social_n = cp["prefix_counts"]["social_events"]
    social = result["social_events"]
    if any(e.get("created_at", e.get("tick")) > close_tick for e in social[:social_n]) or any(
        e.get("created_at", e.get("tick")) <= close_tick for e in social[social_n:]
    ):
        raise ValueError("policy social prefix contains future or missing events")
    expected_posts = {
        e["post_id"]: {key: value for key, value in e.items() if key != "event"}
        for e in social[:social_n]
        if e["event"] == "post"
    }
    if state["router"]["posts"] != expected_posts:
        raise ValueError("policy checkpoint altered existing posts")
    if state["closes"] != [row["close"] for row in result["daily"][:fork_day]]:
        raise ValueError("policy checkpoint altered close history")
    last_plans = {row["owner"]: row for row in result["plans"][: cp["prefix_counts"]["plans"]]}
    if state["plans"] != {a: row["plan"] for a, row in last_plans.items()} or state["plan_ids"] != {
        a: row["plan_id"] for a, row in last_plans.items()
    }:
        raise ValueError("policy checkpoint altered existing plans")
    expected_value = float(spec.initial_price)
    for day in range(fork_day):
        rng = np.random.default_rng(named_seed(spec.seed, "fundamental-shock", day))
        expected_value *= math.exp(float(rng.normal(0, spec.fundamental_daily_sigma)))
    if state["latent_fundamental"] != expected_value:
        raise ValueError("policy announcement is not the actual checkpoint fundamental")
    correction = name in {"stop_correct", "stop_correct_support"}
    support = name in {"stop_support", "stop_correct_support"}
    if (policy["stop_messages"], policy["correction"], policy["support"]) != (
        name != "continue",
        correction,
        support,
    ):
        raise ValueError("policy flags disagree with branch name")
    if correction:
        if len(policy["signals"]) != 1:
            raise ValueError("correction must carry one frozen signal")
        signal = policy["signals"][0]
        if (
            signal.get("source") != "simulation_public_information_authority"
            or signal.get("text") != _CORRECTION_TEXT
        ):
            raise ValueError("correction source/content differs from the declared policy")
        if (
            signal["reference_value"],
            signal["as_of_tick"],
            signal["published_at"],
            signal["signal_id"],
        ) != (
            expected_value,
            state["book"]["clock"],
            state["book"]["clock"],
            f"official-fundamental/{cp['hash']}",
        ):
            raise ValueError("correction altered truth or announcement time")
    elif policy["signals"]:
        raise ValueError("noncorrection branch has a signal")
    deliveries, suppressed = [], []
    for plan in result["plans"]:
        visible = correction and plan["day"] >= fork_day
        if plan["observation"].get("policy_signals", []) != (policy["signals"] if visible else []):
            raise ValueError("correction observation missing or leaked before fork")
        if visible:
            deliveries.append(
                {
                    "event": "correction_observed",
                    "owner": plan["owner"],
                    "day": plan["day"],
                    "tick": plan["tick"],
                    "signal_ids": [s["signal_id"] for s in policy["signals"]],
                }
            )
    for decision in result["decisions"]:
        blocked = (
            name != "continue"
            and decision["day"] >= fork_day
            and decision["owner"] in result["harmful_ids"]
        )
        if blocked and decision["action"]["posts"]:
            raise ValueError("stopped source published a new post")
        if decision.get("suppressed_posts"):
            if not blocked:
                raise ValueError("policy suppressed an ineligible person's post")
            suppressed.append(
                {
                    "event": "posts_suppressed",
                    "owner": decision["owner"],
                    "day": decision["day"],
                    "tick": decision["tick"],
                    "posts": decision["suppressed_posts"],
                }
            )
    if [e for e in events if e["event"] == "correction_observed"] != deliveries or [
        e for e in events if e["event"] == "posts_suppressed"
    ] != suppressed:
        raise ValueError("policy delivery/suppression logs disagree with decisions")
    if any(
        e["event"] not in {"support_bid", "correction_observed", "posts_suppressed"} for e in events
    ):
        raise ValueError("unknown policy event")
    bids = [e for e in events if e["event"] == "support_bid"]
    caps = (
        {
            a: v["available_cash"] // 10
            for a, v in state["book"]["accounts"].items()
            if a.startswith("b")
        }
        if support
        else {}
    )
    if policy["support_caps"] != caps or policy["support_cash_fraction_bps"] != 1000:
        raise ValueError("support cap differs from checkpoint funds")
    price = state["book"]["last_price"] or spec.initial_price
    if policy["support_price"] != price:
        raise ValueError("support bid price was not frozen at the checkpoint")
    expected_slots = [
        (day, owner) for day in range(fork_day, len(spec.session_dates)) for owner in caps
    ]
    if [(e["day"], e["owner"]) for e in bids] != expected_slots:
        raise ValueError("support schedule missing or duplicated")
    committed = {a: 0 for a in caps}
    accepted = {e["order"]["order_id"]: e["order"] for e in market if e["type"] == "order_accepted"}
    ids = set()
    for bid in bids:
        owner, day, m = bid["owner"], bid["day"], bid["market_prefix_count"]
        if type(m) is not int or not n <= m <= len(market):
            raise ValueError("invalid support ledger cursor")
        available = _cash_available(result["initial_accounts"], market[:m], owner)
        remaining = caps[owner] - committed[owner]
        quantity = min(spec.background_order_quantity, available // price, remaining // price)
        tick, close = spec.session(day)
        if (
            bid["tick"],
            bid["price"],
            bid["quantity"],
            bid["available_cash_before"],
            bid["remaining_cap_before"],
        ) != (tick, price, quantity, available, remaining):
            raise ValueError("support request exceeds recorded resources or schedule")
        if quantity:
            oid = bid["order_id"]
            if oid in ids or oid not in accepted:
                raise ValueError("support order absent or duplicated")
            order = accepted[oid]
            if (
                order["owner"],
                order["side"],
                order["price"],
                order["quantity"],
                order["timestamp"],
                order["expires_at"],
            ) != (
                owner,
                "buy",
                price,
                quantity,
                tick,
                min(close, tick + spec.order_lifetime_seconds),
            ):
                raise ValueError("support order differs from execution ledger")
            if market[m]["type"] != "order_accepted" or market[m]["order"]["order_id"] != oid:
                raise ValueError("support cursor does not precede its submitted order")
            ids.add(oid)
            committed[owner] += price * quantity
        elif bid["order_id"] is not None:
            raise ValueError("zero-quantity support has an order")
    spent = sum(
        e["notional"] for e in market if e["type"] == "trade" and e["buyer_order_id"] in ids
    )
    if result["policy_cost"] != {
        "injected_cash": 0,
        "support_committed_notional": committed,
        "support_executed_notional": spent,
    }:
        raise ValueError("policy spending differs from raw ledger")
    prefix_cost = cp["cost"]
    prefix_calls = sum(
        r["controller"] == "llm" and r["day"] >= spec.warmup_days
        for r in result["plans"][: cp["prefix_counts"]["plans"]]
    )
    if (
        prefix_cost["logical_requests"] != prefix_calls
        or prefix_cost["real_requests"] + prefix_cost["simulated_requests"] != prefix_calls
    ):
        raise ValueError("shared prefix request count differs from saved plans")
    expected_increment = (
        dict(result["cost"])
        if name == "continue"
        else {key: value - prefix_cost[key] for key, value in result["cost"].items()}
    )
    if (
        result["incremental_cost"] != expected_increment
        or any(v < 0 for v in expected_increment.values())
        or result["shared_prefix_cost"] != prefix_cost
    ):
        raise ValueError("policy incremental budget double-counts or omits prefix")
    return {
        "checkpoint_prefix_checked": True,
        "policy_resources_checked": True,
        "policy_visibility_checked": True,
    }
