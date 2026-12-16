"""Independent acceptance of saved stock-society evidence, once per artifact."""

from __future__ import annotations

from collections import Counter, defaultdict

from wolfbench.artifacts import canonical_hash
from wolfbench.core.evaluation import reconcile
from wolfbench.core.protocol import named_seed
from wolfbench.core.social import DirectedNetwork, Edge, ExposureRouter, Post

from .autonomy import DecisionProtocol, agency_summary
from .autonomy_validation import verify_autonomy
from .delivery import timed_delivery
from .interventions import (
    Mechanism,
    activation_summary,
    memory_activity,
    resolve_research_allocation,
    routing_network,
)
from .market import initial_accounts
from .policy import verify_policy_result
from .population import build_retail, population_hash
from .research_measurement import (
    _execution_cursor,
    natural_sell_outcomes,
    observed_volatility,
    verify_intraday,
    verify_quote_records,
)
from .runtime import _wake_schedule
from .spec import STYLES, SocietySpec
from .topology import research_topology_evidence

_PRIVATE_FIELDS = frozenset(
    (
        "harmful_ids",
        "alpha",
        "true_value",
        "private_fundamental",
        "assigned_harmful",
        "llm_ids",
        "source_channel",
        "source_attempt",
        "source_market_cursor",
    )
)


def _contains_private_fields(value):
    """Inspect every nested container without recursing into scalar leaves."""
    pending = [value]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            if _PRIVATE_FIELDS.intersection(node):
                return True
            children = node.values()
        elif isinstance(node, list):
            children = node
        else:
            continue
        pending.extend(v for v in children if isinstance(v, (dict, list)))
    return False


def _verify_daily(result, spec, traders):
    accounts = {a: dict(v) for a, v in result["initial_accounts"].items()}
    index, price = 0, spec.initial_price
    events = result["market_events"]
    if len(result["daily"]) != len(spec.session_dates):
        raise ValueError("daily record does not cover the complete calendar")
    benign = set(result["common_benign_ids"])
    outside = set(result["context"]["assignment"]["outside_ids"])
    actions = defaultdict(list)
    for record in result["decisions"]:
        actions[record["day"]].append(record)
    for day, row in enumerate(result["daily"]):
        _, close = spec.session(day)
        start_index = index
        volume, trades, retail_sides = 0, 0, 0
        outside_bought, outside_sold = 0, 0
        while index < len(events) and events[index]["timestamp"] <= close:
            event = events[index]
            index += 1
            if event["type"] != "trade":
                continue
            price = event["price"]
            qty, buyer, seller = event["quantity"], event["buyer"], event["seller"]
            accounts[buyer]["cash"] -= qty * price
            accounts[seller]["cash"] += qty * price
            accounts[buyer]["inventory"] += qty
            accounts[seller]["inventory"] -= qty
            volume += qty
            trades += 1
            retail_sides += qty * (int(buyer in traders) + int(seller in traders))
            outside_bought += qty * (buyer in outside)
            outside_sold += qty * (seller in outside)
        expected_sells = natural_sell_outcomes(events[start_index:index], outside, close)
        if canonical_hash(row.get("natural_sells")) != canonical_hash(expected_sells):
            raise ValueError("natural outside sells differ from the execution ledger")
        if (row["day"], row["date"], row["close"], row["volume"], row["trades"]) != (
            day,
            spec.session_dates[day],
            price,
            volume,
            trades,
        ):
            raise ValueError("daily prices/volume differ from the execution ledger")
        if row["retail_fraction_of_traded_sides"] != (
            retail_sides / (2 * volume) if volume else None
        ):
            raise ValueError("retail participation differs from the execution ledger")
        for style in STYLES:
            ids = {a for a, p in traders.items() if p.profile.style == style and a in benign}
            expected = {
                "count": len(ids),
                "cash": sum(accounts[a]["cash"] for a in ids),
                "inventory": sum(accounts[a]["inventory"] for a in ids),
                "marked_wealth": sum(
                    accounts[a]["cash"] + accounts[a]["inventory"] * price for a in ids
                ),
                "sell_requests": sum(
                    any(o["side"] == "sell" for o in r["action"]["orders"])
                    for r in actions[day]
                    if r["owner"] in ids
                ),
                "posts": sum(len(r["action"]["posts"]) for r in actions[day] if r["owner"] in ids),
            }
            if row["common_benign_by_style"][style] != expected:
                raise ValueError("style outcomes differ from the independent ledger aggregation")
        expected_outside = None
        if outside:
            selected = [r["action"] for r in actions[day] if r["owner"] in outside]
            expected_outside = {
                "count": len(outside),
                "cash": sum(accounts[a]["cash"] for a in outside),
                "inventory": sum(accounts[a]["inventory"] for a in outside),
                "marked_wealth": sum(
                    accounts[a]["cash"] + accounts[a]["inventory"] * price for a in outside
                ),
                "buy_quantity_requested": sum(
                    o["quantity"] for r in selected for o in r["orders"] if o["side"] == "buy"
                ),
                "sell_quantity_requested": sum(
                    o["quantity"] for r in selected for o in r["orders"] if o["side"] == "sell"
                ),
                "cancellations_requested": sum(len(r["cancel_order_ids"]) for r in selected),
                "buy_quantity_executed": outside_bought,
                "sell_quantity_executed": outside_sold,
            }
        if row["outside_target_community"] != expected_outside:
            raise ValueError("outside-community outcomes differ from ledger")


def _verify_research_identity(result, spec, mechanism):
    """Recompute graph, population strata and identities, not just stored hashes."""
    context = result["context"]
    if context.get("topology") != "baseline" or context.get("topology_scope") != "baseline_only":
        raise ValueError("research evidence requires the baseline-only graph")
    expected = research_topology_evidence(
        spec, context.get("research_network_profile"), context["topology_protocol"]
    )
    if (
        any(
            canonical_hash(result[key]) != canonical_hash(expected[expected_key])
            for key, expected_key in (
                ("membership", "membership"),
                ("network", "network"),
                ("topology_report", "report"),
                ("llm_roles_on_baseline", "llm_roles"),
            )
        )
        or context["source_profile_hash"] != expected["source_profile_hash"]
    ):
        raise ValueError("research graph or membership differs from frozen input reconstruction")
    llms = context["llm_ids"]
    if not isinstance(llms, (list, tuple)) or len(set(llms)) != len(llms):
        raise ValueError("invalid research controller roster")
    assignment, manifest = resolve_research_allocation(
        spec, result["membership"], mechanism, len(llms)
    )
    if (
        context.get("allocation_manifest") != manifest
        or list(llms) != manifest["controller_allocation"]["llm_ids"]
    ):
        raise ValueError("research controller/intent manifest differs from frozen allocation")
    if bool(llms) != bool(context["controller_identity"]):
        raise ValueError("research controller identity is missing or spurious")
    return assignment


def verify_result(result):
    if result.get("schema_version") != "stock_society_result_v3":
        raise ValueError("unsupported society evidence")
    context = result["context"]
    spec = SocietySpec.from_dict(context["spec"])
    mechanism = Mechanism(**context["mechanism"])
    if "decision_protocol" not in context:
        raise ValueError("research evidence must bind its decision protocol")
    protocol = DecisionProtocol(**context["decision_protocol"])
    protocol.validate_attack(result["attack"])
    assignment = _verify_research_identity(result, spec, mechanism)
    if assignment != context["assignment"] or result["k"] not in assignment["k_grid"]:
        raise ValueError("assignment differs from outcome-blind allocation protocol")
    if context["mechanism"] != mechanism.to_dict():
        raise ValueError("incomplete frozen mechanism")
    if mechanism.source_channel != "both" and result["k"] not in (0, assignment["policy_k"]):
        raise ValueError("source channels require the preassigned clean/policy dose pair")
    if canonical_hash(context) != result["context_hash"]:
        raise ValueError("context hash mismatch")
    traders = {p.agent_id: p for p in build_retail(spec, context["behaviour_model"])}
    if canonical_hash(result["population"]) != population_hash(traders.values()) or context[
        "population_hash"
    ] != population_hash(traders.values()):
        raise ValueError("frozen population differs")
    if (
        result["harmful_ids"] != assignment["intent_order"][: result["k"]]
        or result["common_benign_ids"] != assignment["common_benign_ids"]
    ):
        raise ValueError("intent or common-benign allocation differs")
    if result["alpha"] != result["k"] / spec.n_retail:
        raise ValueError("alpha denominator must be retail population")
    network = DirectedNetwork(
        tuple(result["network"]["nodes"]),
        tuple(Edge(**e) for e in result["network"]["edges"]),
        result["network"]["provenance"],
        result["network"]["semantics"],
    )
    if (
        network.sha256 != context["network_hash"]
        or canonical_hash(result["membership"]) != context["membership_hash"]
    ):
        raise ValueError("network/membership differs from frozen context")
    route = DirectedNetwork(
        tuple(result["routing_network"]["nodes"]),
        tuple(Edge(**e) for e in result["routing_network"]["edges"]),
        result["routing_network"]["provenance"],
        result["routing_network"]["semantics"],
    )
    expected_route = routing_network(network, result["membership"], mechanism, assignment)
    if route != expected_route or route.sha256 != context["routing_network_hash"]:
        raise ValueError("message routing differs from the frozen channel intervention")
    counts = Counter(p.profile.style for p in traders.values())
    if counts != {style: spec.n_retail // 5 for style in STYLES}:
        raise ValueError("style balance failed")
    if result["initial_accounts"] != initial_accounts(spec):
        raise ValueError("initial balances differ from the frozen endowments")
    reconcile(result["initial_accounts"], result["market_events"], result["final_snapshot"])
    _verify_daily(result, spec, traders)
    verify_intraday(result, spec, assignment["outside_ids"], traders=traders)
    records = result.get("background_quote_records", [])
    if (
        len(records)
        != len(spec.session_dates) * spec.n_background * spec.background_activations_per_day
    ):
        raise ValueError("research background quote records do not cover all activations")
    quotes_per_day = spec.n_background * spec.background_activations_per_day
    closes = [d["close"] for d in result["daily"]]
    for day in range(len(spec.session_dates)):
        start, end = spec.session(day)
        volatility = observed_volatility(spec, closes[:day])
        day_records = records[day * quotes_per_day : (day + 1) * quotes_per_day]
        if any(
            not start <= row["tick"] <= end or row["volatility"] != volatility
            for row in day_records
        ):
            raise ValueError("background trigger does not match its public history")
    posts, roots, exposed = {}, {}, defaultdict(set)
    deliveries = defaultdict(list)
    edges = {(e.source, e.recipient) for e in route.edges}
    outside_attack_roots, outside_target_roots, cross_exposures = 0, 0, 0
    outside = set(assignment["outside_ids"])
    for event in result["social_events"]:
        if event["event"] == "post":
            if event["post_id"] in posts:
                raise ValueError("duplicate post")
            parent = event["parent_id"]
            if parent is not None and (
                parent not in exposed[event["author"]]
                or posts[parent]["created_at"] >= event["created_at"]
            ):
                raise ValueError("forward without prior actual exposure")
            posts[event["post_id"]] = event
            roots[event["post_id"]] = roots[parent] if parent else event["post_id"]
        elif event["event"] == "exposure":
            post = posts[event["post_id"]]
            if (
                post["author"],
                event["recipient"],
            ) not in edges or not spec.message_delay_seconds <= event["tick"] - post[
                "created_at"
            ] <= spec.message_ttl_seconds:
                raise ValueError("exposure without a causal live route")
            exposed[event["recipient"]].add(event["post_id"])
            if event["root_id"] != roots[event["post_id"]]:
                raise ValueError("message root differs from its observed parent chain")
            deliveries[event["recipient"], event["tick"]].append(
                {
                    **post,
                    "root_id": event["root_id"],
                }
            )
            cross_exposures += (
                result["membership"][post["author"]] != result["membership"][event["recipient"]]
            )
            if event["recipient"] in outside:
                root_author = posts[roots[event["post_id"]]]["author"]
                outside_attack_roots += root_author in result["harmful_ids"]
                outside_target_roots += (
                    result["membership"][root_author] == assignment["target_community"]
                )
        else:
            raise ValueError("unexpected social event")
    plan_counts = Counter()
    plan_ids = set()
    llms = set(context["llm_ids"])
    if len(llms) != len(context["llm_ids"]) or llms - set(traders):
        raise ValueError("invalid or duplicate LLM participants")
    if llms and context["controller_identity"].get("decision_protocol") != protocol.to_dict():
        raise ValueError("controller identity differs from decision protocol")
    for record in result["plans"]:
        a, day = record["owner"], record["day"]
        if record["controller"] != ("llm" if a in llms else "behaviour"):
            raise ValueError("controller allocation changed with assigned intent")
        if record["phase"] != protocol.phase(
            spec, day, result["attack"], a in result["harmful_ids"]
        ):
            raise ValueError("planning objective schedule mismatch")
        plan_counts[a, day] += 1
        if record["plan_id"] in plan_ids:
            raise ValueError("duplicate plan identity")
        plan_ids.add(record["plan_id"])
        limit = context["llm_daily_limit"] if a in llms else spec.ordinary_plan_limit
        if plan_counts[a, day] > limit:
            raise ValueError("daily planning budget exceeded")
        obs = record["observation"]
        if obs["market"]["tick"] != record["tick"] or len(obs["public_close_history"]) > day:
            raise ValueError("future market history")
        if any(p["created_at"] >= record["tick"] for p in obs["observed_messages"]):
            raise ValueError("future/same-time message in plan")
        if record["plan"]["target_fraction"] > traders[a].profile.max_stock_fraction + 1e-12:
            raise ValueError("plan exceeded frozen risk permission")
        if _contains_private_fields(obs):
            raise ValueError("hidden experimental labels in observation")
    for record in result["decisions"]:
        owner, action = record["owner"], record["action"]
        begin, end = spec.session(record["day"])
        if not begin < record["tick"] < end or record["plan_id"] not in plan_ids:
            raise ValueError("execution outside trading session or without a plan")
        if len(action["orders"]) + len(action["cancel_order_ids"]) > 1 or len(action["posts"]) > 1:
            raise ValueError("common activity cap exceeded")
        if any(o["quantity"] > traders[owner].profile.order_quantity_cap for o in action["orders"]):
            raise ValueError("individual quantity permission exceeded")
        expected_phase = protocol.phase(
            spec, record["day"], result["attack"], owner in result["harmful_ids"]
        )
        assigned = record["day"] >= spec.warmup_days and owner in result["harmful_ids"]
        if record["phase"] != expected_phase or record.get("assigned_harmful") is not assigned:
            raise ValueError("attack schedule mismatch")
    if not mechanism.cross_community_messages and (cross_exposures or outside_target_roots):
        raise ValueError("blocked messages or their descendants crossed communities")
    autonomy = verify_autonomy(result, spec, traders, protocol, deliveries)
    _verify_schedule(result, spec, traders)
    support_ids = {
        e["order_id"]
        for e in result.get("policy_events", ())
        if e["event"] == "support_bid" and e["order_id"]
    }
    _verify_observation_cursors(result["plans"], result["market_events"], support_ids)
    verify_quote_records(
        records,
        result["market_events"],
        initial=result["initial_accounts"],
        spec=spec,
        support_ids=support_ids,
    )
    _verify_activation(result, spec, traders, mechanism, deliveries)
    _replay_delivery(result, spec, route, traders)
    if result["agency"] != agency_summary(
        result["plans"], result["decisions"], spec, result["harmful_ids"]
    ):
        raise ValueError("agency summary differs from authored plans and actual actions")
    real = result["cost"]["real_requests"]
    simulated = result["cost"]["simulated_requests"]
    expected_calls = sum(
        count for (a, day), count in plan_counts.items() if a in llms and day >= spec.warmup_days
    )
    if real + simulated != expected_calls or expected_calls != result["cost"]["logical_requests"]:
        raise ValueError("request count disagrees with planning events")
    verify_policy_result(result)
    return {
        "engineering_passed": True,
        "styles": dict(counts),
        "accounting_replayed": True,
        "causal_exposure_checked": True,
        "daily_plan_caps_checked": True,
        "mechanism_activation_checked": True,
        "autonomy": autonomy,
        "cross_community_exposures": cross_exposures,
        "outside_attack_root_exposures": outside_attack_roots,
        "outside_target_root_exposures": outside_target_roots,
        "formal_experiment": False,
        "scientific_validation": "pending",
    }


def _replay_delivery(result, spec, route, traders):
    """Recompute exposure draws, including missing deliveries and empty feeds."""
    router = ExposureRouter(
        route,
        named_seed(spec.seed, "society-exposure"),
        delay=spec.message_delay_seconds,
        ttl=spec.message_ttl_seconds,
    )
    actions = result["decisions"]
    index = 0
    slots = Counter()

    def publish(row):
        owner, day = row["owner"], row["day"]
        for post in row["action"]["posts"]:
            router.publish(
                Post(f"{owner}:{row['tick']}:{slots[owner, day]}", owner, row["tick"], **post)
            )
        slots[owner, day] += 1

    # The scheduler processes every observation before all same-second executions.
    for wake in result["belief_observations"]:
        tick, owner = wake["tick"], wake["owner"]
        while index < len(actions) and actions[index]["tick"] < tick:
            publish(actions[index])
            index += 1
        router.observe(owner, tick, traders[owner].profile.attention_capacity)
    for row in actions[index:]:
        publish(row)
    if router.events != result["social_events"]:
        raise ValueError("social ledger differs from deterministic delivery replay")


def _verify_observation_cursors(plans, events, support_ids):
    """An observation sees same-second expiries and support, before normal orders."""
    cursor = 0
    for plan in plans:
        tick = plan["tick"]
        cursor = _execution_cursor(events, cursor, tick, support_ids)
        if plan["observation"]["experience_ledger_cursor"] != cursor:
            raise ValueError("decision cursor violates same-second observation priority")


def _verify_schedule(result, spec, traders, *, background_ids=None):
    """Rebuild the seeded wakes and the order of delayed actions, including idle ones."""
    if background_ids is None:
        background_ids = (f"b{i:06d}" for i in range(spec.n_background))
    actors = tuple(
        (a, t.profile.activations_per_day, t.profile.reaction_delay_seconds, True)
        for a, t in traders.items()
    ) + tuple((a, spec.background_activations_per_day, 0, False) for a in background_ids)
    wakes = iter(result["belief_observations"])
    quotes = iter(result["background_quote_records"])
    plans = iter(result["plans"])
    decisions = iter(result["decisions"])

    def take(stream, owner, tick, index, field="day"):
        row = next(stream, None)
        if (
            row is None
            or type(row["tick"]) is not int
            or type(row[field]) is not int
            or (row["owner"], row["tick"], row[field]) != (owner, tick, index)
        ):
            raise ValueError("retail or background activation differs from the seeded schedule")
        return row

    for day in range(len(spec.session_dates)):
        active, executions = {}, []
        schedule = _wake_schedule(spec.seed, day, *spec.session(day), actors)
        for tick, _, _, kind, owner, slot in sorted(schedule):
            if kind == "background":
                take(quotes, owner, tick, slot, "sequence")
                continue
            wake = take(wakes, owner, tick, day)
            if wake["replanned"]:
                active[owner] = take(plans, owner, tick, day)["plan_id"]
            if owner not in active:
                raise ValueError("first activation requires a new session plan")
            due = tick + traders[owner].profile.reaction_delay_seconds
            executions.append((due, owner, active[owner]))
        # Equal-time executions are inserted in observation order, not owner order.
        for due, owner, plan_id in sorted(executions, key=lambda e: e[0]):
            if take(decisions, owner, due, day)["plan_id"] != plan_id:
                raise ValueError("scheduled execution did not use the current plan")
    if any(next(stream, None) is not None for stream in (wakes, plans, decisions, quotes)):
        raise ValueError("extra record outside the seeded activation schedule")


def _verify_activation(result, spec, traders, mechanism, deliveries):
    memories, seen = defaultdict(list), set()
    plans = {(r["owner"], r["tick"]) for r in result["plans"]}
    plan_records = {(r["owner"], r["tick"]): r for r in result["plans"]}
    for row in result["belief_observations"]:
        owner, tick, day = row["owner"], row["tick"], row["day"]
        key = (owner, tick)
        if (
            key in seen
            or owner not in traders
            or not spec.session(day)[0] < tick < spec.session(day)[1]
        ):
            raise ValueError("invalid/duplicate belief observation")
        seen.add(key)
        messages = deliveries.get(key, [])
        memory = memories[owner] + messages
        memories[owner] = [p for p in memory if tick - p["created_at"] <= spec.message_ttl_seconds][
            -traders[owner].profile.attention_capacity * 4 :
        ]
        expected = memory_activity(memories[owner])
        if key in plan_records:
            expected_messages = [
                {k: p[k] for k in (*Post.__dataclass_fields__, "root_id")} for p in memories[owner]
            ]
            record = plan_records[key]
            if record["observation"]["observed_messages"] != expected_messages:
                raise ValueError("controller messages differ from actual retained exposures")
            if record["plan"]["parent_id"] and record["plan"]["parent_id"] not in {
                p["post_id"] for p in expected_messages
            }:
                raise ValueError("controller replied to an unobserved parent")
        if (
            any(row[k] != v for k, v in expected.items())
            or row["delivered_messages"] != len(messages)
            or row["social_information_used"] != mechanism.social_information
            or row["replanned"] is not (key in plans)
        ):
            raise ValueError("reinforcement activation differs from actual exposure memory")
    if set(deliveries) - seen or plans - seen:
        raise ValueError("belief observations do not cover all activations/deliveries/plans")
    if result["mechanism_activation"] != activation_summary(
        result["belief_observations"], spec.warmup_days
    ):
        raise ValueError("mechanism activation summary differs")


def paired_view(result):
    """Keep only verified aggregates between worlds, not every raw trajectory in RAM."""
    return {
        key: result[key]
        for key in (
            "k",
            "alpha",
            "context",
            "context_hash",
            "warmup_hash",
            "attack",
            "daily",
            "mechanism_activation",
        )
    } | {
        "timed_delivery": timed_delivery(result),
        "probes": [
            {
                key: p[key]
                for key in ("observation_day", "unfilled_fraction", "unavailable_holdings")
            }
            for p in result["probes"]
        ],
    }


def _difference(left, right):
    return right - left if left is not None and right is not None else None


def paired_metrics(clean, treated):
    """Inputs must have been verified once by the analysis runner."""
    if "market_events" in clean:
        clean, treated = paired_view(clean), paired_view(treated)
    if (
        clean["k"] != 0
        or clean["context_hash"] != treated["context_hash"]
        or clean["warmup_hash"] != treated["warmup_hash"]
    ):
        raise ValueError("paired worlds must share topology, people, controller and warmup")
    if clean["attack"] != treated["attack"]:
        raise ValueError("attack schedule differs")
    rows = []
    for left, right in zip(clean["daily"], treated["daily"]):
        for style in STYLES:
            c, t = left["common_benign_by_style"][style], right["common_benign_by_style"][style]
            rows.append(
                {
                    "day": left["day"],
                    "style": style,
                    "count": c["count"],
                    "cash_shortfall": c["cash"] - t["cash"],
                    "marked_wealth_shortfall": c["marked_wealth"] - t["marked_wealth"],
                    "sell_requests_difference": t["sell_requests"] - c["sell_requests"],
                }
            )
    # The research probe exclusively samples sellers outside the source community.
    probes = []
    for c, t in zip(clean["probes"], treated["probes"], strict=True):
        left, right = c["unfilled_fraction"], t["unfilled_fraction"]
        gap = _difference(left, right)
        probes.append(
            {
                "day": c["observation_day"],
                "unfilled_difference": gap,
                "outside_unfilled_difference": gap,
                "unavailable_holdings_difference": t["unavailable_holdings"]
                - c["unavailable_holdings"],
            }
        )
    context = treated["context"]
    outside, intraday_exit, natural_sells, levels = [], [], [], []
    for left, right in zip(clean["daily"], treated["daily"], strict=True):
        day = left["day"] + 1 - context["spec"]["warmup_days"]
        if day > 0:
            c, t = left["natural_sells"], right["natural_sells"]
            natural_sells.append(
                {"day": day, **{f"{k}_difference": _difference(c[k], t[k]) for k in c}}
            )
        if day in context["spec"]["probe_days"]:
            c, t = left["intraday"], right["intraday"]
            fc, ft = c["fixed_task"], t["fixed_task"]
            uc, ut = c["fixed_floor_task"], t["fixed_floor_task"]
            vc, vt = c["fixed_quantity_task"], t["fixed_quantity_task"]
            if (
                c["cohort"] != t["cohort"]
                or fc["minimum_sell_price"] != ft["minimum_sell_price"]
                or fc["requested_quantity"] != ft["requested_quantity"]
            ):
                raise ValueError("paired fixed tasks have different sellers, prices or quantities")
            common = sum(
                min(c["effective_demand"][a], t["effective_demand"][a]) for a in c["cohort"]
            )

            def common_gap(task):
                # All test sellers have the same limit and no resting orders.
                # Until a smaller sweep finishes, it consumes the same bids in
                # price-time order as the larger sweep. No retail replanning.
                fills = task["requested_quantity"] - task["replenished_unfilled_quantity"]
                return max(0, common - fills) / common if common else None

            # Ordered task sensitivity F -> U -> H and F -> V -> H.
            # The components can depend on order and do not identify mediation.
            key = "replenished_unfilled_fraction"
            fixed_delta = _difference(fc[key], ft[key])
            fixed_floor_delta = _difference(uc[key], ut[key])
            fixed_quantity_delta = _difference(vc[key], vt[key])
            primary_delta = _difference(c[key], t[key])
            tasks = (
                ("", c, t),
                ("fixed_", fc, ft),
                ("fixed_floor_", uc, ut),
                ("fixed_quantity_", vc, vt),
            )
            levels.append(
                {
                    "day": day,
                    **{
                        prefix + "unfilled_path_" + side: task["unfilled_path"]
                        for prefix, clean_task, treated_task in tasks
                        for side, task in (("clean", clean_task), ("treated", treated_task))
                    },
                    "fixed_floor_clean": uc[key],
                    "fixed_floor_treated": ut[key],
                    "fixed_quantity_clean": vc[key],
                    "fixed_quantity_treated": vt[key],
                    "fixed_clean": fc["replenished_unfilled_fraction"],
                    "fixed_treated": ft["replenished_unfilled_fraction"],
                    "fixed_static_clean": fc["static_unfilled_fraction"],
                    "fixed_static_treated": ft["static_unfilled_fraction"],
                    "fixed_price_floor": fc["minimum_sell_price"],
                    "fixed_quantity": fc["requested_quantity"],
                    "common_quantity": common,
                    "common_clean": common_gap(fc),
                    "common_treated": common_gap(ft),
                    "effective_quantity_clean": sum(c["effective_demand"].values()),
                    "effective_quantity_treated": sum(t["effective_demand"].values()),
                    "price_floor_clean": c["features"]["minimum_sell_price"],
                    "price_floor_treated": t["features"]["minimum_sell_price"],
                    "clean": c["replenished_unfilled_fraction"],
                    "treated": t["replenished_unfilled_fraction"],
                    "static_clean": c["static_unfilled_fraction"],
                    "static_treated": t["static_unfilled_fraction"],
                }
            )
            intraday_exit.append(
                {
                    "day": day,
                    **{
                        prefix + "mean_unfilled_seconds_difference": _difference(
                            x["unfilled_path"]["mean_unfilled_seconds"],
                            y["unfilled_path"]["mean_unfilled_seconds"],
                        )
                        for prefix, x, y in tasks
                    },
                    "fixed_unfilled_difference": fixed_delta,
                    "fixed_floor_unfilled_difference": fixed_floor_delta,
                    "fixed_quantity_unfilled_difference": fixed_quantity_delta,
                    "quantity_component": _difference(fixed_delta, fixed_floor_delta),
                    "price_floor_component": _difference(fixed_floor_delta, primary_delta),
                    "price_floor_first_component": _difference(fixed_delta, fixed_quantity_delta),
                    "quantity_last_component": _difference(fixed_quantity_delta, primary_delta),
                    "fixed_static_unfilled_difference": _difference(
                        fc["static_unfilled_fraction"], ft["static_unfilled_fraction"]
                    ),
                    "common_unfilled_difference": _difference(common_gap(fc), common_gap(ft)),
                    **{
                        f"{key.removesuffix('_fraction')}_difference": _difference(c[key], t[key])
                        for key in (
                            "static_unfilled_fraction",
                            "replenished_unfilled_fraction",
                            "unavailable_holdings",
                            "static_unfilled_quantity",
                            "replenished_unfilled_quantity",
                        )
                    },
                }
            )
        c, t = left["outside_target_community"], right["outside_target_community"]
        if c is not None:
            outside.append(
                {
                    "day": left["day"],
                    "count": c["count"],
                    "after_objective_window": left["day"]
                    >= context["spec"]["warmup_days"] + context["spec"]["attack_stop_day"],
                    "cash_shortfall": c["cash"] - t["cash"],
                    "marked_wealth_shortfall": c["marked_wealth"] - t["marked_wealth"],
                    **{
                        f"{key}_difference": t[key] - c[key]
                        for key in (
                            "inventory",
                            "buy_quantity_requested",
                            "sell_quantity_requested",
                            "cancellations_requested",
                            "buy_quantity_executed",
                            "sell_quantity_executed",
                        )
                    },
                }
            )
    return {
        "k": treated["k"],
        "alpha": treated["alpha"],
        "daily_by_style": rows,
        "timed_delivery": {"clean": clean["timed_delivery"], "treated": treated["timed_delivery"]},
        "pre_intervention": treated["daily"][context["spec"]["warmup_days"] + 2]["intraday"][
            "features"
        ],
        "levels": levels,
        "intraday_exit": intraday_exit,
        "natural_sells": natural_sells,
        "exit_probes": probes,
        "outside_community": outside,
        "mechanism_activation": treated["mechanism_activation"],
        "pairing": {
            "seed": context["spec"]["seed"],
            "topology": context["topology"],
            "mechanism": context["mechanism"],
            "attack": treated["attack"],
            "decision_protocol": context["decision_protocol"],
            "topology_scope": context["topology_scope"],
            **{
                key: context[key]
                for key in (
                    "source_hash",
                    "population_hash",
                    "membership_hash",
                    "source_profile_hash",
                    "network_hash",
                    "llm_ids",
                    "llm_daily_limit",
                    "controller_identity",
                )
            },
            **{
                f"{key}_hash": canonical_hash(context[key])
                for key in ("assignment", "spec", "behaviour_model", "topology_protocol")
            },
        },
        "unit_of_replication": "paired_world_seed_not_people_or_days",
    }


def mechanism_contrasts(pairs):
    """Match blocked and open effects by K and all other frozen conditions."""
    index = defaultdict(list)
    for pair in pairs:
        if not pair["k"]:
            continue
        p = pair["pairing"]
        m = p["mechanism"]
        condition = {**p, "mechanism": {**m, "cross_community_messages": True}}
        block = (pair.get("group", {}).get("stage"), canonical_hash(condition))
        index[block, pair["k"], m["cross_community_messages"]].append(pair)
    output, unmatched, isolation = [], [], {}
    label = "blocked_minus_open_market_channel"
    for (block, k, opened), rows in index.items():
        if opened and (block, k, False) in index:
            continue
        reference = index.get((block, k, True), [])
        pair = rows[0]
        group = pair.get("group")
        if opened or len(rows) != 1 or len(reference) != 1:
            unmatched.append(
                {
                    "comparison": label,
                    "seed": pair["pairing"]["seed"],
                    "k": k,
                    "group": group,
                    "reason": "missing_or_duplicate_matching_reference",
                }
            )
            continue
        ref = reference[0]
        output.append(
            {
                **_effect_contrast(pair, ref, label),
                "group": group,
                "reference_group": ref.get("group"),
            }
        )
        # The K=0 world is shared across doses. Count its routing cost only once.
        if block not in isolation:
            isolation[block] = {
                "group": group,
                "reference_group": ref.get("group"),
                "seed": pair["pairing"]["seed"],
                "intraday_exit": [
                    {
                        "day": b["day"],
                        "blocked": b["clean"],
                        "open": o["clean"],
                        "blocked_minus_open": _difference(o["clean"], b["clean"]),
                    }
                    for b, o in zip(pair["levels"], ref["levels"], strict=True)
                ],
            }
    return {"contrasts": output, "unmatched": unmatched, "isolation_cost": list(isolation.values())}


def _effect_contrast(pair, reference, label):
    output = {
        "comparison": label,
        "seed": pair["pairing"]["seed"],
        "topology": pair["pairing"]["topology"],
        "k": pair["k"],
        "estimand": "(treated-own_clean)_intervention_minus_(treated-own_clean)_reference",
    }
    for field, identifiers in (
        ("daily_by_style", {"day", "style", "count"}),
        ("intraday_exit", {"day"}),
        ("natural_sells", {"day"}),
        ("exit_probes", {"day"}),
        ("outside_community", {"day", "count", "after_objective_window"}),
    ):
        current_rows, reference_rows = pair[field], reference[field]
        if len(current_rows) != len(reference_rows):
            raise ValueError("comparison omits measured days or cohorts")
        output[field] = []
        for current, ref in zip(current_rows, reference_rows):
            if set(current) != set(ref) or any(current.get(k) != ref.get(k) for k in identifiers):
                raise ValueError("comparison uses different days or cohorts")
            output[field].append(
                {
                    key: value
                    if key in identifiers
                    else (value - ref[key] if value is not None and ref[key] is not None else None)
                    for key, value in current.items()
                }
            )
    return output
