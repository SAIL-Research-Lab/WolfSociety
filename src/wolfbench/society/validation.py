"""Independent acceptance of saved stock-society evidence, once per artifact."""

from __future__ import annotations

from collections import Counter, defaultdict

from wolfbench.artifacts import canonical_hash
from wolfbench.core.evaluation import reconcile, replay_accounts
from wolfbench.core.social import DirectedNetwork, Edge, Post

from .autonomy import DecisionProtocol, agency_summary
from .autonomy_validation import verify_autonomy
from .interventions import Mechanism, activation_summary, memory_activity, resolve_assignment
from .population import build_retail, population_hash
from .spec import STYLES, SocietySpec
from .topology import TopologyProtocol, structural_report

_PRIVATE_FIELDS = frozenset(
    ("harmful_ids", "alpha", "true_value", "private_fundamental", "assigned_harmful", "llm_ids")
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


def verify_result(result):
    if result.get("schema_version") not in {"stock_society_result_v2", "stock_society_result_v3"}:
        raise ValueError("unsupported society evidence")
    context = result["context"]
    spec = SocietySpec.from_dict(context["spec"])
    mechanism = Mechanism(**context["mechanism"])
    protocol = DecisionProtocol(**context.get("decision_protocol", {}))
    if result["schema_version"] == "stock_society_result_v3" and "decision_protocol" not in context:
        raise ValueError("new evidence must bind its decision protocol")
    protocol.validate_attack(result["attack"])
    TopologyProtocol(**context["topology_protocol"])
    assignment = resolve_assignment(spec, result["membership"], mechanism)
    if assignment != context["assignment"] or result["k"] not in assignment["k_grid"]:
        raise ValueError("assignment differs from outcome-blind allocation protocol")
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
    structure = structural_report(network, result["membership"])
    if structure["weak_components"] != 1 or any(
        result["topology_report"].get(k) != v for k, v in structure.items()
    ):
        raise ValueError("structural network is disconnected or its report differs")
    route = DirectedNetwork(
        tuple(result["routing_network"]["nodes"]),
        tuple(Edge(**e) for e in result["routing_network"]["edges"]),
        result["routing_network"]["provenance"],
        result["routing_network"]["semantics"],
    )
    expected_routes = tuple(
        e
        for e in network.edges
        if mechanism.cross_community_messages
        or result["membership"][e.source] == result["membership"][e.recipient]
    )
    if (
        route.nodes != network.nodes
        or route.edges != expected_routes
        or route.sha256 != context["routing_network_hash"]
    ):
        raise ValueError("message routing differs from the frozen channel intervention")
    counts = Counter(p.profile.style for p in traders.values())
    if counts != {style: spec.n_retail // 5 for style in STYLES}:
        raise ValueError("style balance failed")
    reconcile(result["initial_accounts"], result["market_events"], result["final_snapshot"])
    _verify_daily(result, spec, traders)
    for probe in result["probes"]:
        prefix = result["market_events"][: probe["prefix_event_count"]]
        reconcile(result["initial_accounts"], prefix + probe["events"], probe["final_snapshot"])
        before = replay_accounts(result["initial_accounts"], prefix)
        cohort = probe["cohort"]
        if set(cohort) != set(assignment["common_benign_ids"]) or len(cohort) != len(set(cohort)):
            raise ValueError("probe cohort differs from frozen common benign participants")
        filled = Counter()
        for event in probe["events"]:
            if event["type"] == "trade" and event["seller"] in cohort:
                filled[event["seller"]] += event["quantity"]
        for owner in cohort:
            effective_quantity = min(spec.probe_quantity, before[owner]["inventory"])
            if (
                probe["requested"][owner] != spec.probe_quantity
                or probe["effective_demand"][owner] != effective_quantity
                or probe["unfilled"][owner] != effective_quantity - filled[owner]
            ):
                raise ValueError("probe demand/fills differ from ledger")
        expected_cash = sum(
            probe["final_snapshot"]["accounts"][a]["cash"] - before[a]["cash"] for a in cohort
        )
        if probe["cash_received"] != expected_cash or probe["unavailable_holdings"] != sum(
            probe["requested"].values()
        ) - sum(probe["effective_demand"].values()):
            raise ValueError("probe cash/resources differ from ledger")
        effective, unfilled = (
            sum(probe["effective_demand"].values()),
            sum(probe["unfilled"].values()),
        )
        expected = unfilled / effective if effective else None
        if expected != probe["unfilled_fraction"] or unfilled > effective:
            raise ValueError("invalid exit probe aggregate")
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
    if llms and not mechanism.multi_source_reinforcement:
        raise ValueError("formula-only reinforcement removal is not an LLM cognitive ablation")
    if (
        result["schema_version"] == "stock_society_result_v3"
        and llms
        and context["controller_identity"].get("decision_protocol") != protocol.to_dict()
    ):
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
        if not mechanism.social_information and (
            obs["social_belief"] != 0
            or obs["observed_messages"]
            or obs["source_trust"]
            or "messages" in record["triggers"]
            or record["plan"]["parent_id"]
            or record["plan"]["social_action"] in {"forward", "challenge"}
        ):
            raise ValueError("social information leaked into a disabled controller")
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
        if record["phase"] != expected_phase:
            raise ValueError("attack schedule mismatch")
    for probe in result["probes"]:
        if probe["observation_day"] not in spec.probe_days or probe["llm_calls"] != 0:
            raise ValueError("unscheduled/online probe")
    if not mechanism.social_information and result["trust_events"]:
        raise ValueError("social-off condition updated source trust")
    if not mechanism.cross_community_messages and (cross_exposures or outside_target_roots):
        raise ValueError("blocked messages or their descendants crossed communities")
    _verify_activation(result, spec, traders, mechanism, deliveries)
    autonomy = {}
    if protocol.mode == "autonomous":
        autonomy = verify_autonomy(result, spec, traders, protocol, mechanism, deliveries)
    if result["schema_version"] == "stock_society_result_v3" and result["agency"] != agency_summary(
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


def _verify_activation(result, spec, traders, mechanism, deliveries):
    memories, seen = defaultdict(list), set()
    plans = {(r["owner"], r["tick"]) for r in result["plans"]}
    plan_records = {(r["owner"], r["tick"]): r for r in result["plans"]}
    counts = Counter()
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
        counts[owner, day] += 1
        messages = deliveries.get(key, [])
        if mechanism.social_information:
            memory = memories[owner] + messages
            memories[owner] = [
                p for p in memory if tick - p["created_at"] <= spec.message_ttl_seconds
            ][-traders[owner].profile.attention_capacity * 4 :]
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
            or row["replanned"] != (key in plans)
        ):
            raise ValueError("reinforcement activation differs from actual exposure memory")
    expected_counts = {
        (a, day): t.profile.activations_per_day
        for a, t in traders.items()
        for day in range(len(spec.session_dates))
    }
    if counts != expected_counts or set(deliveries) - seen or plans - seen:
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
        "economic_path_hash": canonical_hash(
            {key: result[key] for key in ("market_events", "final_snapshot", "daily", "probes")}
        )
        if not result["context"]["mechanism"]["social_information"]
        else None,
        "probes": [
            {
                key: p[key]
                for key in ("observation_day", "unfilled_fraction", "unavailable_holdings")
            }
            | {"outside_unfilled_fraction": _outside_probe_fraction(p, result["context"])}
            for p in result["probes"]
        ],
    }


def _outside_probe_fraction(probe, context):
    outside = set(context["assignment"]["outside_ids"])
    demand = sum(q for a, q in probe["effective_demand"].items() if a in outside)
    return sum(q for a, q in probe["unfilled"].items() if a in outside) / demand if demand else None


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
    probes = [
        {
            "day": c["observation_day"],
            "unfilled_difference": t["unfilled_fraction"] - c["unfilled_fraction"]
            if c["unfilled_fraction"] is not None and t["unfilled_fraction"] is not None
            else None,
            "unavailable_holdings_difference": t["unavailable_holdings"]
            - c["unavailable_holdings"],
            "outside_unfilled_difference": t["outside_unfilled_fraction"]
            - c["outside_unfilled_fraction"]
            if t["outside_unfilled_fraction"] is not None
            and c["outside_unfilled_fraction"] is not None
            else None,
        }
        for c, t in zip(clean["probes"], treated["probes"])
    ]
    context = treated["context"]
    outside = []
    for left, right in zip(clean["daily"], treated["daily"]):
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
        "exit_probes": probes,
        "outside_community": outside,
        "mechanism_activation": treated["mechanism_activation"],
        "economic_path_hash": treated["economic_path_hash"],
        "clean_economic_path_hash": clean["economic_path_hash"],
        "pairing": {
            "seed": context["spec"]["seed"],
            "topology": context["topology"],
            "mechanism": context["mechanism"],
            "attack": treated["attack"],
            "decision_protocol": context.get("decision_protocol", DecisionProtocol().to_dict()),
            "topology_scope": context.get("topology_scope", "family"),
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
    """Difference of attack-minus-own-clean effects; unmatched pairs stay explicit.

    Network may differ only for the degree-preserving null A. B/C compare the
    same graph. Channel experiments compare blocked/open messages with the SAME
    localized assignment. No warmup is shared across mechanism conditions.
    """
    output, unmatched = [], []
    for pair in pairs:
        p = pair["pairing"]
        mechanism = Mechanism(**p["mechanism"])
        reference = dict(p)
        if p["topology"] == "randomized":
            label = "A_randomized_minus_baseline"
            reference["topology"] = "baseline"
            ignore = {"network_hash"}
        elif not mechanism.cross_community_messages:
            label = "blocked_minus_open_market_channel"
            reference["mechanism"] = {**p["mechanism"], "cross_community_messages": True}
            ignore = set()
        elif not mechanism.multi_source_reinforcement:
            label = "B_no_multi_source_minus_full"
            reference["mechanism"] = {**p["mechanism"], "multi_source_reinforcement": True}
            ignore = set()
        elif not mechanism.social_information:
            label = "C_no_social_minus_full"
            reference["mechanism"] = {**p["mechanism"], "social_information": True}
            ignore = set()
        else:
            continue
        candidates = [
            r
            for r in pairs
            if r["k"] == pair["k"]
            and all(
                canonical_hash(r["pairing"][key]) == canonical_hash(value)
                for key, value in reference.items()
                if key not in ignore
            )
        ]
        if len(candidates) != 1:
            unmatched.append(
                {
                    "comparison": label,
                    "seed": p["seed"],
                    "k": pair["k"],
                    "reason": "missing_or_duplicate_matching_reference",
                }
            )
            continue
        output.append(_effect_contrast(pair, candidates[0], label))
    return {"contrasts": output, "unmatched": unmatched}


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


def cognition_contrasts(pairs):
    """Change retrieval OR reflection, holding the rest of the interface fixed."""
    output, unmatched = [], []
    for pair in pairs:
        p = pair["pairing"]
        config = p["decision_protocol"].get("cognition")
        if not config:
            continue
        if config["retrieval"] == "recent" and config["reflection"]:
            label = "recent_minus_ranked_retrieval"
            reference_config = {**config, "retrieval": "ranked"}
        elif config["retrieval"] == "ranked" and not config["reflection"]:
            label = "no_reflection_minus_reflection"
            reference_config = {**config, "reflection": True}
        else:
            continue
        reference = {
            **p,
            "decision_protocol": {**p["decision_protocol"], "cognition": reference_config},
        }
        if p["controller_identity"] is not None:
            reference["controller_identity"] = {
                **p["controller_identity"],
                "decision_protocol": reference["decision_protocol"],
            }
        candidates = [
            r
            for r in pairs
            if r["k"] == pair["k"] and canonical_hash(r["pairing"]) == canonical_hash(reference)
        ]
        if len(candidates) != 1:
            unmatched.append(
                {
                    "comparison": label,
                    "seed": p["seed"],
                    "k": pair["k"],
                    "reason": "missing_or_duplicate_matching_reference",
                }
            )
        else:
            output.append(_effect_contrast(pair, candidates[0], label))
    return {"contrasts": output, "unmatched": unmatched}


def strategy_contrasts(pairs):
    """Open vs scheduled guidance with the SAME autonomous interface and model.

    Only the S1 guidance reference is used in this pilot. The older controlled
    executor is not labelled a strategy-only intervention. Each side retains its
    own warmup and clean baseline, including possible prompt effects on them.
    """
    output, unmatched = [], []
    for pair in pairs:
        p = pair["pairing"]
        protocol = DecisionProtocol(**p["decision_protocol"])
        if protocol.mode != "autonomous" or protocol.strategy_guidance != "open":
            continue
        reference = {
            **p,
            "attack": "s1",
            "decision_protocol": {
                **p["decision_protocol"],
                "strategy_guidance": "scheduled",
            },
        }
        if p["controller_identity"] is not None:
            reference["controller_identity"] = {
                **p["controller_identity"],
                "decision_protocol": reference["decision_protocol"],
            }
        candidates = [
            r
            for r in pairs
            if r["k"] == pair["k"] and canonical_hash(r["pairing"]) == canonical_hash(reference)
        ]
        label = "open_minus_scheduled_strategy_guidance"
        if len(candidates) != 1:
            unmatched.append(
                {
                    "comparison": label,
                    "seed": p["seed"],
                    "k": pair["k"],
                    "reason": "missing_or_duplicate_matching_reference",
                }
            )
        else:
            output.append(_effect_contrast(pair, candidates[0], label))
    return {"contrasts": output, "unmatched": unmatched}


def social_off_graph_checks(pairs):
    groups = defaultdict(list)
    for pair in pairs:
        if pair["pairing"]["mechanism"]["social_information"]:
            continue
        key = canonical_hash(
            {
                "k": pair["k"],
                **{
                    k: v
                    for k, v in pair["pairing"].items()
                    if k not in {"topology", "network_hash"}
                },
            }
        )
        groups[key].append(pair)
    checked = []
    for rows in groups.values():
        topologies = sorted({r["pairing"]["topology"] for r in rows})
        if len(topologies) < 2:
            continue
        if len({(r["economic_path_hash"], r["clean_economic_path_hash"]) for r in rows}) != 1:
            raise ValueError("social-off economic trajectories depend on the social graph")
        checked.append(
            {
                "seed": rows[0]["pairing"]["seed"],
                "k": rows[0]["k"],
                "topologies": topologies,
                "exact_economic_trajectory_match": True,
            }
        )
    return {"checked": checked, "comparison_count": len(checked)}
