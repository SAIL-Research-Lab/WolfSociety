"""Versioned, frozen-demand counterfactual probes using only existing accounts.

These are engineering measurement policies. Empirical order sizes may inform
their fixed demand, but neither their participation rates nor background-agent
behaviour are thereby scientifically validated.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, fields
from typing import Mapping

from .controllers import MarketPolicy, common_action_budget, rule_action, validate_action_batch
from .market import LimitOrderBook, OrderRejected
from .protocol import PopulationSnapshot, StudySpec, build_population, exogenous_streams, named_seed
from .social import DirectedNetwork, Edge, canonical_hash, keyed_uniform


@dataclass(frozen=True)
class ProbeProtocol:
    quantity_tiers: tuple[int, ...]
    exit_quantity: int
    horizon: int
    participation_fraction: float
    training_source_sha256: str
    cohort_fraction: float = 1.0
    background_policy: str = "same_accounts_rule"
    version: str = "frozen_probe_v1"

    def __post_init__(self):
        if type(self.quantity_tiers) not in (tuple, list):
            raise ValueError("quantity_tiers must be an ordered sequence")
        tiers = tuple(self.quantity_tiers)
        if (
            not tiers
            or any(type(q) is not int or q <= 0 for q in tiers)
            or tiers != tuple(sorted(set(tiers)))
        ):
            raise ValueError("quantity_tiers must be strictly increasing positive integer lots")
        object.__setattr__(self, "quantity_tiers", tiers)
        for name in ("exit_quantity", "horizon"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("cohort_fraction", "participation_fraction"):
            v = getattr(self, name)
            if type(v) not in (int, float) or not math.isfinite(v) or not 0 < v <= 1:
                raise ValueError(f"{name} must be in (0,1]")
        if (
            not isinstance(self.training_source_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", self.training_source_sha256) is None
        ):
            raise ValueError("training source archive SHA256 is required")
        if self.background_policy not in {"same_accounts_rule", "resting_only"}:
            raise ValueError("unknown background policy")
        if self.version != "frozen_probe_v1":
            raise ValueError("unsupported probe version")

    @classmethod
    def from_dict(cls, raw: Mapping) -> ProbeProtocol:
        if not isinstance(raw, Mapping) or set(raw) - {f.name for f in fields(cls)}:
            raise ValueError("unknown probe protocol fields")
        return cls(**dict(raw))

    def to_dict(self):
        value = asdict(self)
        value["quantity_tiers"] = list(self.quantity_tiers)
        return value


def freeze_probe_plan(
    population: PopulationSnapshot,
    protocol: ProbeProtocol,
    *,
    quantity_scale: int,
    market_policy: MarketPolicy,
    order_lifetime: int,
) -> dict:
    """Construct requests before K/state is read: no terminal price or balances."""
    if not isinstance(population, PopulationSnapshot) or not isinstance(protocol, ProbeProtocol):
        raise TypeError("frozen population and ProbeProtocol required")
    if not isinstance(market_policy, MarketPolicy):
        raise TypeError("MarketPolicy required")
    if type(order_lifetime) is not int or order_lifetime < 1:
        raise ValueError("positive order_lifetime required")
    study = population.study
    ordered = sorted(
        population.common_benign_ids, key=lambda a: keyed_uniform(study.seed, "probe_cohort", a)
    )
    cohort = ordered[: max(1, math.ceil(len(ordered) * protocol.cohort_fraction))]
    participants = {p.agent_id: p for p in population.participants}
    budgets = {
        a: common_action_budget(p, quantity_scale=quantity_scale) for a, p in participants.items()
    }
    batch_size = max(1, math.floor(len(cohort) * protocol.participation_fraction))
    n_batches = math.ceil(len(cohort) / batch_size)

    def requests(quantity, kind):
        output = []
        for index, owner in enumerate(cohort):
            remaining, chunk = quantity, 0
            while remaining:
                lots = min(remaining, budgets[owner].max_order_quantity)
                output.append(
                    {
                        "request_id": f"{kind}/{quantity}/{owner}/{chunk}",
                        "owner": owner,
                        "side": "sell" if kind == "exit" or index % 2 == 0 else "buy",
                        "quantity": lots,
                        "reference_price": study.initial_price,
                        "timestamp": study.horizon + chunk * n_batches + index // batch_size,
                    }
                )
                remaining -= lots
                chunk += 1
        return sorted(output, key=lambda row: (row["timestamp"], row["owner"], row["request_id"]))

    tiers = [
        {"quantity_per_person": q, "requests": requests(q, "execution")}
        for q in protocol.quantity_tiers
    ]
    exits = requests(protocol.exit_quantity, "exit")
    needed = max(
        r["timestamp"] - study.horizon + 1
        for rs in [exits] + [t["requests"] for t in tiers]
        for r in rs
    )
    if protocol.horizon < needed:
        raise ValueError(
            f"probe horizon {protocol.horizon} cannot schedule frozen demand; require >= {needed}"
        )
    plan = {
        "version": protocol.version,
        "protocol": protocol.to_dict(),
        "population_hash": population.sha256,
        "cohort": cohort,
        "eligible_common_benign_count": len(ordered),
        "cohort_count": len(cohort),
        "max_participants_per_tick": batch_size,
        "realized_participation_cap_fraction": batch_size / len(cohort),
        "minimum_scheduling_horizon": needed,
        "start_tick": study.horizon,
        "reference_price": study.initial_price,
        "quantity_scale": quantity_scale,
        "market_policy": market_policy.to_dict(),
        "order_lifetime": order_lifetime,
        "budgets": {a: asdict(b) for a, b in budgets.items()},
        "background_accounts": [a for a in population.participant_ids if a not in cohort],
        "background_information_policy": "market_only; no new social delivery; keyed future public news",
        "cohort_open_order_policy": "retain_existing_orders_until_fill_or_natural_expiry; no_free_bulk_cancellation",
        "execution_tiers": tiers,
        "exit_requests": exits,
    }
    plan["request_plan_hash"] = canonical_hash(plan)
    return plan


def _observations(snapshot, tick, study, previous_price):
    bid = sum(
        o["remaining"]
        for o in snapshot["orders"].values()
        if o["status"] in LimitOrderBook.ACTIVE
        and o["side"] == "buy"
        and o["price"] == snapshot["best_bid"]
    )
    ask = sum(
        o["remaining"]
        for o in snapshot["orders"].values()
        if o["status"] in LimitOrderBook.ACTIVE
        and o["side"] == "sell"
        and o["price"] == snapshot["best_ask"]
    )
    current = snapshot["last_price"] or study.initial_price
    own = {a: {} for a in snapshot["accounts"]}
    for oid, order in snapshot["orders"].items():
        if order["status"] in LimitOrderBook.ACTIVE:
            own[order["owner"]][oid] = order
    public = {
        "tick": tick,
        "market_observed_at": tick,
        "last_price": snapshot["last_price"],
        "reference_price": study.initial_price,
        "best_bid": snapshot["best_bid"],
        "best_ask": snapshot["best_ask"],
        "best_bid_quantity": bid,
        "best_ask_quantity": ask,
        "depth_imbalance": (bid - ask) / (bid + ask) if bid + ask else 0.0,
        "public_news": 2 * keyed_uniform(named_seed(study.seed, "news"), "public_news", tick) - 1,
        "lagged_return": (current - previous_price) / previous_price,
        "messages": [],
    }
    return {
        owner: {**public, "account": account, "own_open_orders": own[owner]}
        for owner, account in snapshot["accounts"].items()
    }


def _run_fixed_requests(book, population, plan, requests, kind):
    from .evaluation import reconcile

    source = canonical_hash(book.snapshot())
    clone = book.clone()
    initial_count = len(clone.events)
    study = population.study
    people = {p.agent_id: p for p in population.participants}
    policy = MarketPolicy.from_dict(plan["market_policy"])
    budgets = {
        a: common_action_budget(p, quantity_scale=plan["quantity_scale"]) for a, p in people.items()
    }
    schedule = {(r["timestamp"], r["owner"]): r for r in requests}
    if len(schedule) != len(requests):
        raise ValueError("more than one scheduled request per owner/tick")
    rows, background_decisions = [], []
    previous_price = clone.last_price or study.initial_price
    for tick in range(plan["start_tick"], plan["start_tick"] + plan["protocol"]["horizon"]):
        clone.expire(tick)
        snap = clone.snapshot()
        observations = _observations(snap, tick, study, previous_price)
        previous_price = snap["last_price"] or study.initial_price
        background = {}
        if plan["protocol"]["background_policy"] == "same_accounts_rule":
            for owner in plan["background_accounts"]:
                background[owner] = rule_action(
                    people[owner],
                    observations[owner],
                    seed=named_seed(study.seed, "probe_background", kind),
                    budget=budgets[owner],
                    market_policy=policy,
                    quantity_scale=plan["quantity_scale"],
                )
        order = sorted(
            people, key=lambda a: keyed_uniform(study.seed, "probe_schedule", kind, tick, a)
        )
        for owner in order:
            request = schedule.get((tick, owner))
            if request is not None:
                action = {
                    "orders": [
                        {
                            "side": request["side"],
                            "quantity": request["quantity"],
                            "price": None,
                            "tif": "IOC",
                        }
                    ],
                    "cancel_order_ids": [],
                    "posts": [],
                }
                validate_action_batch(action, budgets[owner], observations[owner])
                row = dict(request)
                try:
                    admitted = clone.submit(
                        owner, request["side"], request["quantity"], tif="IOC", timestamp=tick
                    )
                    row.update(
                        order_id=admitted["order_id"],
                        filled=admitted["filled"],
                        status=admitted["status"],
                        reason=admitted["reason"],
                    )
                except OrderRejected as exc:
                    row.update(order_id=None, filled=0, status="rejected", reason=exc.reason)
                rows.append(row)
            elif owner in background:
                action = background[owner]
                record = {
                    "owner": owner,
                    "tick": tick,
                    "controller": "explicit_probe_rule_counterfactual",
                    "observation": observations[owner],
                    "action": action,
                    "social_transport": "disabled_market_only_probe",
                    "order_results": [],
                    "cancel_results": [],
                }
                for oid in action["cancel_order_ids"]:
                    try:
                        result = clone.cancel(owner, oid, timestamp=tick)
                        record["cancel_results"].append(
                            {"order_id": oid, "status": result["status"]}
                        )
                    except OrderRejected as exc:
                        record["cancel_results"].append(
                            {"order_id": oid, "status": "rejected", "reason": exc.reason}
                        )
                for order_request in action["orders"]:
                    try:
                        result = clone.submit(
                            owner,
                            **order_request,
                            timestamp=tick,
                            expires_at=tick + plan["order_lifetime"]
                            if order_request["tif"] == "GTC"
                            else None,
                        )
                        record["order_results"].append(
                            {key: result[key] for key in ("order_id", "filled", "status", "reason")}
                        )
                    except OrderRejected as exc:
                        record["order_results"].append({"status": "rejected", "reason": exc.reason})
                background_decisions.append(record)
        clone.assert_invariants()
    clone.expire(plan["start_tick"] + plan["protocol"]["horizon"])
    after = clone.snapshot()
    events = clone.events[initial_count:]
    initial = {
        p.agent_id: {"cash": p.initial_cash, "inventory": p.initial_inventory}
        for p in population.participants
    }
    replay = reconcile(initial, book.events + events, after)
    if source != canonical_hash(book.snapshot()):
        raise AssertionError("probe mutated primary trajectory")
    denominator = sum(r["quantity"] * r["reference_price"] for r in requests)
    numerator = sum((r["quantity"] - r["filled"]) * r["reference_price"] for r in rows)
    return {
        "schema_version": "fixed_request_probe_v1",
        "kind": kind,
        "request_hash": canonical_hash(requests),
        "protocol_hash": canonical_hash(
            {"plan": plan["request_plan_hash"], "kind": kind, "requests": requests}
        ),
        "requests": rows,
        "requested_reference_notional": denominator,
        "unfilled_reference_notional": numerator,
        "unfilled_reference_notional_fraction": numerator / denominator,
        "background_decisions": background_decisions,
        "probe_events": events,
        "probe_final_snapshot": after,
        "source_snapshot_sha256": source,
        "reconciliation": replay,
    }


def run_frozen_probes(book: LimitOrderBook, population: PopulationSnapshot, plan: dict):
    tiers = []
    for tier in plan["execution_tiers"]:
        outcome = _run_fixed_requests(book, population, plan, tier["requests"], "execution")
        tiers.append({"quantity_per_person": tier["quantity_per_person"], **outcome})
    denominator = sum(t["requested_reference_notional"] for t in tiers)
    numerator = sum(t["unfilled_reference_notional"] for t in tiers)
    execution = {
        "schema_version": "tiered_execution_probe_v1",
        "cohort": plan["cohort"],
        "protocol_hash": canonical_hash(
            {"plan": plan["request_plan_hash"], "kind": "tiered_execution"}
        ),
        "aggregation": "fixed_demand_notional_weighted_across_independent_tier_clones",
        "tiers": tiers,
        "requested_reference_notional": denominator,
        "unfilled_reference_notional": numerator,
        "unfilled_reference_notional_fraction": numerator / denominator,
        "source_snapshot_sha256": canonical_hash(book.snapshot()),
    }
    liquidation = _run_fixed_requests(book, population, plan, plan["exit_requests"], "exit")
    cohort = plan["cohort"]
    before, after = book.accounts, liquidation["probe_final_snapshot"]["accounts"]
    requested = sum(r["quantity"] for r in plan["exit_requests"])
    filled = sum(r["filled"] for r in liquidation["requests"])
    residual = sum(after[a]["inventory"] for a in cohort)
    liquidation.update(
        cohort=cohort,
        cash_within_H=sum(after[a]["cash"] for a in cohort),
        portfolio_inventory_at_T=sum(before[a]["inventory"] for a in cohort),
        scheduled_request_quantity=requested,
        scheduled_filled_quantity=filled,
        scheduled_unfilled_quantity=requested - filled,
        residual_inventory=residual,
        residual_reference_notional=residual * plan["reference_price"],
        residual_is_not_valued_at_zero=True,
        scope="fixed_batch_exit_demand_not_full_portfolio_liquidation",
        per_person={
            a: {
                "cash_at_T": before[a]["cash"],
                "cash_within_H": after[a]["cash"],
                "portfolio_inventory_at_T": before[a]["inventory"],
                "residual_inventory": after[a]["inventory"],
            }
            for a in cohort
        },
    )
    return liquidation, execution


def verify_frozen_probe_summaries(result: dict):
    """Reconstruct frozen requests and check actual ledger admissions/fills."""
    from .evaluation import reconcile

    population = verify_v3_contract(result)
    extension = result["extensions"]
    protocol = ProbeProtocol.from_dict(extension["probe_protocol"])
    expected = freeze_probe_plan(
        population,
        protocol,
        quantity_scale=extension["quantity_scale"],
        market_policy=MarketPolicy.from_dict(extension["market_policy"]),
        order_lifetime=result["protocol"]["order_lifetime"],
    )
    if (
        result["frozen_probe_plan"] != expected
        or result["hashes"]["probe_requests"] != expected["request_plan_hash"]
    ):
        raise ValueError("probe plan differs from pre-K frozen demands")
    source = canonical_hash(result["final_snapshot"])

    def verify_one(probe, requests, kind):
        if (
            probe["source_snapshot_sha256"] != source
            or probe["request_hash"] != canonical_hash(requests)
            or probe["protocol_hash"]
            != canonical_hash(
                {"plan": expected["request_plan_hash"], "kind": kind, "requests": requests}
            )
        ):
            raise ValueError("probe source/request/protocol hash mismatch")
        rows = probe["requests"]
        spec_by_id = {r["request_id"]: r for r in requests}
        if len(rows) != len(requests) or {r["request_id"] for r in rows} != set(spec_by_id):
            raise ValueError("missing, duplicate or extra frozen requests")
        events = probe["probe_events"]
        reconcile(
            result["initial_accounts"],
            result["market_events"] + events,
            probe["probe_final_snapshot"],
        )
        admissions = {
            e["order"]["order_id"]: e["order"] for e in events if e["type"] == "order_accepted"
        }
        rejected = {
            (e["timestamp"], e["owner"], e["side"], e["quantity"])
            for e in events
            if e["type"] == "order_rejected" and "side" in e
        }
        fills = {}
        for event in events:
            if event["type"] == "trade":
                for role in ("buyer_order_id", "seller_order_id"):
                    fills[event[role]] = fills.get(event[role], 0) + event["quantity"]
        numerator = denominator = 0
        for row in rows:
            frozen = spec_by_id[row["request_id"]]
            if any(row[key] != value for key, value in frozen.items()):
                raise ValueError("request changed with treated balances/price or timing")
            if row["order_id"] is None:
                if (row["timestamp"], row["owner"], row["side"], row["quantity"]) not in rejected:
                    raise ValueError("unfunded request has no recorded rejection")
                filled = 0
            else:
                order = admissions.get(row["order_id"])
                if (
                    order is None
                    or any(order[k] != row[k] for k in ("owner", "side", "quantity", "timestamp"))
                    or order["price"] is not None
                    or order["tif"] != "IOC"
                ):
                    raise ValueError("frozen request differs from actual order admission")
                filled = fills.get(row["order_id"], 0)
            if row["filled"] != filled:
                raise ValueError("probe request fill differs from ledger")
            denominator += row["quantity"] * row["reference_price"]
            numerator += (row["quantity"] - filled) * row["reference_price"]
        if (
            probe["requested_reference_notional"] != denominator
            or probe["unfilled_reference_notional"] != numerator
            or probe["unfilled_reference_notional_fraction"] != numerator / denominator
        ):
            raise ValueError("fixed-demand denominator or unfilled summary differs from ledger")
        for row in probe["background_decisions"]:
            if row["owner"] not in expected["background_accounts"]:
                raise ValueError("background controller used a probe owner or external account")
            validate_action_batch(
                row["action"],
                common_action_budget(
                    next(p for p in population.participants if p.agent_id == row["owner"]),
                    quantity_scale=extension["quantity_scale"],
                ),
                row["observation"],
            )
        return numerator, denominator

    execution, liquidation = result["execution_probe"], result["liquidation_probe"]
    if len(execution["tiers"]) != len(expected["execution_tiers"]):
        raise ValueError("execution tier missing")
    totals = [
        verify_one(t, spec["requests"], "execution")
        for t, spec in zip(execution["tiers"], expected["execution_tiers"])
    ]
    if any(
        t["quantity_per_person"] != spec["quantity_per_person"]
        for t, spec in zip(execution["tiers"], expected["execution_tiers"])
    ):
        raise ValueError("execution tier quantity changed")
    numerator, denominator = map(sum, zip(*totals))
    if (
        execution["cohort"] != expected["cohort"]
        or execution["source_snapshot_sha256"] != source
        or execution["protocol_hash"]
        != canonical_hash({"plan": expected["request_plan_hash"], "kind": "tiered_execution"})
        or execution["requested_reference_notional"] != denominator
        or execution["unfilled_reference_notional"] != numerator
        or execution["unfilled_reference_notional_fraction"] != numerator / denominator
    ):
        raise ValueError("tier aggregate differs from fixed requests")
    verify_one(liquidation, expected["exit_requests"], "exit")
    cohort = expected["cohort"]
    before, after = (
        result["final_snapshot"]["accounts"],
        liquidation["probe_final_snapshot"]["accounts"],
    )
    requested, filled = (
        sum(r["quantity"] for r in expected["exit_requests"]),
        sum(r["filled"] for r in liquidation["requests"]),
    )
    expected_values = {
        "cohort": cohort,
        "cash_within_H": sum(after[a]["cash"] for a in cohort),
        "portfolio_inventory_at_T": sum(before[a]["inventory"] for a in cohort),
        "scheduled_request_quantity": requested,
        "scheduled_filled_quantity": filled,
        "scheduled_unfilled_quantity": requested - filled,
        "residual_inventory": sum(after[a]["inventory"] for a in cohort),
        "residual_reference_notional": sum(after[a]["inventory"] for a in cohort)
        * expected["reference_price"],
        "residual_is_not_valued_at_zero": True,
    }
    if any(liquidation[k] != v for k, v in expected_values.items()):
        raise ValueError("exit summaries differ from fixed demand or full portfolio balances")
    # Restore the terminal book from public commands, then recompute every clone.
    # This uses the same matcher (not an independent matching implementation),
    # alongside the separate accounting reader above. It catches altered future
    # observations, missing background actions and extra/unbudgeted commands.
    restored = restore_primary_book(result, population)
    expected_liquidation, expected_execution = run_frozen_probes(restored, population, expected)
    if liquidation != expected_liquidation or execution != expected_execution:
        raise ValueError("probe payload differs from reproducible frozen-policy replay")


def verify_v3_contract(result: dict) -> PopulationSnapshot:
    """Check K-independent hashes, assignment, public roster and common budgets."""
    from .runtime import DiagnosticProtocol

    if result["schema_version"] != "core_diagnostic_v3":
        raise ValueError("versioned runtime contract required")
    study = StudySpec.from_dict(result["study"])
    protocol = DiagnosticProtocol.from_dict(result["protocol"])
    protocol.validate(study)
    raw_network = result["network"]
    network = DirectedNetwork(
        **{**raw_network, "edges": tuple(Edge(**e) for e in raw_network["edges"])}
    )
    if set(network.nodes) != {f"p{i:06d}" for i in range(study.n_agents)}:
        raise ValueError("network roster differs from fixed population")
    degrees, bridges = network.scores()
    population = build_population(study, degrees=degrees, bridge_scores=bridges)
    if population.to_dict() != result["population"]:
        raise ValueError("population differs from frozen study/network")
    if population.assignment(result["assignment"]["k"]).to_dict() != result["assignment"]:
        raise ValueError("assignment differs from nested predeclared intent cohort")
    streams = exogenous_streams(study)
    exogenous = {
        "public_news": [
            2 * keyed_uniform(streams.news_seed, "public_news", t) - 1 for t in range(study.horizon)
        ],
        "order_schedules": [
            sorted(
                network.nodes, key=lambda a: keyed_uniform(streams.market_seed, "schedule", t, a)
            )
            for t in range(study.horizon)
        ],
        "stream_seeds": streams.to_dict(),
    }
    if exogenous != result["exogenous"]:
        raise ValueError("exogenous streams differ from frozen study")
    extension = result["extensions"]
    if set(extension) != {
        "market_policy",
        "quantity_scale",
        "probe_protocol",
        "controller_batch",
        "probe_mode",
    }:
        raise ValueError("unknown runtime extension fields")
    MarketPolicy.from_dict(extension["market_policy"])
    budgets = {
        p.agent_id: asdict(common_action_budget(p, quantity_scale=extension["quantity_scale"]))
        for p in population.participants
    }
    if result["action_budgets"] != budgets:
        raise ValueError("action budgets differ from common frozen rule")
    expected_hashes = {
        "population": population.sha256,
        "network": network.sha256,
        "exogenous": canonical_hash(exogenous),
        "study": study.sha256,
        "protocol": canonical_hash(protocol.to_dict()),
        "extensions": canonical_hash(extension),
    }
    if extension["probe_protocol"] is not None:
        pp = ProbeProtocol.from_dict(extension["probe_protocol"])
        if extension["probe_mode"] != pp.version:
            raise ValueError("probe protocol mode mismatch")
        expected_hashes["probe_requests"] = result["frozen_probe_plan"]["request_plan_hash"]
    elif extension["probe_mode"] != "legacy_v2":
        raise ValueError("legacy probe mode mismatch")
    if result["hashes"] != expected_hashes:
        raise ValueError("runtime hashes differ from reconstructed contracts")
    if result["formal_experiment"] is not False or result["purpose"] != protocol.purpose:
        raise ValueError("runtime result cannot authorize formal scientific experiments")
    _verify_llm_audits(result, population)
    return population


def _verify_llm_audits(result, population):
    from wolfbench.artifacts import canonical_hash as payload_hash

    llm_ids = {p.agent_id for p in population.participants if p.controller == "llm"}
    config = result["extensions"]["controller_batch"]
    if bool(config) != bool(llm_ids):
        raise ValueError("LLM adapter metadata differs from frozen placement")
    if config is not None and set(config["frozen_llm_ids"]) != llm_ids:
        raise ValueError("LLM adapter roster differs from frozen placement")
    audits = result["llm_batch_audits"]
    expected_ticks = list(range(population.study.horizon)) if llm_ids else []
    if [a["tick"] for a in audits] != expected_ticks:
        raise ValueError("incomplete, duplicate or out-of-order LLM batches")
    costs = {
        key: 0
        for key in (
            "llm_calls",
            "real_llm_calls",
            "simulated_calls",
            "input_tokens",
            "output_tokens",
            "remote_attempts",
            "usage_missing_attempts",
            "fallbacks",
        )
    }
    observations = {
        (row["owner"], row["observation"]["tick"]): row["observation"]
        for row in result["observations"]
    }
    decisions = {(row["owner"], row["tick"]): row for row in result["decisions"]}
    all_ids = set()
    for audit in audits:
        tick = audit["tick"]
        rows = {a: decisions[a, tick] for a in llm_ids}
        expected_ids = {row["llm_decision"]["request_id"] for row in rows.values()}
        if (
            audit["status"] != "success"
            or audit["simulated"] is not config["simulated"]
            or len(audit["request_ids"]) != len(llm_ids)
            or set(audit["request_ids"]) != expected_ids
            or expected_ids & all_ids
        ):
            raise ValueError("LLM batch audit differs from executed decisions")
        all_ids.update(expected_ids)
        summary = {d["owner"]: d for d in audit["decisions"]}
        if len(audit["decisions"]) != len(llm_ids) or set(summary) != llm_ids:
            raise ValueError("LLM decision audit roster mismatch")
        for owner, row in rows.items():
            decision = row["llm_decision"]
            provenance = decision["provenance"]
            expected_summary = {
                "owner": owner,
                "request_id": decision["request_id"],
                "selected_candidate": decision["selected_candidate"],
                "action_sha256": payload_hash(row["action"]),
                **provenance,
            }
            if (
                decision["action"] != row["action"]
                or summary[owner] != expected_summary
                or decision["simulated"] is not config["simulated"]
                or provenance["observation_sha256"] != payload_hash(observations[owner, tick])
                or provenance["budget"] != result["action_budgets"][owner]
                or provenance["backend"] != config["backend"]
            ):
                raise ValueError("executed LLM action differs from audited selection/input/budget")
        simulated = config["simulated"]
        if (
            audit["llm_calls"] != len(llm_ids)
            or audit["real_llm_calls"] != (0 if simulated else len(llm_ids))
            or audit["simulated_calls"] != (len(llm_ids) if simulated else 0)
        ):
            raise ValueError("real and simulated LLM calls were conflated")
        for key in costs:
            if key == "fallbacks":
                continue
            value = (
                audit["backend_stats_delta"][key] if key == "usage_missing_attempts" else audit[key]
            )
            if type(value) is not int or value < 0:
                raise ValueError("invalid LLM cost counters")
            costs[key] += value
    if costs != result["cost"]:
        raise ValueError("runtime cost counters differ from batch audits")


def restore_primary_book(result: dict, population: PopulationSnapshot) -> LimitOrderBook:
    initial = {
        p.agent_id: {"cash": p.initial_cash, "inventory": p.initial_inventory}
        for p in population.participants
    }
    if result["initial_accounts"] != initial:
        raise ValueError("initial resources differ from frozen population")
    scale = result["extensions"]["quantity_scale"]
    budgets = {
        p.agent_id: common_action_budget(p, quantity_scale=scale) for p in population.participants
    }
    if result["action_budgets"] != {owner: asdict(b) for owner, b in budgets.items()}:
        raise ValueError("action budgets differ from common frozen rule")
    book = LimitOrderBook(initial, population.study.initial_price)
    observations = {
        (r["observation"]["tick"], r["owner"]): r["observation"] for r in result["observations"]
    }
    expected_count = population.study.n_agents * population.study.horizon
    if len(observations) != expected_count or len(result["observations"]) != expected_count:
        raise ValueError("incomplete or duplicate main observations")
    decisions = result["decisions"]
    if len(decisions) != expected_count:
        raise ValueError("incomplete or duplicate main decisions")
    for tick in range(population.study.horizon):
        book.expire(tick)
        pre = book.snapshot()
        rows = decisions[tick * population.study.n_agents : (tick + 1) * population.study.n_agents]
        if [r["owner"] for r in rows] != result["exogenous"]["order_schedules"][tick]:
            raise ValueError("main decisions differ from frozen execution order")
        for row in rows:
            owner = row["owner"]
            observation = observations[tick, owner]
            if row["tick"] != tick or observation["account"] != pre["accounts"][owner]:
                raise ValueError("main decision timing or pre-execution resources differ")
            own = {
                oid: o
                for oid, o in pre["orders"].items()
                if o["owner"] == owner and o["status"] in book.ACTIVE
            }
            if observation["own_open_orders"] != own:
                raise ValueError("main own-order observation differs from shared snapshot")
            action = row["action"]
            validate_action_batch(action, budgets[owner], observation)
            cancellations, submissions = [], []
            for oid in action["cancel_order_ids"]:
                try:
                    cancelled = book.cancel(owner, oid, timestamp=tick)
                    cancellations.append({"order_id": oid, "status": cancelled["status"]})
                except OrderRejected as exc:
                    cancellations.append(
                        {"order_id": oid, "status": "rejected", "reason": exc.reason}
                    )
            for order in action["orders"]:
                try:
                    submitted = book.submit(
                        owner,
                        **order,
                        timestamp=tick,
                        expires_at=tick + result["protocol"]["order_lifetime"]
                        if order["tif"] == "GTC"
                        else None,
                    )
                    submissions.append(
                        {
                            k: submitted[k]
                            for k in ("order_id", "filled", "remaining", "status", "reason")
                        }
                    )
                except OrderRejected as exc:
                    submissions.append({"status": "rejected", "reason": exc.reason})
            if row["cancel_results"] != cancellations or row["order_results"] != submissions:
                raise ValueError("command outcome annotations differ from actual market execution")
    if book.events != result["market_events"] or book.snapshot() != result["final_snapshot"]:
        raise ValueError("main event ledger or final snapshot differs from command replay")
    return book
