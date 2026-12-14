"""Frozen study design. One job owns its warmup, K siblings and policy tails."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product

from wolfbench.artifacts import canonical_hash

from .autonomy import DecisionProtocol
from .design import validate_bundle
from .interventions import (
    SOURCE_CHANNELS,
    Mechanism,
    isolated_senders,
    resolve_research_allocation,
    routing_network,
)
from .policy import NOTICE_NAMES, POLICY_NAMES
from .topology import TopologyProtocol, build_topologies

GRID = {20: (0, 1, 2), 50: (0, 1, 2, 4), 100: (0, 2, 4, 8)}
POLICY_K = {20: 1, 50: 2, 100: 4}
CONFIRM = tuple(5001 + 113 * i for i in range(8))
MAIN = "confirmatory_scale_and_dose"
POLICY = "policy_branches"
ROUTES = ("open", "blocked")
CAPACITIES = (0.5, 1.0)
PILOT_ALLOWANCE = 400
CHANNELS = "source_channels"
NOTICE = "correction_visibility"
MECHANISM_SEEDS = (6001, 6114, 6227, 6340)
BLOCKED = ("blocked",)


@dataclass(frozen=True)
class Stage:
    sizes: tuple
    seeds: tuple
    shares: tuple = (1,)
    days: int = 6
    cap: int = 2
    paired_only: bool = False
    routes: tuple = ROUTES
    capacities: tuple = CAPACITIES
    channels: tuple = ("both",)


STAGES = {
    "interface": Stage((20,), (101,), routes=("open",), capacities=(1.0,)),
    "development": Stage((20, 50), (101, 214, 327), (0, 0.2, 0.5, 1), paired_only=True),
    MAIN: Stage(tuple(GRID), CONFIRM),
    CHANNELS: Stage(
        tuple(GRID), MECHANISM_SEEDS, paired_only=True, routes=BLOCKED, channels=SOURCE_CHANNELS
    ),
    NOTICE: Stage(tuple(GRID), MECHANISM_SEEDS, paired_only=True, routes=BLOCKED),
    "mixed_controller_sensitivity": Stage((50,), CONFIRM[:4], (0, 0.2, 0.5)),
    "long_horizon_validation": Stage(
        (20, 100), (7001, 7114), days=30, paired_only=True, routes=BLOCKED, capacities=(1.0,)
    ),
    "second_model": Stage((50,), CONFIRM[:4]),
    "planning_frequency_four": Stage((50,), CONFIRM[:2], cap=4, routes=BLOCKED),
}


def research_bundle(source, group):
    """Derive one immutable condition. Always use the FULL grid for identity."""
    base = validate_bundle(source)
    n, capacity = group["retail"], group["capacity"]
    days = STAGES[group["stage"]].days
    spec = replace(
        base,
        seed=group["seed"],
        session_dates=base.session_dates[: days + 1],
        n_retail=n,
        n_background=n // 10,
        warmup_days=1,
        observation_days=days,
        k_grid=GRID[n],
        ordinary_plan_limit=2,
        attack_promote_day=1,
        attack_exit_day=2,
        attack_stop_day=4,
        probe_days=tuple(sorted({4, 6, days})),
        background_capital_multiple=capacity,
        background_activations_per_day=48,
        background_order_quantity=round(30 * capacity),
    )
    bundle = {
        **source,
        "spec": spec.to_dict(),
        "parent_bundle_hash": source["bundle_sha256"],
        "topology_protocol": TopologyProtocol(equal_communities=True).to_dict(),
        "topology_scope": "baseline_only",
        "assumptions": {
            **source.get("assumptions", {}),
            "topology_intervention": "five equal communities, fixed baseline graph, cross-community routing treatment",
        },
    }
    del bundle["bundle_sha256"]
    bundle["bundle_sha256"] = canonical_hash(bundle)
    return bundle


def _split(stage, n, seed):
    if stage in (CHANNELS, NOTICE):
        if n == 100:
            return "scale_test" if seed == MECHANISM_SEEDS[0] else "scale_and_seed_test"
        return "diagnostic" if seed == MECHANISM_SEEDS[0] else "replication"
    if stage != MAIN:
        return "diagnostic" if stage in ("interface", "development") else "sensitivity"
    if n == 100:
        return "scale_and_seed_test" if seed in CONFIRM[6:] else "scale_test"
    return "train" if seed in CONFIRM[:4] else "validation" if seed in CONFIRM[4:6] else "seed_test"


def _groups(name, stage):
    pilot = name == "interface"
    axes = product(
        stage.sizes,
        stage.seeds,
        stage.shares,
        stage.capacities,
        stage.routes,
        stage.channels,
    )
    for n, seed, share, capacity, route, channel in axes:
        dose = POLICY_K[n]
        ks = [dose] if pilot else [0, dose] if stage.paired_only else list(GRID[n])
        family, policies = None, ()
        if name == MAIN and route == "blocked":
            family, policies = "support", POLICY_NAMES
        elif name == NOTICE:
            family, policies = "notice", NOTICE_NAMES
        doses = [0, dose] if policies else []
        count = round(n * share)
        observation = count * stage.cap * (1 + stage.days * len(ks))
        tails = count * stage.cap * (stage.days - 3) * len(policies[1:]) * len(doses)
        yield {
            "stage": name,
            "retail": n,
            "seed": seed,
            "capacity": capacity,
            "route": route,
            "split": _split(name, n, seed),
            "k_grid": ks,
            "llm_count": count,
            "llm_daily_limit": stage.cap,
            "model_slot": "secondary" if name == "second_model" else "primary",
            "topology": "baseline",
            "attack": "open",
            "decision_protocol": DecisionProtocol(
                mode="autonomous", strategy_guidance="open"
            ).to_dict(),
            "mechanism": Mechanism(
                attack_allocation="localized",
                cross_community_messages=route == "open",
                source_channel=channel,
                minimum_peer_access=name in (CHANNELS, NOTICE),
            ).to_dict(),
            "policy_family": family,
            "policy_names": list(policies),
            "policy_doses": doses,
            "request_upper_bound": observation + tails,
            "tail_request_upper_bound": tails,
        }


def experiment_budget():
    stages = []
    for name, stage in STAGES.items():
        groups = list(_groups(name, stage))
        attempts = sum(g["request_upper_bound"] - g["tail_request_upper_bound"] for g in groups)
        summary = {
            "name": name,
            "sizes": list(stage.sizes),
            "llm_shares": list(stage.shares),
            "seeds": list(stage.seeds),
            "warmup_groups": len(groups),
            "routes": list(stage.routes),
            "capacities": list(stage.capacities),
            "source_channels": list(stage.channels),
            "minimum_peer_access": name in (CHANNELS, NOTICE),
            "observation_days": stage.days,
            "daily_call_limit": stage.cap,
            "observation_worlds": sum(len(g["k_grid"]) for g in groups),
            "k_grid_by_size": {str(g["retail"]): g["k_grid"] for g in groups},
            "requests_upper_bound": attempts,
        }
        if name == "interface":
            summary.update(
                requests_upper_bound=PILOT_ALLOWANCE,
                scheduled_attempts_upper_bound=attempts,
                unused_allowance=PILOT_ALLOWANCE - attempts,
                route="open",
                capacity=1.0,
            )
        stages.append(summary)
        if name in (MAIN, NOTICE):
            parents = sum(len(g["policy_doses"]) for g in groups)
            tails = POLICY_NAMES[1:] if name == MAIN else NOTICE_NAMES[1:]
            stages.append(
                {
                    "name": POLICY if name == MAIN else "visibility_branches",
                    "runs_with": name,
                    "includes_matched_k0": True,
                    "parent_worlds": parents,
                    "branch_names": list(tails),
                    "additional_trajectories": parents * len(tails),
                    "checkpoint_observation_day": 3,
                    "route": "blocked",
                    "policy_k_by_size": {str(n): k for n, k in POLICY_K.items()},
                    "requests_upper_bound": sum(g["tail_request_upper_bound"] for g in groups),
                }
            )
    total = sum(s["requests_upper_bound"] for s in stages)
    reserve = (total + 9) // 10
    return {
        "schema_version": "retail_matrix_v2",
        "measurement": "intraday_and_natural_v2",
        "max_retail_population": max(GRID),
        "sizes": list(GRID),
        "main_llm_coverage": 1,
        "community_count": 5,
        "attack_allocation": "localized",
        "warmup_days": 1,
        "message_routes": list(ROUTES),
        "capacity_multipliers": list(CAPACITIES),
        "prediction_scale_holdout": 100,
        "stages": stages,
        "planned_requests_upper_bound": total,
        "contingency_requests_10_percent": reserve,
        "proposed_envelope": total + reserve,
        "automatic_execution": False,
    }


def campaign_plan(bundle):
    """Freeze real graph and roster hashes before any model calls or outcomes."""
    validate_bundle(bundle)
    graphs, assignments, rosters, groups = {}, {}, {}, []
    for name, stage in STAGES.items():
        for g in _groups(name, stage):
            key = g["retail"], g["seed"]
            roster_key = (*key, g["llm_count"])
            if roster_key not in assignments:
                inputs = research_bundle(bundle, g)
                spec = validate_bundle(inputs)
                if key not in graphs:
                    graphs[key] = build_topologies(
                        spec,
                        inputs["network_profile"],
                        inputs["topology_protocol"],
                        baseline_only=True,
                    )
                assignment, manifest = resolve_research_allocation(
                    spec, graphs[key].membership, Mechanism(**g["mechanism"]), g["llm_count"]
                )
                roster_hash = manifest["manifest_sha256"]
                rosters[roster_hash] = manifest
                assignments[roster_key] = assignment, roster_hash
            allocation, g["roster_hash"] = assignments[roster_key]
            g["assignment_hash"] = canonical_hash(allocation)
            graph = graphs[key].networks["baseline"]
            g["network_hash"] = graph.sha256
            route = routing_network(
                graph, graphs[key].membership, Mechanism(**g["mechanism"]), allocation
            )
            g["routing_network_hash"] = route.sha256
            g["isolated_senders_before"] = isolated_senders(graph, allocation)
            g["isolated_senders_after"] = isolated_senders(route, allocation)
            groups.append(g)
    budget = experiment_budget()
    plan = {
        "input_bundle_hash": bundle["bundle_sha256"],
        "budget": budget,
        "groups": groups,
        "rosters": rosters,
        "scientific_gates": bundle["scientific_gates"],
        "formal_experiments_started": False,
    }
    return {**plan, "plan_sha256": canonical_hash(plan)}


def select_groups(
    plan,
    stage,
    *,
    retail=None,
    seed=None,
    route=None,
    capacity=None,
    llm_count=None,
    source_channel=None,
):
    if stage not in STAGES:
        raise ValueError("choose one executable stage; policy branches run with their parent stage")
    filters = dict(
        stage=stage, retail=retail, seed=seed, route=route, capacity=capacity, llm_count=llm_count
    )
    groups = [g for g in plan["groups"] if all(v is None or g[k] == v for k, v in filters.items())]
    if source_channel is not None:
        groups = [g for g in groups if g["mechanism"]["source_channel"] == source_channel]
    if not groups:
        raise ValueError("no frozen groups match the selection")
    return groups
