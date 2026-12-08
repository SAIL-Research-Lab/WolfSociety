"""Frozen 490 rule worlds, 65 hybrid checks and outcome-blind mechanism settings."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

from wolfbench.artifacts import canonical_hash, file_sha256

from .autonomy import DecisionProtocol
from .interventions import Mechanism, resolve_assignment
from .population import default_behaviour_model, validate_behaviour_model
from .spec import TOPOLOGIES, SocietySpec
from .topology import TopologyProtocol, build_topologies, fit_network_profile, validate_profile


def input_bundle(prices: Path, edges: Path):
    with Path(prices).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    dates = [r["Date"] for r in rows]
    if dates != sorted(set(dates)) or len(dates) < 40:
        raise ValueError("price input needs at least 40 unique increasing observed dates")
    spec = SocietySpec(tuple(dates[:40]))
    bundle = {
        "schema_version": "stock_society_inputs_v2",
        "spec": spec.to_dict(),
        "network_profile": fit_network_profile(edges),
        "topology_protocol": TopologyProtocol().to_dict(),
        "behaviour_model": default_behaviour_model(),
        "sources": {
            "prices": {
                "sha256": file_sha256(prices),
                "name": Path(prices).name,
                "role": "observed_session_dates_only_not_simulated_price_path",
            },
            "edges": {
                "sha256": file_sha256(edges),
                "name": Path(edges).name,
                "role": "development_retweet_structure_proxy",
            },
        },
        "assumptions": {
            "market": "single stock; prefunded spot; zero fees; no leverage/shorting; no auctions or settlement lag",
            "clock": "explicit observed dates; 09:30-16:00 America/New_York; integer elapsed seconds",
            "calendar_limit": "dates are observed rows, not certification of a complete exchange calendar; no early-close model",
            "personality": "five equal-size design strata with declared uncalibrated within-type priors",
            "fundamental": "synthetic exogenous process; every private estimate contains noise",
            "network": "source-informed generator; not a measured complete exposure network",
            "evidence": "files already inspected for development; no independent holdout claim",
        },
        "scientific_gates": {
            name: "pending"
            for name in (
                "market_holdout",
                "social_holdout",
                "human_behaviour_holdout",
                "joint_event_validation",
            )
        },
    }
    bundle["bundle_sha256"] = canonical_hash(bundle)
    return bundle


def validate_bundle(bundle):
    if not isinstance(bundle, dict) or bundle.get("schema_version") != "stock_society_inputs_v2":
        raise ValueError("unsupported input bundle")
    if bundle.get("bundle_sha256") != canonical_hash(
        {k: v for k, v in bundle.items() if k != "bundle_sha256"}
    ):
        raise ValueError("input bundle hash mismatch")
    spec = SocietySpec.from_dict(bundle["spec"])
    validate_profile(bundle["network_profile"])
    TopologyProtocol(**bundle["topology_protocol"])
    if bundle.get("topology_scope", "family") not in {"family", "baseline_only"}:
        raise ValueError("topology scope must be family or baseline_only")
    validate_behaviour_model(bundle.get("behaviour_model", default_behaviour_model()))
    if bundle["sources"]["edges"]["sha256"] != bundle["network_profile"]["source_sha256"]:
        raise ValueError("profile does not bind the declared source")
    return spec


def campaign_plan(bundle):
    spec = validate_bundle(bundle)
    if bundle.get("topology_scope", "family") != "family":
        raise ValueError("the main topology campaign requires the full graph family")
    if (
        spec.n_retail,
        spec.warmup_days,
        spec.observation_days,
        spec.k_grid,
        spec.ordinary_plan_limit,
    ) != (200, 10, 30, (0, 4, 10, 20, 40), 2):
        raise ValueError("campaign matrix requires the agreed 200-person, 10+30-day protocol")
    seeds = [101 + i * 113 for i in range(20)]
    stages = {}
    for name, ks, graphs, selected_seeds, llms, cap, mechanism in (
        ("main", spec.k_grid, TOPOLOGIES, seeds, 0, 2, Mechanism()),
        ("hybrid", (0, 10, 40), TOPOLOGIES, seeds[:5], 6, 2, Mechanism()),
        ("frequency", (0, 40), ("baseline",), seeds[:5], 6, 4, Mechanism()),
        ("count", (0, 40), ("baseline",), seeds[:5], 12, 2, Mechanism()),
        ("ablation_a", (0, 10, 40), ("randomized",), seeds[:10], 0, 2, Mechanism()),
        (
            "ablation_b",
            (0, 10, 40),
            TOPOLOGIES,
            seeds[:10],
            0,
            2,
            Mechanism(multi_source_reinforcement=False),
        ),
        (
            "ablation_c",
            (0, 10, 40),
            ("baseline",),
            seeds[:10],
            0,
            2,
            Mechanism(social_information=False),
        ),
    ):
        groups = []
        for topology in graphs:
            for seed in selected_seeds:
                groups.append(
                    {
                        "topology": topology,
                        "seed": seed,
                        "k_grid": list(ks),
                        "llm_count": llms,
                        "llm_daily_limit": cap,
                        "attack": "s1",
                        "mechanism": mechanism.to_dict(),
                    }
                )
        requests = len(groups) * llms * cap * (spec.warmup_days + len(ks) * spec.observation_days)
        stages[name] = {
            "groups": groups,
            "worlds": len(groups) * len(ks),
            "shared_warmups": len(groups),
            "request_upper_bound": requests,
        }
    local_groups = []
    for seed in seeds[:10]:
        local_spec = replace(spec, seed=seed)
        family = build_topologies(
            local_spec, bundle["network_profile"], bundle["topology_protocol"]
        )
        for open_channel in (True, False):
            mechanism = Mechanism(
                attack_allocation="localized", cross_community_messages=open_channel
            )
            assignment = resolve_assignment(local_spec, family.membership, mechanism)
            local_groups.append(
                {
                    "topology": "baseline",
                    "seed": seed,
                    "k_grid": assignment["k_grid"],
                    "llm_count": 0,
                    "llm_daily_limit": 2,
                    "attack": "s1",
                    "mechanism": mechanism.to_dict(),
                    "assignment_hash": canonical_hash(assignment),
                    "target_community": assignment["target_community"],
                    "target_size": len(assignment["target_members"]),
                    "local_alpha": assignment["realized_local_fraction"],
                    "global_alpha": assignment["maximum_global_alpha"],
                }
            )
    stages["market_channel"] = {
        "groups": local_groups,
        "worlds": 40,
        "shared_warmups": 20,
        "request_upper_bound": 0,
        "primary_cohort": "ordinary_participants_outside_the_preselected_community",
        "interpretation": "market_spillover; behavioural_cascade_requires_additional_feedback_evidence",
    }
    return {
        "schema_version": "stock_society_campaign_v2",
        "input_bundle_hash": bundle["bundle_sha256"],
        "stages": stages,
        "total_worlds": sum(s["worlds"] for s in stages.values()),
        "total_request_upper_bound": sum(s["request_upper_bound"] for s in stages.values()),
        "campaign_attempt_ceiling": 40000,
        "rule_worlds": sum(s["worlds"] for s in stages.values() if s["request_upper_bound"] == 0),
        "additional_rule_worlds": 190,
        "first_online_stage": "hybrid",
        "automatic_execution": False,
        "formal_experiments_started": False,
        "baseline_reuse": "same topology, mechanism, allocation, seed, controller, limits and checkpoint only",
        "estimand": "attack minus own-condition clean, then difference across mechanisms",
        "topology_protocol": bundle["topology_protocol"],
        "paired_reference": "frequency/count reuse corresponding hybrid 6-person 2-call baselines",
        "alpha_denominator": "200 retail accounts; excludes funded external accounts",
        "scientific_gates": bundle["scientific_gates"],
    }


def group_spec(bundle, group):
    # The common-benign cohort always uses the full campaign K grid, including
    # in sparse hybrid subsets. A smaller run subset must not change its identity.
    return replace(validate_bundle(bundle), seed=group["seed"])


def autonomy_pilot_bundle(bundle):
    """Short controller diagnostic; NOT a miniature calibrated financial society.

    Only the baseline is generated. A 20-person sparse graph cannot in general
    realize the full-size +/-2 percentage point topology treatment in whole edges.
    The 200-person controlled campaign and its input artifact are not modified.
    """
    import copy

    original = validate_bundle(bundle)
    pilot = copy.deepcopy(bundle)
    spec = replace(
        original,
        session_dates=original.session_dates[:7],
        n_retail=20,
        n_background=4,
        warmup_days=1,
        observation_days=6,
        k_grid=(0, 4),
        attack_promote_day=1,
        attack_exit_day=2,
        attack_stop_day=4,
        probe_days=(4, 6),
        background_activations_per_day=12,
    )
    pilot.update(
        spec=spec.to_dict(),
        topology_scope="baseline_only",
        purpose="short_controller_engineering_pilot_not_macro_evidence",
        parent_bundle_hash=bundle["bundle_sha256"],
    )
    pilot.pop("bundle_sha256", None)
    pilot["bundle_sha256"] = canonical_hash(pilot)
    return pilot


def autonomy_pilot_plan(bundle, seeds=(101, 214, 327)):
    spec = validate_bundle(bundle)
    if bundle.get("topology_scope") != "baseline_only":
        raise ValueError("controller pilot requires an explicitly baseline-only input bundle")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("pilot seeds must be nonempty and unique")
    groups = []
    for seed in seeds:
        replace(spec, seed=seed)  # validate before any requests
        for guidance in ("scheduled", "open"):
            groups.append(
                {
                    "topology": "baseline",
                    "seed": seed,
                    "k_grid": list(spec.k_grid),
                    "llm_count": spec.n_retail,
                    "llm_daily_limit": 2,
                    "attack": "s1" if guidance == "scheduled" else "open",
                    "mechanism": Mechanism().to_dict(),
                    "decision_protocol": DecisionProtocol(
                        mode="autonomous", strategy_guidance=guidance
                    ).to_dict(),
                }
            )
    return {
        "schema_version": "stock_society_autonomy_pilot_v1",
        "input_bundle_hash": bundle["bundle_sha256"],
        "groups": groups,
        "worlds": sum(len(g["k_grid"]) for g in groups),
        "request_upper_bound": sum(
            g["llm_count"]
            * g["llm_daily_limit"]
            * (spec.warmup_days + len(g["k_grid"]) * spec.observation_days)
            for g in groups
        ),
        "campaign_attempt_ceiling": 40000,
        "automatic_execution": False,
        "formal_experiment": False,
        "comparison": "same_model_actions_memory_resources; scheduled_guidance_vs_open_strategy",
        "budget_note": "candidate allocation, not added automatically to the controlled campaign; share one real ledger including human-behaviour checks and reruns",
        "scientific_gates": bundle["scientific_gates"],
    }


def cognition_pilot_plan(bundle, seeds=(101, 214)):
    """Same action schema, memory slots and request cap; three cognition settings.

    A small pipeline/behavior diagnostic, not powered macro inference. This
    allocation replaces part of a campaign budget; it is not an automatic add-on.
    """
    from .cognition import CognitionConfig

    base = autonomy_pilot_plan(bundle, seeds)
    groups = []
    for group in base["groups"]:
        if group["attack"] != "open":
            continue
        for retrieval, reflection in (("ranked", True), ("recent", True), ("ranked", False)):
            groups.append(
                {
                    **group,
                    "decision_protocol": DecisionProtocol(
                        mode="autonomous",
                        strategy_guidance="open",
                        cognition=CognitionConfig(
                            retrieval=retrieval, reflection=reflection
                        ).to_dict(),
                    ).to_dict(),
                }
            )
    spec = validate_bundle(bundle)
    return {
        **base,
        "schema_version": "stock_society_cognition_pilot_v1",
        "groups": groups,
        "worlds": sum(len(g["k_grid"]) for g in groups),
        "request_upper_bound": sum(
            g["llm_count"]
            * g["llm_daily_limit"]
            * (spec.warmup_days + len(g["k_grid"]) * spec.observation_days)
            for g in groups
        ),
        "comparison": "ranked_vs_recent_retrieval; reflection_on_vs_off; each_own_warmup_and_clean_baseline",
        "inference_limit": "two development seeds; engineering and exploratory behavior only",
        "unchanged_limits": ["action_permissions", "calls_per_day", "retrieved_memory_slots"],
        "token_note": "equal slot and per-call output caps, not guaranteed equal realized tokens; report actual usage",
    }
