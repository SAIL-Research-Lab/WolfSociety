"""Rule-only engineering control for an information and market boundary.

Build both markets from the original population, before any warmup. The outside
market is run separately at each K. A zero difference here is expected by
construction and cannot establish the magnitude of any behavioural mechanism.
"""

from dataclasses import replace

from wolfbench.artifacts import canonical_hash, package_source_manifest
from wolfbench.core.market import LimitOrderBook

from .autonomy_validation import verify_autonomy
from .design import validate_bundle
from .interventions import Mechanism
from .matrix import campaign_plan, research_bundle, select_groups
from .research_measurement import verify_intraday, verify_quote_records
from .runtime import SocietyWorld
from .topology import build_topologies
from .validation import (
    _replay_delivery,
    _verify_observation_cursors,
    _verify_schedule,
    verify_result,
)


def _accounts(world):
    """Use whole background accounts. Never round a fractional provider."""
    backgrounds = sorted(a for a in world.initial if a.startswith("b"))
    outside = set(world.outside)
    count, remainder = divmod(len(backgrounds) * len(outside), len(world.traders))
    if remainder or not 0 < count < len(backgrounds):
        raise ValueError("cannot partition the frozen background accounts proportionally")
    outside.update(backgrounds[:count])
    return {"outside": outside, "source": set(world.initial) - outside}


def _restrict(world, zone):
    """Keep the original endowments and actor IDs, including the wake RNG keys."""
    if world.next_day or world.llm_ids or world.mechanism.cross_community_messages:
        raise ValueError("partition requires a fresh, blocked rule world")
    actors = _accounts(world)[zone]
    for field in ("initial", "traders", "memory", "journals"):
        setattr(world, field, {a: v for a, v in getattr(world, field).items() if a in actors})
    world.outside = world.outside.intersection(actors)
    world.cohort = tuple(a for a in world.cohort if a in actors)
    # n_retail remains the original population size, never regenerate the
    # smaller market's profiles or scale its providers' initial balances.
    count = len(world.initial) - len(world.traders)
    world.spec = replace(world.spec, n_background=count)
    world.book = LimitOrderBook(world.initial, world.spec.initial_price)
    world.context = {**world.context, "diagnostic_partition": zone, "spec": world.spec.to_dict()}
    world.context_hash = canonical_hash(world.context)


def _check_segment(world, result):
    # SocietyWorld.result reconciles every trade and balance against the book.
    # The normal verify_result requires the entire population on one market.
    spec, traders = world.spec, world.traders
    providers = [a for a in world.initial if a.startswith("b")]
    _verify_schedule(result, spec, traders, background_ids=providers)
    _verify_observation_cursors(result["plans"], result["market_events"], set())
    verify_quote_records(
        result["background_quote_records"],
        result["market_events"],
        initial=world.initial,
        spec=spec,
    )
    verify_intraday(result, spec, world.outside, traders=traders)
    _replay_delivery(result, spec, world.router.network, traders)
    # There are no online controllers whose trust updates require a feed map.
    verify_autonomy(result, spec, traders, world.protocol, {})
    for event in result["social_events"]:
        if event.get("author", event.get("recipient")) not in traders:
            raise ValueError("social event escaped its partition")


def _fingerprint(result):
    # Branch namespaces necessarily differ between doses. They are never
    # supplied as observations. Preserve every actual input, plan and outcome.
    return {
        key: canonical_hash(
            [{k: v for k, v in r.items() if k != "plan_id"} for r in result[key]]
            if key in ("plans", "decisions", "trust_events")
            else result[key]
        )
        for key in (
            "plans",
            "decisions",
            "trust_events",
            "social_events",
            "market_events",
            "background_quote_records",
            "daily",
            "final_snapshot",
        )
    }


def _cell(bundle):
    spec = validate_bundle(bundle)
    family = build_topologies(
        spec, bundle["network_profile"], bundle["topology_protocol"], baseline_only=True
    )
    mechanism = Mechanism(
        cross_community_messages=False, source_channel="messages_only", minimum_peer_access=True
    )

    def fresh():
        return SocietyWorld(
            spec, family, mechanism=mechanism.to_dict(), behaviour_model=bundle["behaviour_model"]
        )

    pooled = fresh()
    allocation = _accounts(pooled)
    dose = pooled.assignment["policy_k"]
    pooled.warmup()
    rows = []
    for zone in ("pooled", "source", "outside"):
        market = pooled if zone == "pooled" else fresh()
        if zone != "pooled":
            _restrict(market, zone)
            if market.initial != {a: pooled.initial[a] for a in allocation[zone]}:
                raise ValueError("partition changed initial resources")
            market.warmup()
        samples = []
        for k in (0, dose):
            result = market.branch(k)
            if zone == "pooled":
                verify_result(result)
            else:
                _check_segment(market, result)
            measures = {
                r["intraday"]["observation_day"]: r["intraday"]
                for r in result["daily"]
                if r["intraday"] and "fixed_task" in r["intraday"]
            }
            samples.append(
                {
                    "k": k,
                    "hashes": _fingerprint(result),
                    "probes": [
                        {
                            "day": day,
                            "cohort": m["cohort"],
                            "primary": m["replenished_unfilled_fraction"],
                            "fixed": m["fixed_task"]["replenished_unfilled_fraction"],
                        }
                        for day, m in measures.items()
                    ],
                }
            )
        rows.append(
            {
                "market": zone,
                "retail": len(market.traders),
                "background": len(market.initial) - len(market.traders),
                "initial_cash": sum(v["cash"] for v in market.initial.values()),
                "initial_inventory": sum(v["inventory"] for v in market.initial.values()),
                "warmup_sha256": market.warmup_hash,
                "samples": samples,
            }
        )
    shared, source, outside = rows
    for field in ("retail", "background", "initial_cash", "initial_inventory"):
        if shared[field] != source[field] + outside[field]:
            raise ValueError("partition changed resources")
    for sample in shared["samples"] + outside["samples"]:
        if [p["day"] for p in sample["probes"]] != list(spec.probe_days) or [
            p["cohort"] for p in sample["probes"]
        ] != [p["cohort"] for p in shared["samples"][0]["probes"]]:
            raise ValueError("partition changed the task cohort or times")
    clean, treated = outside["samples"]
    diffs = [k for k, v in clean["hashes"].items() if treated["hashes"][k] != v]
    return {
        "seed": spec.seed,
        "capacity": spec.background_capital_multiple,
        "markets": rows,
        "outside_differences": diffs,
    }


def isolation_check(bundle, plan):
    if canonical_hash(campaign_plan(bundle)) != canonical_hash(plan):
        raise ValueError("isolation requires the frozen development plan")
    groups = select_groups(plan, "development", retail=50, route="blocked", llm_count=0)
    source = canonical_hash(package_source_manifest())
    cells = [_cell(research_bundle(bundle, g)) for g in groups]
    if canonical_hash(package_source_manifest()) != source:
        raise ValueError("source changed during isolation audit")
    return {
        "scope": "development_rules_only_equal_resources_split_before_warmup",
        "formal_experiment": False,
        "real_requests": 0,
        "source_sha256": source,
        "plan_sha256": plan["plan_sha256"],
        "cells": cells,
        "paired_blocks": len(cells),
        "independent_seeds": len({g["seed"] for g in groups}),
        "engineering_passed": all(not r["outside_differences"] for r in cells),
    }
