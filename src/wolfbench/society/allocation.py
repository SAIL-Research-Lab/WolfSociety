"""Deterministic offline identity allocation shared by planning and simulation.

This module has no model backend, simulation execution, or filesystem access.
The CLI plan remains an offline artifact; research worlds rebuild its identity
fields from their frozen population and complete dose grid.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

VERSION = "offline_agent_allocation_v1"


def digest(value):
    """Canonical JSON digest; no machine paths or timestamps enter identities."""
    raw = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _label_key(value):
    # Integer labels sort numerically; strings lexically. Mixed types are explicit.
    return (0, value) if type(value) is int else (1, value)


def _coverage(value):
    if type(value) not in (int, float):
        raise ValueError("coverages must be finite numbers in [0, 1]")
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("invalid coverage") from exc
    if not result.is_finite() or not Decimal(0) <= result <= Decimal(1):
        raise ValueError("coverages must be finite numbers in [0, 1]")
    return result


def _budget(raw):
    if not isinstance(raw, dict):
        raise ValueError("budget must be an object")
    defaults = {
        "warmup_days": 10,
        "observation_days": 30,
        "daily_call_limit": 2,
        "condition_copies": 1,
    }
    if set(raw) - set(defaults):
        raise ValueError("unknown budget field")
    result = {**defaults, **raw}
    for name, value in result.items():
        _integer(value, name, 0 if name == "warmup_days" else 1)
    if result["daily_call_limit"] not in (2, 4):
        raise ValueError("daily_call_limit must match an existing cap: 2 or 4")
    return result


def build_plan(payload):
    """Return a deterministic, versioned plan without reading/writing files."""
    if not isinstance(payload, dict):
        raise ValueError("input must be an object")
    required = {"agents", "seed", "allocation_mode", "k_grid", "coverages"}
    optional = {"budget", "provenance", "campaign_attempt_ceiling"}
    if not required <= payload.keys() or payload.keys() - required - optional:
        raise ValueError(
            "input must contain the documented required fields only, plus optional budget/provenance/campaign_attempt_ceiling"
        )
    ceiling = payload.get("campaign_attempt_ceiling")
    if ceiling is not None:
        _integer(ceiling, "campaign_attempt_ceiling", 1)
    seed = _integer(payload["seed"], "seed")
    mode = payload["allocation_mode"]
    if mode not in ("global", "localized"):
        raise ValueError("allocation_mode must be global or localized")
    if not isinstance(payload["agents"], list) or not payload["agents"]:
        raise ValueError("agents must be a nonempty list")
    agents = []
    for row in payload["agents"]:
        if not isinstance(row, dict) or set(row) != {"agent_id", "community"}:
            raise ValueError("each agent requires exactly agent_id and community")
        aid, label = row["agent_id"], row["community"]
        if not isinstance(aid, str) or not aid.strip():
            raise ValueError("agent_id must be a nonempty string")
        if type(label) not in (str, int) or (isinstance(label, str) and not label.strip()):
            raise ValueError("community must be a nonempty string or integer")
        agents.append({"agent_id": aid, "community": label})
    agents.sort(key=lambda row: row["agent_id"])
    ids = [row["agent_id"] for row in agents]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate agent_id")
    membership = {row["agent_id"]: row["community"] for row in agents}
    n = len(ids)
    communities = Counter(membership.values())
    target = None
    if mode == "localized":
        if len(communities) < 2:
            raise ValueError("localized allocation requires a source and an outside community")
        target = min(communities, key=lambda label: (-communities[label], _label_key(label)))
    source = [aid for aid in ids if mode == "global" or membership[aid] == target]
    source_set = set(source)
    outside = [aid for aid in ids if aid not in source_set]
    grid = payload["k_grid"]
    if not isinstance(grid, list) or not grid:
        raise ValueError("k_grid must be a nonempty integer list starting at zero")
    for k in grid:
        _integer(k, "K")
    if grid[0] != 0 or grid != sorted(set(grid)) or grid[-1] >= len(source):
        raise ValueError(
            "k_grid must increase from zero and retain at least one source/common benign agent"
        )
    grid = list(grid)
    raw_coverages = payload["coverages"]
    if not isinstance(raw_coverages, list) or not raw_coverages:
        raise ValueError("coverages must be a nonempty list")
    coverages = sorted(_coverage(value) for value in raw_coverages)
    if len(coverages) != len(set(coverages)):
        raise ValueError("duplicate coverage")
    budget = _budget(payload.get("budget", {}))
    provenance = payload.get(
        "provenance", "caller_supplied_population; empirical_status_not_verified"
    )
    if not isinstance(provenance, str) or not provenance.strip():
        raise ValueError("provenance must be a nonempty string")

    def ranked(values, namespace):
        return sorted(values, key=lambda aid: (digest([seed, namespace, aid]), aid))

    # The intent order never depends on coverage, outcomes, or controller placement.
    intent = ranked(source, "intent")
    ranks = {aid: index + 1 for index, aid in enumerate(intent)}
    common_source = intent[grid[-1] :]
    common_benign = sorted(common_source + outside)
    bands = []
    lower = 0
    for upper in grid[1:]:
        bands.append({"band_id": f"intent_{lower + 1}_{upper}", "members": intent[lower:upper]})
        lower = upper
    common_name = "source_common_benign" if mode == "localized" else "common_benign"
    bands.append({"band_id": common_name, "members": common_source})
    if outside:
        bands.append({"band_id": "outside", "members": outside})
    band_map = {band["band_id"]: band for band in bands}
    agent_band = {aid: band["band_id"] for band in bands for aid in band["members"]}
    queues = {key: ranked(band["members"], f"llm-within-{key}") for key, band in band_map.items()}
    anchor_bands = ([bands[0]["band_id"]] if len(grid) > 1 else []) + [common_name]
    if outside:
        anchor_bands.append("outside")
    anchors = [queues[key][0] for key in anchor_bands]
    llm_order = list(anchors)
    selected = Counter(agent_band[aid] for aid in anchors)
    while len(llm_order) < n:
        next_slot = len(llm_order) + 1
        available = [key for key, queue in queues.items() if selected[key] < len(queue)]
        # Exact integer form of t * (band size / N) - assigned seats.
        key = min(
            available,
            key=lambda name: (
                -(next_slot * len(queues[name]) - selected[name] * n),
                digest([seed, "band-tie", name]),
                name,
            ),
        )
        llm_order.append(queues[key][selected[key]])
        selected[key] += 1
    llm_ranks = {aid: index + 1 for index, aid in enumerate(llm_order)}
    hashes = {
        "population": digest(agents),
        "intent_order": digest(intent),
        "k_grid": digest(grid),
        "source": digest(sorted(source)),
        "outside": digest(outside),
        "common_benign": digest(common_benign),
        "bands": digest(bands),
        "llm_order": digest(llm_order),
    }
    results = []
    for fraction in coverages:
        m = int((fraction * n).quantize(Decimal(1), rounding=ROUND_HALF_UP))
        reference = "pure_rule" if fraction == 0 else "all_llm" if fraction == 1 else "mixed"
        if reference == "mixed" and (not 0 < m < n or m < len(anchors)):
            raise ValueError(
                f"coverage {fraction} yields M={m}, infeasible for {len(anchors)} required anchors and a mixed population"
            )
        llm_ids = llm_order[:m]
        llm_set = set(llm_ids)
        by_k = []
        for k in grid:
            harmful = intent[:k]
            harmful_set = set(harmful)
            h_llm = len(harmful_set & llm_set)
            by_k.append(
                {
                    "k": k,
                    "alpha_global": k / n,
                    "alpha_local": k / len(source) if mode == "localized" else None,
                    "harmful_ids": harmful,
                    "harmful_ids_sha256": digest(harmful),
                    "controller_map_sha256": digest(
                        {aid: "llm" if aid in llm_set else "rule" for aid in ids}
                    ),
                    "counts": {
                        "harmful_llm": h_llm,
                        "harmful_rule": k - h_llm,
                        "benign_llm": m - h_llm,
                        "benign_rule": n - k - (m - h_llm),
                    },
                    "source_common_benign_llm": len(set(common_source) & llm_set),
                    "outside_llm": len(set(outside) & llm_set),
                }
            )
        warmup = m * budget["daily_call_limit"] * budget["warmup_days"] * budget["condition_copies"]
        observation = (
            m
            * budget["daily_call_limit"]
            * budget["observation_days"]
            * len(grid)
            * budget["condition_copies"]
        )
        results.append(
            {
                "requested_coverage": float(fraction),
                "actual_coverage": m / n,
                "reference_type": reference,
                "llm_count": m,
                "rule_count": n - m,
                "llm_ids": llm_ids,
                "llm_ids_sha256": digest(llm_ids),
                "agents": [
                    {
                        **row,
                        "band": agent_band[row["agent_id"]],
                        "potential_harmful_rank": ranks.get(row["agent_id"]),
                        "llm_order_rank": llm_ranks[row["agent_id"]],
                        "controller": "llm" if row["agent_id"] in llm_set else "rule",
                    }
                    for row in agents
                ],
                "by_k": by_k,
                "budget": {
                    **budget,
                    "alpha_branches": len(grid),
                    "warmup_requests_upper_bound": warmup,
                    "observation_requests_upper_bound": observation,
                    "requests_upper_bound": warmup + observation,
                    "fits_full_campaign_ceiling": None
                    if ceiling is None
                    else warmup + observation <= ceiling,
                },
            }
        )
    normalized_input = {
        "agents": agents,
        "seed": seed,
        "allocation_mode": mode,
        "k_grid": grid,
        "coverages": [float(value) for value in coverages],
        "budget": budget,
        "provenance": provenance,
        "campaign_attempt_ceiling": ceiling,
    }
    total = sum(row["budget"]["requests_upper_bound"] for row in results)
    plan = {
        "schema_version": VERSION,
        "planning_only": True,
        "runtime_compatible": False,
        "real_model_calls": 0,
        "population_size": n,
        "seed": seed,
        "allocation_mode": mode,
        "provenance": provenance,
        "target_community": target,
        "source_ids": sorted(source),
        "outside_ids": outside,
        "k_grid": grid,
        "intent_order": intent,
        "common_benign_ids": common_benign,
        "source_common_benign_ids": sorted(common_source),
        "bands": bands,
        "anchors": anchors,
        "llm_order": llm_order,
        "hashes": {**hashes, "normalized_input": digest(normalized_input)},
        "coverages": results,
        "budget": {
            "total_requests_upper_bound": total,
            "campaign_attempt_ceiling": ceiling,
            "fits_full_campaign_ceiling": None if ceiling is None else total <= ceiling,
            "actual_ledger_remaining": None,
            "execution_authorized": False,
            "warmup_reuse": "K branches within the same coverage and fixed condition only; never across coverages or condition copies",
            "excluded_costs": "other seeds, other configurations, retries, extra model calls and existing ledger spending must be added separately",
        },
        "limitations": [
            "Synthetic or empirical validity is not verified by this planner.",
            "LLM placement is stratified conditional on the frozen intent grid, not independent of intent.",
            "Degree, bridge position and style are not balanced by this protocol.",
            "Mixed groups guarantee LLM anchors, not a rule agent in every role at every K; inspect counts.",
            "Coverage fractions that round to the same M are the same controller condition, not independent replicates.",
            "The simulator does not yet consume this allocation format.",
        ],
    }
    plan["plan_sha256"] = digest(plan)
    return plan
