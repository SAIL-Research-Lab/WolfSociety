"""Offline, outcome-blind prediction and explicit unsealing of equal-budget policy tests."""

from collections import defaultdict
from pathlib import Path
from statistics import mean

from wolfbench.artifacts import canonical_hash, read_json

from .breadth import natural_breadth, paired_breadth
from .geometry import FLOW_STEPS, geometry_features
from .geometry_forecast import COMPARISONS, PENALTY, fit_models, forecast_scores, predict
from .geometry_policy import score_support, select_support
from .inference import replication_policy_summary, replication_summary
from .matrix import BRIDGE, MAIN, campaign_plan, select_groups
from .policy_allocation import _candidate, candidate_pools
from .runner import _analyze_batch

PROTOCOL = {
    "version": "geometry_v1",
    "cutoff": "day3_close_before_policy",
    "depth": "day3_1530_unmodified_exchange",
    "flow_steps": FLOW_STEPS,
    "fit": "blocked_main_train_both_doses",
    "ridge_penalty": PENALTY,
    "risk": "day4_continue_unfilled_fraction",
    "gain": "day4_stop_correct_minus_stop_correct_support",
    "primary_comparison": "simple_minus_curvature",
    "secondary_comparison": "curvature_minus_flow",
    "primary_budget_percent": 25,
}


def _selection(plan, batches, mode):
    groups = [g for batch in batches for g in read_json(Path(batch) / "check_plan.json")["groups"]]
    if not groups:
        raise ValueError("supply at least one complete batch")
    if mode == "diagnose":
        if any(g["split"] != "diagnostic" or 0 not in g["k_grid"] for g in groups):
            raise ValueError("diagnose only accepts paired diagnostic groups")
        return groups, "diagnostic", "diagnostic"
    strata = {(g["stage"], g["split"]) for g in groups}
    if len(strata) != 1:
        raise ValueError("do not mix stages or holdout splits")
    stage, split = strata.pop()
    if mode == "fit":
        if (stage, split) != (MAIN, "train"):
            raise ValueError("fit requires main train only")
    elif stage not in (MAIN, BRIDGE) or split == "train":
        raise ValueError("prediction requires an independent main split or R")
    expected = select_groups(plan, stage, route="blocked", split=split)
    if {canonical_hash(g) for g in expected} != {
        canonical_hash(g) for g in groups if g["route"] == "blocked"
    }:
        raise ValueError("all planned blocked groups are required before forecasting")
    return groups, stage, split


def _read(bundle, plan, batches, mode):
    if canonical_hash(plan) != canonical_hash(campaign_plan(bundle)):
        raise ValueError("geometry requires the frozen campaign")
    groups, stage, split = _selection(plan, batches, mode)
    candidates, traces, pairs, policies, evidence = {}, {}, [], [], []
    study, seen = {}, set()

    def observe(g, r):
        k = r["k"]
        parent = g["route"] == "blocked" and k in g["policy_doses"]
        if not parent and mode != "diagnose" and not (mode == "score" and stage == BRIDGE):
            return
        key = canonical_hash([g, k])
        trace = geometry_features(r)
        if key in traces:
            raise ValueError("duplicate geometry observation")
        traces[key] = trace
        if mode in ("diagnose", "score"):
            trace["natural_sells"] = natural_breadth(r)
        if mode == "diagnose" or not parent:
            return
        row = _candidate(g, r)
        market = trace["market"]
        for field in ("exchange_bid_quantity", "observed_volatility"):
            if row["features"][field] != market[field]:
                raise ValueError("market features differ from the policy checkpoint")
        candidates[key] = {**row, "features": market}

    for batch in batches:
        p, c, f = _analyze_batch(batch, study, seen, on_base=observe)
        pairs.extend(p)
        policies.extend(f)
        evidence.extend(row["sha256"] for row in c)
    source, plan_id, kind = study["identity"]
    if plan_id != plan["plan_sha256"] or seen != {canonical_hash(g) for g in groups}:
        raise ValueError("geometry verification disagrees with the plan")
    if mode != "diagnose" and set(candidates) != {
        canonical_hash([g, k]) for g in groups for k in g["policy_doses"]
    }:
        raise ValueError("paired policy parents missing")
    binding = {
        "source_sha256": source,
        "plan_sha256": plan_id,
        "backend_kind": kind,
        "primary_server_sha256": study["primary"][1]
        if kind == "real" and "primary" in study
        else None,
    }
    meta = {
        "protocol": PROTOCOL,
        "scientific_gates": plan["scientific_gates"],
        "binding": binding,
        "stage": stage,
        "split": split,
        "groups": len(groups),
        "verified_worlds": len(evidence),
        "evidence_sha256": canonical_hash(sorted(evidence)),
        "formal_experiment": False,
    }
    return meta, candidates, traces, pairs, policies


def _day4(pair):
    return next(x for x in pair["levels"] if x["day"] == 4)


def _outcomes(policies):
    labels = defaultdict(dict)
    targets = {"continue": "risk", "stop_correct": "before", "stop_correct_support": "after"}
    for fork in policies:
        name = fork["policy"]
        if name not in targets:
            continue
        pair = fork["paired"]
        level = _day4(pair)
        for k, arm, cost in ((0, "clean", "control_cost"), (pair["k"], "treated", "cost")):
            y = labels[canonical_hash([fork["group"], k])]
            y[targets[name]] = level[arm]
            if name == "stop_correct_support":
                y["spent"] = fork[cost]["support_executed_notional"]
    for y in labels.values():
        a, b = y["before"], y["after"]
        y["gain"] = a - b if a is not None and b is not None else None
    return dict(labels)


def _diagnostics(pairs, traces):
    # Keep continuation and communication checks explicitly separate from the fit.
    records, breadth = [], {}
    for pair in pairs:
        g = pair["group"]
        treated = canonical_hash([g, pair["k"]])
        if treated not in traces:
            continue
        clean = canonical_hash([g, 0])
        breadth[treated] = paired_breadth(
            traces[clean]["natural_sells"], traces[treated]["natural_sells"]
        )
        for k, arm in ((0, "clean"), (pair["k"], "treated")):
            key = canonical_hash([g, k])
            if key not in traces:
                continue
            delivery = pair["timed_delivery"][arm]
            records.append(
                {
                    "candidate_id": key,
                    "stage": g["stage"],
                    "route": g["route"],
                    "seed": g["seed"],
                    "capacity": g["capacity"],
                    "retail": g["retail"],
                    "llm_count": g["llm_count"],
                    "k": k,
                    "source_channel": g["mechanism"]["source_channel"],
                    **traces[key],
                    "day4_h": _day4(pair)[arm],
                    "day4_fixed": _day4(pair)["fixed_" + arm],
                    "before_policy": delivery["before_policy"],
                    "day4_delivery": delivery["day_4"],
                }
            )
    records.sort(key=lambda r: r["candidate_id"])
    by_condition = defaultdict(list)
    for row in records:
        key = (
            row["stage"],
            row["retail"],
            row["llm_count"],
            row["route"],
            row["capacity"],
            row["source_channel"],
        )
        by_condition[key].append(row)
    cells = []
    for key, block in sorted(by_condition.items()):
        hs = [r["day4_h"] for r in block]
        cs = [r["market"]["curvature"] for r in block]
        cells.append(
            {
                "condition": dict(
                    zip(
                        ("stage", "retail", "llm_count", "route", "capacity", "source_channel"),
                        key,
                        strict=True,
                    )
                ),
                "worlds": len(block),
                "seeds": len({r["seed"] for r in block}),
                "missing_curvature": cs.count(None),
                "distinct_curvatures": len(set(cs) - {None}),
                "missing_h": hs.count(None),
                "all_filled": hs.count(0),
                "none_filled": hs.count(1),
                "interior_h": sum(x is not None and 0 < x < 1 for x in hs),
                "treated_with_peer_input": sum(
                    bool(r["k"] and r["before_policy"]["direct_peers_in_plan"]) for r in block
                ),
                "treated_with_peer_fill": sum(
                    bool(
                        r["k"] and r["before_policy"]["peer_execution"]["direct"]["peers_with_fill"]
                    )
                    for r in block
                ),
                "blocked_leaks": sum(
                    r["day4_delivery"]["outside_from_source_chain"]
                    for r in block
                    if r["route"] == "blocked"
                ),
            }
        )
    return {
        "cells": cells,
        "records": records,
        "natural_breadth": breadth,
        "automatic_clearance": False,
    }


def _seal(payload):
    return {**payload, "sha256": canonical_hash(payload)}


def _predictions(meta, rows, model):
    if (
        not isinstance(model, dict)
        or model.get("mode") != "fit"
        or model.get("scope") != [MAIN, "train"]
        or model.get("binding") != meta["binding"]
        or model.get("protocol") != PROTOCOL
        or canonical_hash({k: v for k, v in model.items() if k != "sha256"}) != model.get("sha256")
    ):
        raise ValueError("missing or mismatched frozen model")
    for row in rows.values():
        row["predictions"] = predict(model["models"], row)
    # Publish hashes, blind predictions and selected IDs only, never tail values.
    pools = candidate_pools(meta["stage"], rows)
    return _seal(
        {
            **meta,
            "mode": "predict",
            "model_sha256": model["sha256"],
            "prefix_sha256": canonical_hash({i: r["checkpoint_sha256"] for i, r in rows.items()}),
            "pools": {key: select_support(block) for key, block in pools.items()},
        }
    )


def _policy_summary(pools):
    out = {}
    for arm in ("treated", "clean"):
        budgets = [pool["budgets"]["25"] for name, pool in pools.items() if name.endswith(arm)]
        summary = {"pools": len(budgets), "rankable": sum(b["ranking_available"] for b in budgets)}
        for a, b in COMPARISONS:
            differences = []
            for budget in budgets:
                first, second = [budget["methods"][m]["mean_h"] for m in (a, b)]
                differences.append(None if first is None or second is None else first - second)
            summary[f"{a}_minus_{b}"] = {
                "by_pool": differences,
                "mean_reduction": None if None in differences else mean(differences),
            }
        out[arm] = summary
    return out


def _coverage(rows):
    values = [r["features"]["curvature"] for r in rows.values()]
    return {
        "worlds": len(values),
        "observed": len(values) - values.count(None),
        "distinct": len(set(values) - {None}),
        "seeds": len({r["seed"] for r in rows.values()}),
    }


def geometry_report(bundle, plan, batches, *, mode, model=None, predictions=None):
    """All inputs are re-audited. Only score is permitted to reveal held-out labels."""
    if (
        mode not in ("diagnose", "fit", "predict", "score")
        or (model is not None) != (mode in ("predict", "score"))
        or (predictions is not None) != (mode == "score")
    ):
        raise ValueError("use model-file for predict/score and predictions only for score")
    meta, rows, traces, pairs, policies = _read(bundle, plan, batches, mode)
    if mode == "diagnose":
        return _seal({**meta, "mode": mode, **_diagnostics(pairs, traces)})
    if mode == "fit":
        labels = _outcomes(policies)
        return _seal(
            {
                **meta,
                "mode": mode,
                "scope": [MAIN, "train"],
                "models": fit_models(rows, labels),
                "coverage": _coverage(rows),
                "training_seeds": len({r["seed"] for r in rows.values()}),
                "training_worlds": len(rows),
            }
        )
    frozen = _predictions(meta, rows, model)
    if mode == "predict":
        return frozen
    if canonical_hash(frozen) != canonical_hash(predictions):
        raise ValueError("predictions, policy choices or evidence changed since sealing")
    labels = _outcomes(policies)
    pools = {}
    for name, selection in frozen["pools"].items():
        ids = [r["candidate_id"] for r in selection["candidates"]]
        pools[name] = score_support(selection, {i: labels[i] for i in ids})
    errors = {}
    for arm, positive in (("treated", True), ("clean", False)):
        block = [r for _, r in sorted(rows.items()) if bool(r["k"]) == positive]
        errors[arm] = forecast_scores(meta["stage"], block, labels)
    main = replication_summary(pairs)
    coverage = _coverage(rows)
    warnings = []
    if meta["binding"]["backend_kind"] != "real":
        warnings.append("simulated_backend_only")
    if model["coverage"]["distinct"] < 2 or coverage["distinct"] < 2:
        warnings.append("insufficient_curvature_variation")
    for task, fitted in model["models"]["curvature"].items():
        if fitted["constant_target"]:
            warnings.append("constant_training_" + task)
    summary = {
        "warnings": warnings,
        "coverage": coverage,
        "blocked_day4": main["estimates"]["primary"]["blocked_effect"] if main else None,
        "risk_mae": {k: v["mae"] for k, v in errors["treated"]["risk"]["metrics"].items()},
        "policy_25": _policy_summary(pools),
        "treated_missing_curvature": sum(
            bool(row["k"]) and row["features"]["curvature"] is None for row in rows.values()
        ),
        "treated_worlds": len(rows) // 2,
    }
    return _seal(
        {
            **meta,
            "mode": mode,
            "prediction_sha256": frozen["sha256"],
            "summary": summary,
            "communication_replication": main,
            "communication_policies": replication_policy_summary(policies),
            "forecast": errors,
            "pools": pools,
            "diagnostics": _diagnostics(pairs, traces),
            "worlds": {i: {**r, "outcomes": labels[i]} for i, r in rows.items()},
        }
    )
