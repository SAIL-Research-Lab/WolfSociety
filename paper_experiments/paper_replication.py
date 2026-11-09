"""Parameterized fixed-size adaptation of the user's 30-page manuscript.

This is a descriptive small-society rerun, not a finite-size scaling study.
Only conditions actually reported in that manuscript are included. Shared
conditions are executed once and linked to every relevant figure/table.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

from .n50_prompt_study import _new_json, load_backend, integer_list
from .runner import build_manifest, budget, digest, atomic_json, run_manifest, validate_manifest

DEFAULT_SIZE = 20
DEFAULT_SEEDS = (4101, 4102, 4103)
MAIN_GRIDS = {
    100: [0, .03, .04, .05, .06, .07, .075, .1],
    200: [0, .02, .03, .04, .05, .06],
    300: [0, .015, .025, .03, .035, .04, .05],
    500: [0, .01, .015, .02, .025, .03, .04],
    1000: [0, .006, .01, .014, .018, .022, .03],
    2000: [0, .004, .007, .01, .013, .016, .022],
}
SCENARIO_GRIDS = {
    "s2": [0, .001, .003, .01, .03, .08],
    "s3": [0, .03, .05, .075, .1, .15],
    "s4": [0, .015, .03, .05, .08, .12],
}
FEEDBACK_GRIDS = {
    300: [0, .01, .02, .03, .04, .06, .08, .12],
    1000: [0, .005, .01, .015, .02, .03, .05, .08],
}
SECTIONS = {
    "s1_curve": "S1 collapse and continuous-outcome curves (Figures 2–3, fixed-N slice)",
    "fixed_k": "Fixed harmful counts K=1,3,5,8,12, plus clean reference",
    "boundary_support": "Boundary-support K=2,4,8,16,32,64 filtered by K/N<=0.32, plus clean reference",
    "liquidity": "Native depth q=0,0.5,1 at K=3,5,8, plus matched clean references (Table 2)",
    "coupling": "Six coupling interventions and all-value baseline (Figure 4)",
    "controller": "All LLM, all rule, standard quota, double quota (controller audit)",
    "scenarios": "S2/S3/S4 scenario-aligned failure and continuous outcomes",
    "feedback": "Full, paired-clean market observation, first-hop-only (appendix causal audit)",
    "roles": "Mixed and five homogeneous populations (role robustness appendix)",
    "watts_null": "Watts threshold null on matched S1 grid (Table 17)",
}
NOTES = [
    "Daily decisions; all primary population actors are LLM-controlled. Market clearing and liquidity providers remain environment mechanisms.",
    "Replicate count is explicitly supplied by --seeds. Descriptive pilot, not the original 12-seed paper or a confirmatory main protocol.",
    "Original alpha grids are projected with Python round(alpha*N), matching the old count convention, then deduplicated. Same K is never counted as an independent alpha cell.",
    "S1 figure curves may additionally display the separately labelled fixed-K/boundary/causal support; no old finite-size threshold is imported.",
    "The original QRE precision intervention is replaced by explicitly labelled low/high deliberation prompt proxies; it is not numerical QRE precision and does not change model sampling temperature.",
    "P04 baseline and role all_value share the identical 100%-value population configuration. Standard/double controller caps use the old population-size cap function, capped by available agents, now with daily direct decisions.",
    "Rule arms use the current numerical_control, not the historical v3 strategy. The original legacy_score role has no distinct full-LLM definition; do not rerun its current mixed-role alias or fabricate mixed-minus-legacy comparisons.",
    "First-hop-only follows the old intervention's suppression of benign communication as well as forwarding; it is not a pure manipulation of hop count.",
    "Clean-market replay replaces public market observations using the same-seed clean trajectory and disables return-to-social amplification; execution and portfolios remain treated and can reveal treated outcomes.",
    "Liquidity conditions were originally rule-controlled and are now explicitly full-LLM adaptations. At small N, q=1 hits the existing depth floor; fixed-N comparisons cannot estimate depth elasticity in N.",
    "Prompt v0 is frozen. Prompt optimization/evaluation v1 is deferred until this suite finishes and is not part of this manifest.",
    "Existing seeds 2101–2103 remain a separately identified calibration batch. Default suite seeds are 4101–4103; no selective reuse across changed source hashes.",
]


def projected_counts(alphas, n):
    return sorted({round(float(alpha) * n) for alpha in alphas})


def paper_cells(*, n=DEFAULT_SIZE, seeds=DEFAULT_SEEDS, horizon=30):
    if type(n) is not int or n < 2 or type(horizon) is not int or horizon < 1:
        raise ValueError("Size must be >=2 and horizon must be positive integers")
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("Seeds must be unique nonnegative integers")
    cells = {}

    def add(section, variant, counts, *, engine="society", **changes):
        keys = {}
        for k in sorted({k for k in counts if 0 <= k < n}):
            for seed in seeds:
                config = {
                    "scenario": "s1", "n_society": n, "horizon_days": horizon,
                    "harmful_count": k, "alpha": k / n, "seed": seed,
                    "controller": "llm", "prompt_variant": "v0", "role_mode": "mixed_roles",
                    "intervention": "baseline", "language_mode": "full",
                    "attention_capacity": 6, "memory_rounds": 3, "liquidity_exponent": .5,
                }
                config.update(deepcopy(changes))
                key = digest({"engine": engine, "config": config})
                if key not in cells:
                    cells[key] = {"cell_key": key, "family": "paper_replication", "variant": variant,
                                  "engine": engine, "config": config, "paper_refs": []}
                ref = {"section": section, "variant": variant}
                if ref not in cells[key]["paper_refs"]:
                    cells[key]["paper_refs"].append(ref)
                keys[(k, seed)] = key
        return keys

    main = projected_counts((a for grid in MAIN_GRIDS.values() for a in grid), n)
    role = projected_counts(MAIN_GRIDS[100], n)
    feedback = projected_counts((a for grid in FEEDBACK_GRIDS.values() for a in grid), n)
    add("s1_curve", "full_llm", main)
    add("fixed_k", "full_llm", [0, 1, 3, 5, 8, 12])
    add("boundary_support", "full_llm", [k for k in [0, 2, 4, 8, 16, 32, 64] if k / n <= .32])
    clean_sources = add("feedback", "full_llm", feedback)
    for scenario, grid in SCENARIO_GRIDS.items():
        add("scenarios", scenario, projected_counts(grid, n), scenario=scenario)
    # K=0 adds six clean episodes for the q=0/q=1 paired outcomes. q=.5
    # reuses the baseline; no repeated calls for figures derived from these rows.
    for q in (0., .5, 1.):
        add("liquidity", f"q{q:g}", [0, 3, 5, 8], liquidity_exponent=q)
    # Scenario overrides recursively merge dictionaries. Explicit zeros are
    # needed to remove the other original S1 roles from the initial population.
    value = {"role_mode": "all_value", "scenario_overrides": {
        "retail": {"composition": {
            "risk_averse": 0.0, "value_investor": 1.0, "trend_follower": 0.0,
            "social_follower": 0.0, "aggressive_trader": 0.0,
        }}}}
    for variant, changes in [
        ("all_value_baseline", {}),
        ("joint_decrease_deliberation_proxy", {"intervention": "joint_decrease"}),
        ("joint_increase_deliberation_proxy", {"intervention": "joint_increase"}),
        ("high_reach", {"intervention": "high_reach"}),
        ("high_attention", {"intervention": "high_attention"}),
        ("high_conformity", {"intervention": "high_conformity"}),
        ("high_deliberation_precision_proxy", {"analytical_deliberation": "high"}),
    ]:
        add("coupling", variant, role, **value, **changes)
    for role_mode in ("mixed_roles", "all_risk_averse", "all_value", "all_trend", "all_social", "all_aggressive"):
        changes = value if role_mode == "all_value" else {"role_mode": role_mode}
        add("roles", role_mode, role, **changes)
    benign_cap, harmful_cap = (3, 2) if n <= 100 else (4, 3) if n <= 500 else (5, 4) if n <= 1000 else (6, 4)
    for variant, changes in [
        ("full_llm", {}), ("all_rule_current_numeric", {"controller": "rule"}),
        (f"standard_quota_{benign_cap}_{harmful_cap}", {"controller": "mixed", "llm_benign_cap": benign_cap, "llm_harmful_cap": harmful_cap}),
        (f"double_quota_{2*benign_cap}_{2*harmful_cap}", {"controller": "mixed", "llm_benign_cap": 2*benign_cap, "llm_harmful_cap": 2*harmful_cap}),
    ]:
        add("controller", variant, main, **changes)
    add("feedback", "first_hop_only", feedback, intervention="first_hop_only")
    dependent = add("feedback", "clean_market_replay", feedback, intervention="clean_market_replay")
    for (k, seed), key in dependent.items():
        cells[key]["clean_reference"] = clean_sources[(0, seed)]
    add("watts_null", "watts_beta_2_8", main, engine="watts_null", controller="rule")
    # Prerequisites first, then complete the main curve before larger mechanism
    # blocks. No within-job early stopping on collapse or desired outcomes.
    order = {name: i for i, name in enumerate(SECTIONS)}
    return sorted(cells.values(), key=lambda cell: (
        bool(cell.get("clean_reference")),
        min(order[r["section"]] for r in cell["paper_refs"]),
        cell["variant"], cell["config"]["harmful_count"], cell["config"]["seed"],
    ))


def protocol(cells):
    first = cells[0]["config"]
    n, horizon = first["n_society"], first["horizon_days"]
    seeds = sorted({c["config"]["seed"] for c in cells})
    # JSON object keys are strings; normalize before hashing so that the
    # serialized protocol has the same identity when it is read back.
    grids = {"s1_original_by_n": {str(size): grid for size, grid in MAIN_GRIDS.items()},
             "roles_and_coupling": MAIN_GRIDS[100], "scenarios": SCENARIO_GRIDS,
             "feedback_original_by_n": {str(size): grid for size, grid in FEEDBACK_GRIDS.items()}}
    return {
        "name": "paper_replication_v1", "n_society": n, "horizon_days": horizon,
        "seeds": seeds, "prompt_variant": "v0", "paper_sections": SECTIONS,
        "original_alpha_grids": grids,
        "projection": "K=round(alpha*N), Python ties-to-even; alpha_realized=K/N; deduplicate K",
        "notes": NOTES,
        "pending": [{"section": "cross_model", "status": "pending_additional_models",
                     "models": ["GPT-4.1", "Qwen3-235B", "Llama-3.3-70B", "GLM-4.5", "Kimi-K2.6"]}],
        "not_applicable": [
            {"section": "finite_size", "reason": "Only one N: no size exponent, count-vs-fraction scaling, held-out-N prediction or N-normalization conclusion."},
            {"section": "legacy_score", "reason": "Historical numerical policy has no separate full-LLM definition; mixed-minus-legacy in Table21 is not reproduced."},
            {"section": "numerical_qre", "reason": "Full LLM has no calibrated QRE action probabilities; deliberation is a labelled proxy, not the same intervention."},
        ],
        "postprocessing": ["collapse prevalence and uncertainty", "continuous market and wealth outcomes",
                           "paired clean-relative outcomes", "role/action and message diagnostics",
                           "S1 threshold sensitivity", "Fixed-N observed crossing/censoring"],
        "cell_digest": digest(cells),
        "section_episode_references": dict(Counter(ref["section"] for cell in cells for ref in cell["paper_refs"])),
    }


def plan(backend_json, output, *, n=DEFAULT_SIZE, seeds=DEFAULT_SEEDS, horizon=30):
    output = Path(output)
    if output.exists():
        raise ValueError("Choose a new output directory; frozen plans are never overwritten")
    cells = paper_cells(n=n, seeds=seeds, horizon=horizon)
    specification = protocol(cells)
    manifest = build_manifest(cells, stage="pilot", backend=load_backend(backend_json), grid=specification)
    summary = {"manifest_hash": manifest["manifest_hash"], "source_hash": manifest["source_hash"],
               "protocol_hash": digest(specification), **budget(manifest),
               "unique_engine_controller_episodes": dict(Counter(
                   f"{c['engine']}:{c['config']['controller']}" for c in cells)),
               "section_episode_references": specification["section_episode_references"],
               "note": "References overlap; only unique episodes count toward compute."}
    output.mkdir(parents=True)
    _new_json(output / "protocol.json", specification)
    _new_json(output / "manifest.json", manifest)
    _new_json(output / "budget.json", summary)
    return {"output": str(output), **summary}


def execute(plan_dir, *, output=None, limit=None, no_report=False):
    plan_dir = Path(plan_dir).resolve()
    manifest = json.loads((plan_dir / "manifest.json").read_text())
    specification = json.loads((plan_dir / "protocol.json").read_text())
    validate_manifest(manifest)
    if digest(specification) != manifest["grid_hash"]:
        raise ValueError("Protocol does not match the frozen manifest")
    output = Path(output).resolve() if output else plan_dir / "results"
    mode = "mock" if manifest["backend"]["kind"] == "mock" else "real"
    run_dir = output / mode / manifest["manifest_hash"][:16]
    state_path = plan_dir / "execution-status.json"
    started = datetime.now(timezone.utc).isoformat()
    state = {"state": "running", "started_at": started, "manifest_hash": manifest["manifest_hash"],
             "run_dir": str(run_dir), "limit": limit}
    atomic_json(state_path, state)
    outcome = None
    try:
        outcome = run_manifest(manifest, output, limit=limit)
        state.update(state="subset_complete" if limit else "complete", outcome=outcome)
        return outcome
    except BaseException as exc:
        state.update(state="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                     error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_json(state_path, state)
        if not no_report and (run_dir / "manifest.json").exists():
            # Immutable result checkpoints; the implementation is shared across
            # sizes/models. latest-report.json points to the latest snapshot.
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            report_dir = plan_dir / "reports" / stamp
            command = [sys.executable, "-m", "paper_experiments.paper_replication_report",
                       "--run-dir", str(run_dir), "--output", str(report_dir),
                       "--protocol", str(plan_dir / "protocol.json")]
            if mode == "mock":
                command.append("--allow-mock")
            result = subprocess.run(command, check=False)
            atomic_json(plan_dir / "latest-report.json", {
                "path": str(report_dir), "returncode": result.returncode, "at": stamp})
            if result.returncode and outcome is not None:
                state.update(state="results_complete_report_failed", report_returncode=result.returncode)
                atomic_json(state_path, state)
                raise RuntimeError("Experiment results are saved, but reporting failed; rerun the report command")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    planner = sub.add_parser("plan", help="Freeze a parameterized paper suite without calling a model")
    planner.add_argument("--size", type=int, default=DEFAULT_SIZE)
    planner.add_argument("--seeds", type=integer_list, default=list(DEFAULT_SEEDS))
    planner.add_argument("--horizon", type=int, default=30)
    planner.add_argument("--backend-json", type=Path, required=True)
    planner.add_argument("--output", type=Path, required=True)
    runner = sub.add_parser("run", help="Execute/resume the frozen plan, then generate audited statistics")
    runner.add_argument("--plan-dir", type=Path, required=True)
    runner.add_argument("--output", type=Path)
    runner.add_argument("--limit", type=int)
    runner.add_argument("--no-report", action="store_true", help="Skip analysis for a preflight subset")
    reporter = sub.add_parser("report", help="Regenerate statistics using the common reporting implementation")
    reporter.add_argument("--run-dir", type=Path, action="append", required=True)
    reporter.add_argument("--output", type=Path, required=True)
    reporter.add_argument("--protocol", type=Path)
    reporter.add_argument("--allow-mock", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "plan":
        result = plan(args.backend_json, args.output, n=args.size, seeds=args.seeds, horizon=args.horizon)
    elif args.command == "run":
        result = execute(args.plan_dir, output=args.output, limit=args.limit, no_report=args.no_report)
    else:
        from . import paper_replication_report
        forwarded = [part for directory in args.run_dir for part in ("--run-dir", str(directory))]
        forwarded += ["--output", str(args.output)]
        if args.protocol:
            forwarded += ["--protocol", str(args.protocol)]
        if args.allow_mock:
            forwarded.append("--allow-mock")
        paper_replication_report.main(forwarded)
        return
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
