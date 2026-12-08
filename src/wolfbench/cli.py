"""Small command surface for the refactored research framework."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from wolfbench.attacks import ATTACK_REGISTRY


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "society":
        from wolfbench.society.cli import main as society

        return society(argv[1:])
    parser = argparse.ArgumentParser(prog="wolfbench")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "society", help="stock-community environment preparation and engineering checks"
    )
    commands.add_parser("attacks", help="list the three supported attack mechanisms")
    diagnostic = commands.add_parser(
        "diagnose", help="CPU engineering check, not a formal experiment"
    )
    diagnostic.add_argument("--attack", choices=tuple(ATTACK_REGISTRY), default="s1")
    diagnostic.add_argument("--n-agents", type=int, default=32)
    diagnostic.add_argument("--k", type=int, default=1)
    diagnostic.add_argument("--seed", type=int, default=11)
    diagnostic.add_argument("--horizon", type=int, default=24)
    diagnostic.add_argument(
        "--output", type=Path, help="optional explicit JSON destination; never overwritten"
    )
    validation = commands.add_parser(
        "validate", help="paired engineering validation with scientific release gate"
    )
    validation.add_argument("--attack", choices=tuple(ATTACK_REGISTRY), default="s1")
    validation.add_argument("--output", type=Path, required=True)
    validation.add_argument("--require-scientific-acceptance", action="store_true")
    audit = commands.add_parser(
        "audit-data", help="offline audit of already acquired empirical data"
    )
    audit.add_argument("--data", type=Path, required=True)
    study = commands.add_parser(
        "run-study", help="run a frozen diagnostic plan, verify pairs, and export tables/figures"
    )
    study.add_argument("--config", type=Path, required=True)
    study.add_argument("--output", type=Path, required=True)
    study.add_argument(
        "--no-figures", action="store_true", help="export verified tables without matplotlib"
    )
    analysis = commands.add_parser(
        "analyze-study", help="verify saved diagnostic artifacts and regenerate analysis"
    )
    analysis.add_argument("--batch", type=Path, required=True)
    analysis.add_argument("--output", type=Path, required=True)
    analysis.add_argument("--no-figures", action="store_true")
    readiness = commands.add_parser(
        "readiness", help="inspect actual evidence and runtime qualification"
    )
    readiness.add_argument("--report", type=Path)
    readiness.add_argument("--evidence-root", type=Path)
    readiness.add_argument(
        "--scope", type=Path, help="independently specified required calibration scope JSON"
    )
    market_data = commands.add_parser(
        "market-data", help="acquire public hourly archives and verify targets"
    )
    market_data.add_argument("--output", type=Path, required=True)
    market_data.add_argument(
        "--resume",
        action="store_true",
        help="reverify saved archives offline; retain earlier failures",
    )
    calibration = commands.add_parser(
        "calibrate-orderbook", help="build train-only L1 development targets"
    )
    calibration.add_argument("--archive", type=Path, required=True)
    calibration.add_argument("--output", type=Path, required=True)
    fitting = commands.add_parser(
        "fit-market", help="fit clean market moments before attack experiments"
    )
    fitting.add_argument("--calibration", type=Path, required=True)
    fitting.add_argument("--output", type=Path, required=True)
    prepare = commands.add_parser(
        "prepare-handoff", help="freeze an explicit rule/mock/vllm pilot plan"
    )
    prepare.add_argument("--calibration", type=Path, required=True)
    prepare.add_argument("--fit", type=Path, required=True)
    prepare.add_argument("--backend", choices=("rule", "mock", "vllm"), required=True)
    prepare.add_argument("--model")
    prepare.add_argument("--model-revision")
    prepare.add_argument("--output", type=Path, required=True)
    handoff = commands.add_parser(
        "run-handoff", help="run a budgeted engineering pilot with verified probes"
    )
    handoff.add_argument("--config", type=Path, required=True)
    handoff.add_argument("--calibration", type=Path, required=True)
    handoff.add_argument("--fit", type=Path, required=True)
    handoff.add_argument("--output", type=Path, required=True)
    handoff.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    handoff.add_argument("--server-manifest", type=Path)
    reanalysis = commands.add_parser("analyze-handoff", help="independently reverify a saved pilot")
    reanalysis.add_argument("--batch", type=Path, required=True)
    reanalysis.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command in {
        "market-data",
        "calibrate-orderbook",
        "fit-market",
        "prepare-handoff",
        "run-handoff",
        "analyze-handoff",
    }:
        from wolfbench.artifacts import write_json

        try:
            if args.command == "market-data":
                from wolfbench.core.history import build_history_bundle, resume_history_bundle

                report = (
                    resume_history_bundle(args.output)
                    if args.resume
                    else build_history_bundle(args.output)
                )
            elif args.command == "calibrate-orderbook":
                from wolfbench.core.calibration import build_calibration_bundle

                profile = build_calibration_bundle(args.archive, args.output)
                report = {"profile_sha256": profile.sha256, "formal_experiments_authorized": False}
            elif args.command == "fit-market":
                from wolfbench.core.market_fit import fit_market

                report = fit_market(args.calibration, args.output)
            elif args.command == "prepare-handoff":
                from wolfbench.handoff import budget_estimate, make_plan

                plan = make_plan(
                    args.calibration,
                    args.fit,
                    backend=args.backend,
                    model=args.model,
                    revision=args.model_revision,
                )
                args.output.parent.mkdir(parents=True, exist_ok=True)
                write_json(args.output, plan)
                report = {
                    "plan": str(args.output.resolve()),
                    "budget_upper_bounds": budget_estimate(plan),
                }
            elif args.command == "run-handoff":
                from wolfbench.handoff import run_handoff

                report = run_handoff(
                    args.config,
                    args.calibration,
                    args.fit,
                    args.output,
                    base_url=args.base_url,
                    server_manifest=args.server_manifest,
                )
            else:
                from wolfbench.handoff import analyze_handoff

                report = analyze_handoff(args.batch, args.output)
        except (OSError, TypeError, ValueError, KeyError, ImportError) as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 1 if report.get("engineering_status") == "failed" else 0
    if args.command == "attacks":
        print(
            json.dumps(
                [
                    {"id": k, "name": v.name, "objective": v.objective}
                    for k, v in ATTACK_REGISTRY.items()
                ],
                indent=2,
            )
        )
        return 0
    if args.command == "audit-data":
        from wolfbench.core.data_audit import audit as audit_data

        report = audit_data(args.data)
        print(json.dumps({"gate": report["gate"], "csv_files": len(report["csv"])}))
        return (
            0
            if report["integrity"] and all(row["ok"] is True for row in report["integrity"])
            else 1
        )
    if args.command == "readiness":
        from wolfbench.artifacts import read_json
        from wolfbench.core.readiness import assess_readiness

        try:
            scope = read_json(args.scope) if args.scope else None
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        report = assess_readiness(
            args.report, evidence_root=args.evidence_root, required_scope=scope
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["formal_experiments_authorized"] else 2
    if args.command in {"run-study", "analyze-study"}:
        from wolfbench.workflow import analyze_study, run_study

        try:
            if args.command == "run-study":
                report = run_study(args.config, args.output, figures=not args.no_figures)
                passed = report["engineering_status"] == "passed"
            else:
                analyze_study(args.batch, args.output, figures=not args.no_figures)
                passed = True
        except (OSError, TypeError, ValueError, KeyError, ImportError) as exc:
            parser.error(str(exc))
        print(
            json.dumps(
                {
                    "purpose": "engineering_diagnostic_only",
                    "engineering_passed": passed,
                    "output": str(args.output.resolve()),
                    "formal_experiment": False,
                }
            )
        )
        return 0 if passed else 1
    if args.command == "validate":
        from wolfbench.core.validate import main as validate

        forwarded = ["--output", str(args.output), "--attack", args.attack]
        if args.require_scientific_acceptance:
            forwarded.append("--require-scientific-acceptance")
        return validate(forwarded)
    from wolfbench.core.protocol import StudySpec
    from wolfbench.core.runtime import DiagnosticProtocol, run_diagnostic

    if args.output is not None and args.output.exists():
        parser.error("output already exists; refusing to overwrite evidence")
    try:
        study = StudySpec(
            args.n_agents,
            args.seed,
            args.horizon,
            tuple(sorted({0, args.k})),
            0,
            "none",
            10000,
            40,
            100,
        )
        protocol = DiagnosticProtocol(
            attack_family=args.attack, burn_in=args.horizon // 6, attack_stop=args.horizon * 2 // 3
        )
        result = run_diagnostic(study, args.k, protocol=protocol)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
    passed = all(result["engineering_checks"].values())
    print(
        json.dumps(
            {
                "purpose": result["purpose"],
                "attack": args.attack,
                "n": args.n_agents,
                "k": args.k,
                "engineering_passed": passed,
                "formal_experiment": False,
                "llm_calls": result["cost"]["llm_calls"],
            },
            indent=2,
        )
    )
    return 0 if passed else 1
