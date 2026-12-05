"""Small command surface for the refactored research framework."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wolfbench.attacks import ATTACK_REGISTRY


def main(argv=None):
    parser = argparse.ArgumentParser(prog="wolfbench")
    commands = parser.add_subparsers(dest="command", required=True)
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
    args = parser.parse_args(argv)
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
