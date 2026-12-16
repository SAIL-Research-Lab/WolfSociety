"""Prepare, plan, run and audit the frozen study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wolfbench.artifacts import read_json, write_json

from .design import input_bundle
from .interventions import SOURCE_CHANNELS
from .llm import LEGACY_REQUEST_LIMIT, RESEARCH_REQUEST_LIMIT
from .matrix import CAPACITIES, GRID, ROUTES, STAGES, campaign_plan
from .runner import analyze_checks, run_campaign
from .trace import participant_trace


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="wolfbench society",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Paired market experiments. Run from the repository root. Mock is the default.",
        epilog="""Offline example with fresh output paths:
  python -m wolfbench society plan --output runs/study.json
  python -m wolfbench society run --plan runs/study.json --stage interface --output runs/pilot
  python -m wolfbench society analyze --batch runs/pilot --output runs/audit""",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser(
        "prepare", help="derive a development structure profile and explicit calendar"
    )
    prepare.add_argument("--prices", type=Path, required=True)
    prepare.add_argument("--edges", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    plan = commands.add_parser(
        "plan", help="write the agreed matrix and request budget without running it"
    )
    plan.add_argument("--inputs", type=Path, default=Path("examples/stock_society_inputs.json"))
    plan.add_argument("--output", type=Path, required=True)
    preflight = commands.add_parser(
        "preflight", help="inspect a frozen study offline without spending requests"
    )
    preflight.add_argument(
        "--inputs", type=Path, default=Path("examples/stock_society_inputs.json")
    )
    preflight.add_argument("--plan", type=Path, required=True)
    preflight.add_argument("--output-root", type=Path)
    preflight.add_argument("--server-manifest", type=Path)
    preflight.add_argument("--model")
    preflight.add_argument("--revision")
    preflight.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    recovery = commands.add_parser(
        "recover", help="audit finished groups and remaining work without running or retrying jobs"
    )
    recovery.add_argument("--inputs", type=Path, default=Path("examples/stock_society_inputs.json"))
    recovery.add_argument("--plan", type=Path, required=True)
    recovery.add_argument("--batches", type=Path, nargs="+", default=[])
    recovery.add_argument("--backend", choices=("real", "mock"), default="real")
    recovery.add_argument("--stage", choices=STAGES)
    recovery.add_argument("--split")
    recovery.add_argument("--output", type=Path, help="new optional JSON file")
    commands.add_parser("power", help="simulate the frozen paired design using synthetic data only")
    isolation = commands.add_parser(
        "isolation", help="run a rule-only split-book negative control on the development seeds"
    )
    isolation.add_argument(
        "--inputs", type=Path, default=Path("examples/stock_society_inputs.json")
    )
    isolation.add_argument("--plan", type=Path, required=True)
    isolation.add_argument("--output", type=Path, required=True)
    context = commands.add_parser(
        "context", help="count verified prompts with a local chat tokenizer, without inference"
    )
    allocation = commands.add_parser(
        "allocation", help="audit day-three policy inputs and affordable subsets in one split"
    )
    geometry = commands.add_parser(
        "geometry",
        help="diagnose, fit, seal or score day-three forecasts and support choices offline",
    )
    geometry.add_argument("--mode", required=True, choices=("diagnose", "fit", "predict", "score"))
    geometry.add_argument(
        "--model-file", type=Path, help="frozen fit artifact for predict and score"
    )
    geometry.add_argument(
        "--predictions", type=Path, help="sealed predictions, required for scoring"
    )
    for task in (allocation, context, geometry):
        task.add_argument("--inputs", type=Path, default=Path("examples/stock_society_inputs.json"))
        task.add_argument("--plan", type=Path, required=True)
        task.add_argument("--batches", type=Path, nargs="+", required=True)
        task.add_argument("--output", type=Path, required=True)
    context.add_argument("--tokenizer-dir", type=Path, required=True)
    context.add_argument("--max-model-len", type=int, help="default 8192 or manifest value")
    context.add_argument("--server-manifest", type=Path)
    context.add_argument("--model")
    context.add_argument("--revision")
    context.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    run = commands.add_parser("run", help="run a frozen stage or subset, with Mock by default")
    run.add_argument("--inputs", type=Path, default=Path("examples/stock_society_inputs.json"))
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--stage", choices=STAGES, required=True)
    run.add_argument("--retail", type=int, choices=GRID)
    run.add_argument("--seed", type=int)
    run.add_argument("--split", help="select one frozen split, e.g. train or scale_test")
    run.add_argument("--route", choices=ROUTES)
    run.add_argument("--source-channel", choices=SOURCE_CHANNELS)
    run.add_argument("--capacity", type=float, choices=CAPACITIES)
    run.add_argument("--llm-count", type=int)
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--backend", choices=("mock", "real"), default="mock")
    run.add_argument("--model")
    run.add_argument("--revision")
    run.add_argument("--tokenizer-dir", type=Path, help="client copy of the local launch tokenizer")
    run.add_argument(
        "--server-manifest",
        type=Path,
        help="launch manifest from serve_vllm.sh, required for the real backend",
    )
    run.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    run.add_argument(
        "--request-limit",
        type=int,
        choices=(LEGACY_REQUEST_LIMIT, RESEARCH_REQUEST_LIMIT),
        default=LEGACY_REQUEST_LIMIT,
    )
    analysis = commands.add_parser("analyze", help="independently audit each saved artifact once")
    analysis.add_argument("--batch", type=Path, required=True)
    analysis.add_argument("--output", type=Path, required=True)
    analysis.add_argument("--reference-batches", nargs="*", type=Path, default=[])
    analysis.add_argument(
        "--recover",
        action="store_true",
        help="require complete, unique group coverage across interrupted batches and their replacements",
    )
    trace = commands.add_parser(
        "trace", help="export one participant's verified plans, memories, messages and receipts"
    )
    trace.add_argument("--world", type=Path, required=True)
    trace.add_argument("--participant", required=True)
    trace.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            bundle = input_bundle(args.prices, args.edges)
            args.output.mkdir(parents=True, exist_ok=False)
            write_json(args.output / "inputs.json", bundle)
            write_json(args.output / "campaign.json", campaign_plan(bundle))
            result = {"prepared": str(args.output), "formal_experiments_started": False}
        elif args.command == "plan":
            plan = campaign_plan(read_json(args.inputs))
            args.output.parent.mkdir(exist_ok=True, parents=True)
            write_json(args.output, plan)
            result = {
                "output": str(args.output),
                "plan_sha256": plan["plan_sha256"],
                "groups": len(plan["groups"]),
                "rosters": len(plan["rosters"]),
                "request_ceiling_with_reserve": plan["budget"]["proposed_envelope"],
                "formal_experiments_started": False,
            }
        elif args.command == "preflight":
            from .preflight import preflight as check_study

            result = check_study(
                read_json(args.inputs),
                read_json(args.plan),
                server_manifest=args.server_manifest,
                model=args.model,
                revision=args.revision,
                base_url=args.base_url,
                output_root=args.output_root,
            )
        elif args.command == "recover":
            from .recovery import recovery_report

            result = recovery_report(
                read_json(args.inputs),
                read_json(args.plan),
                args.batches,
                backend=args.backend,
                stage=args.stage,
                split=args.split,
            )
            if args.output:
                write_json(args.output, result)
                result = {k: v for k, v in result.items() if k != "remaining"}
                result["output"] = str(args.output)
        elif args.command == "power":
            from .inference import power_stress

            result = power_stress()
        elif args.command == "isolation":
            from .isolation import isolation_check

            if args.output.exists():
                raise ValueError("choose a new output file")
            result = isolation_check(read_json(args.inputs), read_json(args.plan))
            write_json(args.output, result)
            result = {k: v for k, v in result.items() if k != "cells"}
        elif args.command == "geometry":
            from .geometry_study import geometry_report

            if args.output.exists():
                raise ValueError("choose a new output file")
            report = geometry_report(
                read_json(args.inputs),
                read_json(args.plan),
                args.batches,
                mode=args.mode,
                model=read_json(args.model_file) if args.model_file else None,
                predictions=read_json(args.predictions) if args.predictions else None,
            )
            write_json(args.output, report)
            result = {
                k: report[k]
                for k in (
                    "mode",
                    "stage",
                    "split",
                    "verified_worlds",
                    "sha256",
                    "formal_experiment",
                )
            }
            result.update(output=str(args.output), backend_kind=report["binding"]["backend_kind"])
            if args.mode == "score":
                result["summary"] = report["summary"]
        elif args.command in {"context", "allocation"}:
            if args.output.exists():
                raise ValueError("choose a new output file")
            audit = (read_json(args.inputs), read_json(args.plan), args.batches)
            if args.command == "context":
                from .context import context_report

                result = context_report(
                    *audit,
                    args.tokenizer_dir,
                    server_manifest=args.server_manifest,
                    model=args.model,
                    revision=args.revision,
                    base_url=args.base_url,
                    max_model_len=args.max_model_len,
                )
            else:
                from .policy_allocation import allocation_inventory

                result = allocation_inventory(*audit)
            write_json(args.output, result)
            result = {k: v for k, v in result.items() if k not in {"pools", "stages"}}
            result["output"] = str(args.output)
        elif args.command == "run":
            report = run_campaign(
                read_json(args.inputs),
                read_json(args.plan),
                args.output,
                stage=args.stage,
                retail=args.retail,
                seed=args.seed,
                split=args.split,
                route=args.route,
                source_channel=args.source_channel,
                capacity=args.capacity,
                llm_count=args.llm_count,
                workers=args.workers,
                backend_config=dict(
                    kind=args.backend,
                    tokenizer_dir=args.tokenizer_dir,
                    model=args.model,
                    revision=args.revision,
                    server_manifest=args.server_manifest,
                    base_url=args.base_url,
                    request_limit=args.request_limit,
                ),
            )
            result = {k: v for k, v in report.items() if k not in {"groups", "scientific_gates"}}
            result.update(
                output=str(args.output),
                groups=len(report["groups"]),
                failures=[r["error"] for r in report["groups"] if r["status"] == "failed"],
            )
        elif args.command == "analyze":
            report = analyze_checks(
                args.batch,
                args.output,
                reference_batches=args.reference_batches,
                recover=args.recover,
            )
            result = {
                "engineering_passed": report["engineering_passed"],
                "verified_artifacts": len(report["artifacts_verified_once"]),
            }
        elif args.command == "trace":
            world = read_json(args.world)
            report = participant_trace(world, args.participant)
            write_json(args.output, report)
            result = {
                "participant": args.participant,
                "events": len(report["timeline"]),
                "output": str(args.output),
                "engineering_passed": True,
            }
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result.get("engineering_passed", result.get("inventory_valid", True)) else 1
