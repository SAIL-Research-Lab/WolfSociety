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
                args.batch, args.output, reference_batches=args.reference_batches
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
    return 0 if result.get("engineering_passed", True) else 1
