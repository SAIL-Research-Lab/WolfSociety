"""Explicit preparation/check/analysis commands; never auto-run the campaign."""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import replace
from pathlib import Path

from wolfbench.artifacts import loads_json, read_json, write_json

from .autonomy import DecisionProtocol
from .cognition import CognitionConfig
from .design import (
    autonomy_pilot_bundle,
    autonomy_pilot_plan,
    campaign_plan,
    cognition_pilot_plan,
    input_bundle,
    validate_bundle,
)
from .interventions import Mechanism, resolve_assignment
from .runner import analyze_checks, run_checks
from .topology import ALL_TOPOLOGIES, build_topologies
from .trace import participant_trace


def main(argv=None):
    parser = argparse.ArgumentParser(prog="wolfbench society")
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
    plan.add_argument("--inputs", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True)
    pilot = commands.add_parser(
        "autonomy-plan", help="prepare a small full-LLM autonomy comparison; no model calls"
    )
    pilot.add_argument("--inputs", type=Path, required=True)
    pilot.add_argument("--output", type=Path, required=True)
    cognition = commands.add_parser(
        "cognition-plan", help="prepare retrieval/reflection comparisons; no model calls"
    )
    cognition.add_argument("--inputs", type=Path, required=True)
    cognition.add_argument("--output", type=Path, required=True)
    check = commands.add_parser(
        "check", help="run at most 12 engineering worlds, not formal experiments"
    )
    check.add_argument("--inputs", type=Path, required=True)
    check.add_argument("--output", type=Path, required=True)
    check.add_argument("--topologies", nargs="+", choices=ALL_TOPOLOGIES, default=["baseline"])
    check.add_argument("--seeds", nargs="+", type=int, default=[101])
    check.add_argument("--k", nargs="+", type=int)
    check.add_argument(
        "--mechanism",
        choices=["full", "no-multi-source", "no-social", "market-open", "market-blocked"],
        default="full",
    )
    check.add_argument("--local-fraction", type=float, default=0.2)
    check.add_argument(
        "--decision-mode", choices=["controlled", "autonomous"], default="controlled"
    )
    check.add_argument("--strategy-guidance", choices=["scheduled", "open"])
    check.add_argument(
        "--cognition", choices=["off", "recent", "ranked", "ranked-no-reflection"], default="off"
    )
    check.add_argument("--attack", choices=["s1", "s2", "s3", "open"])
    check.add_argument("--llm-count", type=int, default=0)
    check.add_argument("--llm-daily-limit", type=int, choices=[2, 4], default=2)
    check.add_argument("--backend", choices=["rule", "mock", "real"], default="rule")
    check.add_argument("--model")
    check.add_argument("--revision")
    check.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    check.add_argument("--budget-ledger", type=Path)
    check.add_argument("--workers", type=int, default=1)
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
            result = campaign_plan(read_json(args.inputs))
            write_json(args.output, result)
        elif args.command in {"autonomy-plan", "cognition-plan"}:
            bundle = autonomy_pilot_bundle(read_json(args.inputs))
            result = (
                cognition_pilot_plan if args.command == "cognition-plan" else autonomy_pilot_plan
            )(bundle)
            args.output.mkdir(parents=True, exist_ok=False)
            write_json(args.output / "inputs.json", bundle)
            write_json(args.output / "pilot.json", result)
        elif args.command == "analyze":
            report = analyze_checks(
                args.batch, args.output, reference_batches=args.reference_batches
            )
            result = {
                "engineering_passed": report["engineering_passed"],
                "verified_artifacts": len(report["artifacts_verified_once"]),
            }
        elif args.command == "trace":
            raw = args.world.read_bytes()
            world = loads_json(gzip.decompress(raw) if args.world.suffix == ".gz" else raw)
            report = participant_trace(world, args.participant)
            write_json(args.output, report)
            result = {
                "participant": args.participant,
                "events": len(report["timeline"]),
                "output": str(args.output),
                "engineering_passed": True,
            }
        else:
            bundle = read_json(args.inputs)
            spec = validate_bundle(bundle)
            protocol = DecisionProtocol(
                mode=args.decision_mode,
                strategy_guidance=args.strategy_guidance
                or ("open" if args.decision_mode == "autonomous" else "scheduled"),
                cognition=None
                if args.cognition == "off"
                else CognitionConfig(
                    retrieval="recent" if args.cognition == "recent" else "ranked",
                    reflection=args.cognition != "ranked-no-reflection",
                ).to_dict(),
            )
            attack = args.attack or ("open" if protocol.strategy_guidance == "open" else "s1")
            protocol.validate_attack(attack)
            mechanism = Mechanism(
                multi_source_reinforcement=args.mechanism != "no-multi-source",
                social_information=args.mechanism != "no-social",
                cross_community_messages=args.mechanism != "market-blocked",
                attack_allocation="localized" if args.mechanism.startswith("market-") else "global",
                local_harmful_fraction=args.local_fraction,
            )
            if (args.llm_count == 0) != (args.backend == "rule"):
                raise ValueError("rule requires zero LLMs; mock/real require a positive LLM count")
            backend = None
            if args.llm_count:
                if args.budget_ledger is None:
                    raise ValueError(
                        "supply one persistent campaign --budget-ledger, shared with checks/reruns"
                    )
                if args.backend == "real" and (not args.model or not args.revision):
                    raise ValueError("real calls require a pinned model and revision")
                backend = {
                    "kind": args.backend,
                    "budget_path": str(args.budget_ledger.resolve()),
                    "model": args.model,
                    "revision": args.revision,
                    "base_url": args.base_url,
                }
            groups = []
            for s in args.seeds:
                ks = args.k or [0]
                if mechanism.attack_allocation == "localized":
                    local_spec = replace(spec, seed=s)
                    family = build_topologies(
                        local_spec,
                        bundle["network_profile"],
                        bundle["topology_protocol"],
                        baseline_only=bundle.get("topology_scope") == "baseline_only",
                    )
                    ks = (
                        args.k
                        or resolve_assignment(local_spec, family.membership, mechanism)["k_grid"]
                    )
                for t in args.topologies:
                    groups.append(
                        {
                            "topology": t,
                            "seed": s,
                            "k_grid": ks,
                            "attack": attack,
                            "llm_count": args.llm_count,
                            "llm_daily_limit": args.llm_daily_limit,
                            "mechanism": mechanism.to_dict(),
                            "decision_protocol": protocol.to_dict(),
                        }
                    )
            report = run_checks(
                bundle,
                groups,
                args.output,
                workers=args.workers,
                backend_config=backend,
            )
            result = {
                "engineering_passed": report["engineering_passed"],
                "elapsed_seconds": report["elapsed_seconds"],
                "output": str(args.output),
                "formal_experiment": False,
                "failures": [
                    {"group": r["group"], "error": r.get("error")}
                    for r in report["groups"]
                    if r["status"] != "passed"
                ],
            }
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result.get("engineering_passed", True) else 1
