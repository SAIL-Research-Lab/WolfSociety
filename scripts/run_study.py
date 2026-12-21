"""Run one frozen study phase. Without --execute, read only and issue no inference.

From the editable checkout, begin with:
  python -B scripts/run_study.py preflight --execute
  python -B scripts/run_study.py interface --execute --output-root runs/mock
A real launch also needs --backend real and the vLLM settings. Keep OUTPUT_ROOT
fixed for that campaign. A technical failure never retries or resets the ledger.
"""

import argparse
import fcntl
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from wolfbench.artifacts import (
    canonical_hash,
    package_source_manifest,
    read_json,
    write_json,
)
from wolfbench.society import preflight
from wolfbench.society.context import PromptCounter, context_report
from wolfbench.society.llm import (
    BENCHMARK_REQUEST_LIMIT,
    LEGACY_REQUEST_LIMIT,
    RESEARCH_REQUEST_LIMIT,
)
from wolfbench.society.matrix import (
    BRIDGE,
    CALIBRATION,
    CHANNELS,
    MAIN,
    NOTICE,
    campaign_plan,
    select_groups,
)
from wolfbench.society.recovery import recovery_report
from wolfbench.society.runner import analyze_checks, run_campaign

ROOT = Path(__file__).resolve().parents[1]
# A fresh checkout has no local runs/ plan. Bind the generated rosters, graphs,
# trial assignments and inputs as well as the budget before writing any output.
PLAN_SHA256 = "86e0099933b3379b2d3a9ceaeaf298eb7a66c4562c9168c65d810e019c6231c4"
PHASES = {
    "interface": ("diagnostic", "interface"),
    "development": ("diagnostic", "development"),
    "calibration": ("diagnostic", CALIBRATION),
    "diagnostic": ("diagnostic", CHANNELS, NOTICE),
    "train": ("train", MAIN),
    "validation": ("validation", MAIN),
    "replication": ("replication", BRIDGE),
    "seed_test": ("seed_test", MAIN),
    "scale_test": ("scale_test", MAIN),
    "scale_and_seed_test": ("scale_and_seed_test", MAIN),
    "mechanism": ("replication", CHANNELS, NOTICE),
    "mechanism_scale": ("scale_test", CHANNELS, NOTICE),
    "mixed": ("sensitivity", "mixed_controller_sensitivity"),
    "long": ("sensitivity", "long_horizon_validation"),
    "second": ("sensitivity", "second_model"),
}
# The other holdouts may be scheduled independently once validation is locked.
ORDER = ("interface", "development", "calibration", "diagnostic", "train", "validation")


def _jobs(plan, phase, workers):
    """One indivisible warmup group by default, or one concurrent batch per stage."""
    split, *stages = PHASES[phase]
    jobs = {}
    for stage in stages:
        groups = select_groups(plan, stage, split=split)
        if workers == 1:
            for g in groups:
                filters = {
                    k: g[k]
                    for k in ("stage", "split", "seed", "retail", "route", "capacity", "llm_count")
                }
                filters["source_channel"] = g["mechanism"]["source_channel"]
                jobs[canonical_hash(g)[:16]] = filters, [g]
        else:
            jobs[stage] = dict(stage=stage, split=split), groups
    return jobs


def _summary(jobs):
    groups = [g for _, block in jobs.values() for g in block]
    return {
        "groups": len(groups),
        "full_worlds": sum(len(g["k_grid"]) for g in groups),
        "extra_tails": sum(
            len(g["policy_doses"]) * max(0, len(g["policy_names"]) - 1) for g in groups
        ),
        "request_bound": sum(g["request_upper_bound"] for g in groups)
        + (BENCHMARK_REQUEST_LIMIT if groups[0]["stage"] == "interface" else 0),
    }


def _service(args):
    if not all((args.model, args.revision, args.server_manifest, args.tokenizer_dir)):
        raise ValueError("set SERVER_MANIFEST, SERVED_MODEL, MODEL_REVISION and TOKENIZER_DIR")
    return dict(
        model=args.model,
        revision=args.revision,
        base_url=args.base_url,
        server_manifest=str(args.server_manifest),
    )


def _preflight(args, bundle, plan, root):
    settings = _service(args) if args.server_manifest else {}
    check = preflight.preflight(bundle, plan, output_root=root, **settings)
    if settings:
        # Catch missing local assets or a wrong template before creating a phase.
        identity = check["server_manifest"]["identity"]
        check["local_tokenizer"] = PromptCounter(args.tokenizer_dir, identity).evidence
    return check


def _require_replay(check, secondary=False):
    r = check["primary_replay"]
    if (
        check["client_binding"] != "matched"
        or r["status"] != "verified"
        or (not secondary and r["launch_matches_primary"] is not True)
    ):
        raise ValueError("primary client, pilot replay or server launch is not verified")


def _admit(args, check, used, bound, remaining):
    """Reconcile receipts with the one original ledger before reserving anything."""
    identity = check["server_manifest"]["identity"]
    if not identity.get("weight_files_sha256") or not identity.get("tokenizer_files_sha256"):
        raise ValueError("need launch content hashes from a local model and tokenizer snapshot")
    ledger = check["ledger"]
    if ledger["status"] == "missing_unverified":
        if not (args.phase == "interface" and args.new_ledger and used == 0):
            raise ValueError(
                "locate the original ledger; only a confirmed first interface accepts --new-ledger"
            )
    elif args.new_ledger or ledger["status"] != "snapshot" or ledger["used"] != used:
        raise ValueError("ledger differs from phase receipts; stop and audit with society recover")
    if args.phase != "interface":
        if not args.reviewed:
            raise ValueError("--reviewed required after checking the preceding evidence")
        _require_replay(check, args.phase == "second")
        if args.phase == "second" and not args.secondary_reviewed:
            raise ValueError("verify the second service independently before --secondary-reviewed")
    if args.request_limit < max(used + bound, ledger.get("current_limit", 0)):
        raise ValueError(
            "phase exceeds current request limit; audit remaining work before raising it"
        )
    if used + remaining + (remaining + 9) // 10 > RESEARCH_REQUEST_LIMIT:
        raise ValueError("remaining campaign plus reserve exceeds the authorized ceiling")


def _evidence(path, groups, backend):
    manifest = read_json(path / "check_plan.json")
    result = read_json(path / "report.json")
    if (
        manifest["groups"] != groups
        or manifest["backend"]["kind"] != backend
        or result["engineering_passed"] is not True
        or result["backend_kind"] != backend
        or [row["group"] for row in result["groups"]] != groups
    ):
        raise ValueError("unexpected or incomplete batch; inspect it with society recover")
    return {
        "batch": str(path),
        "plan_digest": canonical_hash(manifest),
        "report_digest": canonical_hash(result),
        "charged": sum(row["total_cost"]["real_requests"] for row in result["groups"]),
    }


def _history(root, identity, plan, phase):
    """Account for all stages, without printing any outcomes from sealed batches."""
    used, outstanding = 0, plan["budget"]["planned_requests_upper_bound"]
    required = set(ORDER[: ORDER.index(phase)] if phase in ORDER else ORDER)
    for name in PHASES:
        directory = root / name
        if name == phase or not directory.exists():
            continue
        doc = read_json(directory / "complete.json")
        if doc["identity"] != identity or doc["phase"] != name:
            raise ValueError("previous phase uses another plan, backend or source")
        jobs = _jobs(plan, name, doc["workers"])
        paths = directory / "batches"
        entries = [_evidence(paths / k, block, "real") for k, (_, block) in jobs.items()]
        if entries != doc["batches"] or {p.name for p in paths.iterdir()} != set(jobs):
            raise ValueError("previous phase changed; audit with society recover")
        required.discard(name)
        used += sum(row["charged"] for row in entries)
        if name == "interface":
            used += BENCHMARK_REQUEST_LIMIT
        outstanding -= _summary(jobs)["request_bound"]
    if required:
        raise ValueError(f"missing prerequisite phases: {', '.join(sorted(required))}")
    return used, outstanding


def _audit(bundle, plan, paths, backend):
    report = recovery_report(bundle, plan, paths, backend=backend)
    if not report["inventory_valid"] or any(x["status"] != "verified" for x in report["batches"]):
        raise ValueError("batch not fully verified; inspect with society recover before any retry")


def _diagnostic_audit(directory, batches, resume):
    output = directory / "audit"
    if resume and output.exists():
        # A stop after analysis but before complete.json must not trigger
        # another paid run or overwrite the original evidence.
        previous = read_json(output / "analysis.json")
        with TemporaryDirectory(dir=directory) as tmp:
            replay = analyze_checks(batches[0], Path(tmp) / "audit", reference_batches=batches[1:])
        if canonical_hash(previous) != canonical_hash(replay):
            raise ValueError("diagnostic audit changed; stop and inspect the original evidence")
    else:
        analyze_checks(batches[0], output, reference_batches=batches[1:])


def _pilot(bundle, plan, directory, batch, args):
    # Keep the same script, ledger and evidence paths for replay verification.
    if __package__:
        from scripts.tune_vllm import sweep
    else:
        from tune_vllm import sweep
    settings = _service(args)
    context = context_report(bundle, plan, [batch], args.tokenizer_dir, **settings)
    write_json(directory / "context.json", context)
    if not context["engineering_passed"]:
        raise ValueError("pilot context audit failed")
    with redirect_stdout(sys.stderr):
        sweep(
            batch,
            directory / "replay",
            preflight.LEDGER,
            base_url=args.base_url,
            server_manifest=args.server_manifest,
            request_limit=args.request_limit,
        )
    final = preflight.preflight(bundle, plan, output_root=directory, **settings)
    write_json(directory / "after.json", final)
    _require_replay(final)


def _run(args, bundle, plan, root):
    jobs = _jobs(plan, args.phase, args.workers)
    directory = root / args.phase
    path = directory / "batches"
    real = args.backend == "real"
    identity = {
        "plan_sha256": plan["plan_sha256"],
        "backend": args.backend,
        "source_sha256": canonical_hash(package_source_manifest()),
    }
    record = {
        "phase": args.phase,
        "identity": identity,
        "workers": args.workers,
        "reviewed": args.reviewed,
        "secondary_reviewed": args.secondary_reviewed,
    }
    config = dict(kind=args.backend)
    already = {}
    if args.resume:
        if (
            args.phase == "interface"
            or (directory / "complete.json").exists()
            or read_json(directory / "start.json") != record
        ):
            raise ValueError(
                "resume requires an unfinished non-interface phase and original settings"
            )
        if not {p.name for p in path.iterdir()} <= jobs.keys():
            raise ValueError("unknown batch in phase directory")
        already = {
            k: _evidence(path / k, block, args.backend)
            for k, (_, block) in jobs.items()
            if (path / k).exists()
        }
        if already:
            _audit(bundle, plan, [path / k for k in already], args.backend)
    elif directory.exists():
        raise ValueError("refusing to overwrite phase; inspect with society recover")
    if real:
        if not args.server_manifest:
            raise ValueError("real runs require SERVER_MANIFEST from the running service")
        check = _preflight(args, bundle, plan, root)
        used, remaining = _history(root, identity, plan, args.phase)
        finished = sum(g["request_upper_bound"] for k in already for g in jobs[k][1])
        _admit(
            args,
            check,
            used + sum(e["charged"] for e in already.values()),
            _summary(jobs)["request_bound"] - finished,
            remaining - finished,
        )
        config.update(
            **_service(args), tokenizer_dir=args.tokenizer_dir, request_limit=args.request_limit
        )
    if not args.resume:
        directory.mkdir(parents=True, exist_ok=False)
        path.mkdir()
        write_json(directory / "start.json", record)
        if real:
            write_json(directory / "preflight.json", check)
    for i, (k, (selection, _)) in enumerate(jobs.items(), 1):
        if k in already:
            continue
        print(f"{args.phase} {i}/{len(jobs)} {path / k}", file=sys.stderr, flush=True)
        result = run_campaign(
            bundle, plan, path / k, workers=args.workers, backend_config=config, **selection
        )
        if not result["engineering_passed"]:
            raise ValueError(
                f"stopped at {path / k}; retain evidence and inspect with society recover"
            )
    batches = [path / k for k in jobs]
    if PHASES[args.phase][0] == "diagnostic":
        _diagnostic_audit(directory, batches, args.resume)
    else:
        _audit(bundle, plan, batches, args.backend)
    if real and args.phase == "interface":
        _pilot(bundle, plan, directory, batches[0], args)
    entries = [_evidence(path / k, block, args.backend) for k, (_, block) in jobs.items()]
    write_json(directory / "complete.json", {**record, **_summary(jobs), "batches": entries})
    return {
        "phase": args.phase,
        "backend": args.backend,
        "batch_list": str(directory / "complete.json"),
        "groups": _summary(jobs)["groups"],
        "analysis_exported": PHASES[args.phase][0] == "diagnostic",
    }


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("phase", choices=["preflight", *PHASES])
    p.add_argument("--execute", action="store_true", help="run this phase only; otherwise dry-run")
    p.add_argument("--backend", choices=["mock", "real"], default="mock")
    p.add_argument("--plan", type=Path, default=Path("runs/plan-v4.json"))
    p.add_argument("--output-root", type=Path, default=os.environ.get("OUTPUT_ROOT"))
    p.add_argument(
        "--workers", type=int, default=1, help="1 writes a batch per group; >1 per stage and split"
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="skip complete verified batches only; never retry a failed batch",
    )
    p.add_argument("--server-manifest", type=Path, default=os.environ.get("SERVER_MANIFEST"))
    p.add_argument("--model", default=os.environ.get("SERVED_MODEL"))
    p.add_argument("--revision", default=os.environ.get("MODEL_REVISION"))
    p.add_argument("--tokenizer-dir", type=Path, default=os.environ.get("TOKENIZER_DIR"))
    p.add_argument(
        "--base-url",
        default=os.environ.get("BASE_URL")
        or os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
    )
    p.add_argument(
        "--request-limit",
        type=int,
        choices=[LEGACY_REQUEST_LIMIT, RESEARCH_REQUEST_LIMIT],
        default=LEGACY_REQUEST_LIMIT,
    )
    p.add_argument(
        "--new-ledger",
        action="store_true",
        help="first paid pilot only, after confirming no prior ledger exists",
    )
    p.add_argument(
        "--reviewed",
        action="store_true",
        help="confirm previous checks and scientific review before this paid phase",
    )
    p.add_argument(
        "--secondary-reviewed",
        action="store_true",
        help="confirm separate secondary service acceptance",
    )
    args = p.parse_args(argv)
    try:
        if Path.cwd() != ROOT or ROOT != preflight.ROOT:
            raise ValueError("run from this repository root using its editable installation")
        if not 1 <= args.workers <= (96 if args.backend == "real" else 16):
            raise ValueError("invalid worker count")
        if args.plan.suffix != ".json":
            raise ValueError("plan must be a JSON file")
        bundle = read_json(ROOT / "examples/stock_society_inputs.json")
        plan = campaign_plan(bundle)
        if (
            plan["plan_sha256"] != PLAN_SHA256
            or canonical_hash({k: v for k, v in plan.items() if k != "plan_sha256"}) != PLAN_SHA256
        ):
            raise ValueError(
                "generated plan differs from the published v4 study; check checkout and dependencies"
            )
        if args.plan.exists() and canonical_hash(read_json(args.plan)) != canonical_hash(plan):
            raise ValueError("plan differs from the frozen design")
        if canonical_hash(read_json(ROOT / "research/experiment-budget.json")) != canonical_hash(
            plan["budget"]
        ):
            raise ValueError("published budget differs from the plan")
        if args.execute and not args.plan.exists():
            args.plan.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.plan, plan)
        if args.phase == "preflight" or not args.execute:
            result = {
                "plan_sha256": plan["plan_sha256"],
                "plan": str(args.plan),
                "backend": args.backend,
                "campaign": {
                    "matrix": plan["budget"]["schema_version"],
                    "planned_requests": plan["budget"]["planned_requests_upper_bound"],
                    "including_reserve": plan["budget"]["proposed_envelope"],
                    "request_limit": args.request_limit,
                },
                "phases": {
                    k: {
                        "split": spec[0],
                        "stages": list(spec[1:]),
                        **_summary(_jobs(plan, k, args.workers)),
                    }
                    for k, spec in PHASES.items()
                    if args.phase in ("preflight", k)
                },
                "requests_sent": 0,
            }
            if args.backend == "real":
                result["preflight"] = _preflight(args, bundle, plan, args.output_root)
        else:
            if not args.output_root:
                raise ValueError("supply --output-root or set OUTPUT_ROOT")
            fd = os.open(ROOT, os.O_RDONLY)
            try:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise ValueError("another study is running in this checkout") from exc
                result = _run(args, bundle, plan, args.output_root.resolve())
            finally:
                os.close(fd)
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
