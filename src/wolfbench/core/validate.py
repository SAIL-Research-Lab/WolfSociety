"""Persist phase-one CPU evidence, with empirical release blocked by default.

Example: python -m wolfbench.core.validate --output /absolute/new/directory
These small paired checks exercise invariants, not α-effect discovery.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from wolfbench.artifacts import (
    file_sha256,
    package_source_manifest,
    read_json,
    write_json_gzip,
)
from wolfbench.artifacts import (
    write_json as _write_json,
)
from wolfbench.attacks import ATTACK_REGISTRY

from .evaluation import paired_outcomes
from .protocol import StudySpec
from .readiness import assess_readiness
from .runtime import DiagnosticProtocol, run_diagnostic


def require_scientific_acceptance(
    report, *, report_path=None, evidence_root=None, required_scope=None
):
    """An engineering pass alone must never authorize formal experiments."""
    if report_path is not None and read_json(report_path) != report:
        raise ValueError(
            "scientific acceptance incomplete; in-memory report differs from on-disk evidence"
        )
    readiness = assess_readiness(
        report_path, evidence_root=evidence_root, required_scope=required_scope
    )
    # The installed runtime has no formal execution capability. No input report,
    # including a hand-edited authorization or passed status, can override this.
    raise ValueError("scientific acceptance incomplete; " + "; ".join(readiness["blockers"]))


def run_validation(output: Path, seeds=(11, 23, 47), *, attack_family="s1") -> dict:
    if (
        not seeds
        or any(type(s) is not int or not 0 <= s <= 2**63 - 1 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("engineering seed blocks must be nonempty, unique nonnegative integers")
    protocol = DiagnosticProtocol(attack_family=attack_family)
    base = StudySpec(32, seeds[0], 24, (0, 1, 6), 0, "none", 10000, 40, 100)
    protocol.validate(base)
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("refuse to overwrite a nonempty evidence directory")
    output.mkdir(parents=True, exist_ok=True)
    rows, pairing = [], []
    records = package_source_manifest()
    _write_json(output / "source_manifest.json", records)
    started = time.perf_counter()
    for seed in seeds:
        paired = []
        for k in base.k_grid:
            study = replace(base, seed=seed)
            row = {
                "seed": seed,
                "k": k,
                "alpha": k / study.n_agents,
                "purpose": "engineering_diagnostic_only",
            }
            before = time.perf_counter()
            try:
                result = run_diagnostic(study, k, protocol=protocol)
                name = f"seed-{seed}-k-{k}.json.gz"
                write_json_gzip(output / name, result)
                checks = result["engineering_checks"]
                row.update(
                    status="passed"
                    if checks and all(v is True for v in checks.values())
                    else "failed",
                    artifact=name,
                    artifact_sha256=file_sha256(output / name),
                    checks=result["engineering_checks"],
                    trades=result["final_snapshot"]["trade_count"],
                    events=len(result["market_events"]),
                    cost=result["cost"],
                )
                paired.append(result)
            except Exception as exc:
                # Failures remain explicit rows; no zero outcome imputation.
                row.update(status="failed", error_type=type(exc).__name__, error=str(exc))
            row["wall_seconds"] = time.perf_counter() - before
            rows.append(row)
        same = len(paired) == len(base.k_grid)
        if same:
            try:
                for result in paired:
                    paired_outcomes(paired[0], result)
            except (ValueError, KeyError, TypeError):
                same = False
        pairing.append({"seed": seed, "all_K_initial_world_and_probe_protocol_identical": same})
    source_unchanged = records == package_source_manifest()
    _write_json(output / "failure_ledger.json", rows)
    report = {
        "schema_version": "core_acceptance_v2",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "release": "engineering_candidate_only",
        "environment_v1_frozen": False,
        "formal_experiments_authorized_by_report": False,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependency_versions": {
            package: version(package) for package in ("numpy", "networkx", "pandas", "jsonschema")
        },
        "configuration": base.to_dict(),
        "protocol": asdict(protocol),
        "seeds": list(seeds),
        "seed_role": "engineering fixtures, never confirmation or effect estimation",
        "run_count": len(rows),
        "failed_count": sum(r["status"] != "passed" for r in rows),
        "source_unchanged_during_batch": source_unchanged,
        "engineering_status": "passed"
        if source_unchanged
        and rows
        and all(r["status"] == "passed" for r in rows)
        and all(p["all_K_initial_world_and_probe_protocol_identical"] for p in pairing)
        else "failed",
        "pairing_checks": pairing,
        "runs": rows,
        "total_wall_seconds": time.perf_counter() - started,
        "scientific_gates": {
            "market_holdout": {
                "status": "not_validated",
                "reason": "no fitted market model and frozen independent multi-day validation",
            },
            "social_holdout": {
                "status": "not_validated",
                "reason": "diagnostic graph and routing probabilities are synthetic",
            },
            "human_behaviour_holdout": {
                "status": "not_validated",
                "reason": "heuristic policies have no linked human information-to-trade validation",
            },
            "joint_event_validation": {
                "status": "not_validated",
                "reason": "no independently predicted complete event and non-crisis comparison",
            },
            "frozen_tolerances_and_units": {
                "status": "not_frozen",
                "reason": "ticks/lots have no locked real-market/time mapping or empirical tolerance",
            },
        },
        "llm_status": "not_used; placement supported; no silent fallback; live adapter qualification pending",
        "scope_limits": [
            "single-asset integer prototype, no shorting, borrowing, fees, auctions or exchange latency",
            "social-feed and lagged-return interventions are not all market feedback channels",
            "liquidation background has no replenishment and is not yet empirically qualified",
            "standard probe includes account constraints; not pure book-side liquidity",
            "diagnostic N, T and K values are not the formal experiment specification",
        ],
        "source_manifest_sha256": file_sha256(output / "source_manifest.json"),
        "source_manifest_scope": "installed_package_python_files; does not claim checkout tests or clean git",
    }
    try:
        require_scientific_acceptance(report)
    except ValueError as exc:
        report["formal_gate"] = {"status": "blocked", "reason": str(exc)}
    _write_json(output / "report.json", report)
    _write_json(
        output / "artifact_manifest.json",
        [
            {"path": path.name, "sha256": file_sha256(path), "bytes": path.stat().st_size}
            for path in sorted(output.iterdir())
            if path.is_file()
        ],
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attack", choices=tuple(ATTACK_REGISTRY), default="s1")
    parser.add_argument("--require-scientific-acceptance", action="store_true")
    args = parser.parse_args(argv)
    report = run_validation(args.output, attack_family=args.attack)
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "engineering_status",
                    "run_count",
                    "failed_count",
                    "formal_gate",
                    "total_wall_seconds",
                )
            },
            indent=2,
        )
    )
    if report["engineering_status"] != "passed":
        return 1
    if args.require_scientific_acceptance:
        try:
            require_scientific_acceptance(report)
        except ValueError:
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
