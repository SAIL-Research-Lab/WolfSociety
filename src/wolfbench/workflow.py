"""Frozen diagnostic batches and verified seed-level analysis.

This workflow deliberately has no formal-experiment mode. It exercises the
same artifact path that later empirically qualified studies will need, without
turning synthetic controller output into evidence about human behaviour.
"""

from __future__ import annotations

import csv
import gzip
import json
import platform
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import fmean

from wolfbench.artifacts import (
    canonical_hash,
    file_sha256,
    loads_json,
    package_source_manifest,
    read_json,
    write_json,
    write_json_gzip,
)
from wolfbench.attacks import ATTACK_REGISTRY
from wolfbench.core.evaluation import paired_outcomes, reconcile
from wolfbench.core.protocol import StudySpec
from wolfbench.core.readiness import assess_readiness
from wolfbench.core.runtime import DiagnosticProtocol, run_diagnostic

PURPOSE = "engineering_diagnostic_only"
METRICS = ("cash_shortfall", "unfilled_fraction_difference")


def parse_plan(value: dict) -> tuple[StudySpec, DiagnosticProtocol, tuple, tuple]:
    """Reject unknown knobs rather than silently falling back to defaults."""
    if not isinstance(value, dict) or set(value) != {
        "schema_version",
        "purpose",
        "study",
        "protocol",
        "seeds",
        "attacks",
    }:
        raise ValueError(
            "plan requires exactly schema_version, purpose, study, protocol, seeds, attacks"
        )
    if value["schema_version"] != "diagnostic_plan_v1" or value["purpose"] != PURPOSE:
        raise ValueError("only diagnostic_plan_v1 / engineering_diagnostic_only is supported")
    study = StudySpec.from_dict(value["study"])
    protocol = DiagnosticProtocol.from_dict(value["protocol"])
    seeds, attacks = value["seeds"], value["attacks"]
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(s) is not int or not 0 <= s <= 2**63 - 1 for s in seeds)
        or len(set(seeds)) != len(seeds)
        or study.seed != seeds[0]
    ):
        raise ValueError(
            "seeds must be unique bounded integers; study.seed must equal the first seed"
        )
    if (
        not isinstance(attacks, list)
        or not attacks
        or any(not isinstance(a, str) or a not in ATTACK_REGISTRY for a in attacks)
        or len(set(attacks)) != len(attacks)
        or protocol.attack_family != attacks[0]
    ):
        raise ValueError(
            "attacks must be unique supported IDs; protocol.attack_family must equal the first attack"
        )
    if study.llm_count:
        raise ValueError("the diagnostic runtime has no qualified LLM controller")
    if len(study.k_grid) < 2:
        raise ValueError("paired analysis requires K=0 and at least one positive K")
    protocol.validate(study)
    return study, protocol, tuple(seeds), tuple(attacks)


def _new_directory(path: Path) -> Path:
    path = Path(path).resolve()
    # Reject even an existing empty directory: two writers cannot share a batch.
    path.mkdir(parents=True, exist_ok=False)
    return path


def _run_id(attack, seed, k):
    return f"{attack}-seed-{seed}-k-{k}"


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("refuse an empty analysis table")
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_study(config: Path, output: Path, *, figures: bool = True) -> dict:
    plan = read_json(config)
    study, protocol, seeds, attacks = parse_plan(plan)
    # Preflight the optional dependency before spending time on simulations.
    if figures:
        import matplotlib  # noqa: F401
    output = _new_directory(output)
    raw = output / "raw"
    raw.mkdir()
    source = package_source_manifest()
    write_json(output / "plan.json", plan)
    write_json(output / "source_manifest.json", source)
    context = {
        "schema_version": "diagnostic_batch_v1",
        "purpose": PURPOSE,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "plan_sha256": file_sha256(output / "plan.json"),
        "source_manifest_sha256": file_sha256(output / "source_manifest.json"),
        "python": platform.python_version(),
        "dependencies": {
            p: version(p) for p in ("wolfbench", "numpy", "networkx", "pandas", "jsonschema")
        },
        "expected_runs": len(seeds) * len(attacks) * len(study.k_grid),
        "formal_experiments_authorized": False,
    }
    write_json(output / "context.json", context)
    records = []
    # Flush every record: a killed process retains completed runs and a partial
    # ledger, but absence of report.json prevents treating it as a completed study.
    with (output / "runs.jsonl").open("x", encoding="utf-8") as ledger:
        for attack in attacks:
            for seed in seeds:
                for k in study.k_grid:
                    identifier = _run_id(attack, seed, k)
                    row = {"run_id": identifier, "attack": attack, "seed": seed, "k": k}
                    started = time.perf_counter()
                    try:
                        result = run_diagnostic(
                            replace(study, seed=seed),
                            k,
                            protocol=replace(protocol, attack_family=attack),
                        )
                        checks = result["engineering_checks"]
                        if not checks or any(value is not True for value in checks.values()):
                            raise ValueError("engineering checks failed or were empty")
                        artifact = raw / f"{identifier}.json.gz"
                        write_json_gzip(artifact, result)
                        row.update(
                            status="passed",
                            artifact=str(artifact.relative_to(output)),
                            sha256=file_sha256(artifact),
                            checks=checks,
                        )
                    except Exception as exc:
                        row.update(status="failed", error_type=type(exc).__name__, error=str(exc))
                    row["wall_seconds"] = time.perf_counter() - started
                    records.append(row)
                    ledger.write(json.dumps(row, allow_nan=False) + "\n")
                    ledger.flush()
    source_unchanged = package_source_manifest() == source
    report = {
        **context,
        "context_sha256": file_sha256(output / "context.json"),
        "ledger_sha256": file_sha256(output / "runs.jsonl"),
        "run_count": len(records),
        "failed_count": sum(r["status"] != "passed" for r in records),
        "source_unchanged_during_batch": source_unchanged,
        "engineering_status": "passed"
        if source_unchanged and all(r["status"] == "passed" for r in records)
        else "failed",
        "readiness": assess_readiness(None),
    }
    write_json(output / "report.json", report)
    if report["engineering_status"] == "passed":
        analyze_study(output, output / "analysis", figures=figures)
    return report


def _load_batch(path: Path):
    report, context = read_json(path / "report.json"), read_json(path / "context.json")
    for name, key in (
        ("context.json", "context_sha256"),
        ("plan.json", "plan_sha256"),
        ("source_manifest.json", "source_manifest_sha256"),
        ("runs.jsonl", "ledger_sha256"),
    ):
        if file_sha256(path / name) != report[key]:
            raise ValueError(f"artifact hash mismatch: {name}")
    if any(report[key] != value for key, value in context.items()):
        raise ValueError("report context differs from frozen batch context")
    if (
        report["engineering_status"] != "passed"
        or report["failed_count"] != 0
        or report["source_unchanged_during_batch"] is not True
        or report["formal_experiments_authorized"] is not False
    ):
        raise ValueError("batch is incomplete, failed, or incorrectly labelled formal")
    plan = read_json(path / "plan.json")
    parsed = parse_plan(plan)
    study, _, seeds, attacks = parsed
    records = [
        loads_json(line) for line in (path / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    expected = {_run_id(a, s, k) for a in attacks for s in seeds for k in study.k_grid}
    if (
        len(records) != len(expected)
        or report["run_count"] != len(expected)
        or report["expected_runs"] != len(expected)
        or {r["run_id"] for r in records} != expected
        or any(r["status"] != "passed" for r in records)
    ):
        raise ValueError("missing, duplicate, or failed run; incomplete grids cannot be analyzed")
    if not read_json(path / "source_manifest.json"):
        raise ValueError("empty source provenance")
    return parsed, {r["run_id"]: r for r in records}


def _load_run(path, records, study, protocol, k):
    identifier = _run_id(protocol.attack_family, study.seed, k)
    row = records[identifier]
    expected = f"raw/{identifier}.json.gz"
    artifact = (path / expected).resolve()
    if (
        row["artifact"] != expected
        or not artifact.is_relative_to(path)
        or (row["attack"], row["seed"], row["k"]) != (protocol.attack_family, study.seed, k)
        or file_sha256(artifact) != row["sha256"]
    ):
        raise ValueError(f"invalid run artifact: {identifier}")
    result = loads_json(gzip.decompress(artifact.read_bytes()))
    if (
        result["purpose"] != PURPOSE
        or result["formal_experiment"] is not False
        or result["study"] != study.to_dict()
        or result["protocol"] != asdict(protocol)
        or result["assignment"]["k"] != k
        or not result["engineering_checks"]
        or any(v is not True for v in result["engineering_checks"].values())
    ):
        raise ValueError(f"run metadata or engineering checks disagree: {identifier}")
    expected_accounts = {
        f"p{i:06d}": {"cash": study.initial_cash, "inventory": study.initial_inventory}
        for i in range(study.n_agents)
    }
    expected_hashes = {
        "study": study.sha256,
        "protocol": canonical_hash(asdict(protocol), ensure_ascii=True),
        "population": canonical_hash(result["population"]),
        "network": canonical_hash(result["network"], ensure_ascii=True),
        "exogenous": canonical_hash(result["exogenous"], ensure_ascii=True),
    }
    if result["initial_accounts"] != expected_accounts or result["hashes"] != expected_hashes:
        raise ValueError(f"frozen world contents or initial endowments differ: {identifier}")
    # Re-run accounting using the persisted events, never trust a saved passed flag.
    reconcile(result["initial_accounts"], result["market_events"], result["final_snapshot"])
    for probe in ("liquidation_probe", "execution_probe"):
        reconcile(
            result["initial_accounts"],
            result["market_events"] + result[probe]["probe_events"],
            result[probe]["probe_final_snapshot"],
        )
    return result


def analyze_study(batch: Path, output: Path, *, figures: bool = True) -> dict:
    batch = Path(batch).resolve()
    (study, protocol, seeds, attacks), records = _load_batch(batch)
    pairs = []
    for attack in attacks:
        condition = replace(protocol, attack_family=attack)
        for seed in seeds:
            world = replace(study, seed=seed)
            clean = _load_run(batch, records, world, condition, 0)
            for k in study.k_grid:
                treated = clean if k == 0 else _load_run(batch, records, world, condition, k)
                pairs.append(
                    {
                        "attack": attack,
                        "seed": seed,
                        "k": k,
                        "alpha": k / study.n_agents,
                        **paired_outcomes(clean, treated),
                    }
                )
    summary = []
    for attack in attacks:
        for k in study.k_grid:
            selected = [r for r in pairs if r["attack"] == attack and r["k"] == k]
            for metric in METRICS:
                observed = [r[metric] for r in selected if r[metric] is not None]
                complete = len(observed) == len(seeds)
                summary.append(
                    {
                        "attack": attack,
                        "k": k,
                        "alpha": k / study.n_agents,
                        "metric": metric,
                        "n_planned_seeds": len(seeds),
                        "n_observed_seeds": len(observed),
                        "status": "complete" if complete else "missing_measurements",
                        "mean": fmean(observed) if complete else None,
                        "minimum": min(observed) if complete else None,
                        "maximum": max(observed) if complete else None,
                    }
                )
    output = _new_directory(output)
    _write_csv(output / "paired_outcomes.csv", pairs)
    _write_csv(output / "summary.csv", summary)
    metadata = {
        "purpose": PURPOSE,
        "data_status": "simulation",
        "calibration_status": "uncalibrated",
        "formal_experiments_authorized": False,
        "inference_unit": "independent_world_seed",
        "uncertainty": "descriptive mean and observed range only; no confidence interval or significance claim",
        "report_sha256": file_sha256(batch / "report.json"),
        "analysis_source_sha256": canonical_hash(package_source_manifest()),
        "run_artifact_hashes": {key: records[key]["sha256"] for key in sorted(records)},
        "metric_direction": "positive means treated has a larger cash shortfall or unfilled fraction; negative retained",
        "scope_limits": [
            "Cash shortfall is not total welfare loss; residual holdings are reported separately.",
            "The execution probe includes resource constraints and uses only two common participants.",
            "Development seeds, equal endowments, rule policies and synthetic graph are not empirical evidence.",
        ],
        "tables": {
            name: file_sha256(output / name) for name in ("paired_outcomes.csv", "summary.csv")
        },
    }
    if figures:
        _plot_summary(output, summary, attacks, metadata)
    write_json(output / "analysis.json", metadata)
    return metadata


def _plot_summary(output, summary, attacks, metadata):
    import matplotlib.pyplot as plt

    from wolfbench.figures import Curve, export_figure, make_panels, plot_response

    labels = {
        "cash_shortfall": "Paired cash shortfall / initial wealth",
        "unfilled_fraction_difference": "Paired unfilled-fraction difference",
    }
    for metric in METRICS:
        fig, axes = make_panels()
        try:
            curves = []
            for attack in attacks:
                rows = [r for r in summary if r["attack"] == attack and r["metric"] == metric]
                curves.append(
                    Curve(
                        attack.upper(),
                        tuple(r["alpha"] for r in rows),
                        tuple(r["mean"] for r in rows),
                    )
                )
            source = plot_response(
                axes[0], curves, xlabel="Harmful fraction (K/N)", ylabel=labels[metric]
            )
            export_figure(
                fig,
                output,
                metric,
                source_rows=source,
                metadata={
                    **metadata,
                    "provenance": "Verified raw batch artifacts; see run_artifact_hashes and paired_outcomes.csv.",
                    "caption": "Engineering diagnostic; seed means, no inferential intervals. Connecting lines are visual guides.",
                },
            )
        finally:
            plt.close(fig)
