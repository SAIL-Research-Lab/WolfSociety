"""Portable, budgeted engineering pilots using frozen calibration artifacts.

Real vLLM calls and simulated calls have separate explicit modes. This module
cannot authorize a human-behaviour study or turn one-day targets into validation.
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import platform
import re
import shutil
import time
from dataclasses import replace
from pathlib import Path

from wolfbench.artifacts import (
    file_sha256,
    loads_json,
    package_source_manifest,
    read_json,
    write_json,
    write_json_gzip,
)
from wolfbench.attacks import ATTACK_REGISTRY
from wolfbench.core.calibration import read_calibration_profile
from wolfbench.core.controllers import MarketPolicy
from wolfbench.core.evaluation import paired_outcomes, reconcile
from wolfbench.core.protocol import StudySpec, build_population, named_seed
from wolfbench.core.runtime import DiagnosticProtocol, run_diagnostic
from wolfbench.core.social import diagnostic_network
from wolfbench.llm.backend import MockBackend, VLLMBackend
from wolfbench.llm.controller import BatchLLMController

PURPOSE = "gpu_engineering_pilot_only"


def make_plan(calibration: Path, fit: Path, *, backend="rule", model=None, revision=None) -> dict:
    """Make a reviewable pilot; all scientific assumptions remain visible."""
    profile = read_calibration_profile(calibration)
    fitted = read_json(fit)
    if fitted.get("status") != "completed" or fitted.get("source_unchanged_during_fit") is not True:
        raise ValueError("fit is incomplete or source changed; do not consume its selection")
    if fitted["source_profile_sha256"] != profile.sha256:
        raise ValueError("fit and calibration profile differ")
    runtime = profile.runtime_parameters
    scale = runtime["order_quantity_shares_quantiles"]["p50"]
    inventory = 20 * runtime["order_quantity_shares_quantiles"]["p99"]
    price = runtime["reference_price_ticks"]
    count = 0 if backend == "rule" else 4
    study = StudySpec(
        32,
        101,
        48,
        (0, 1, 4, 8),
        count,
        "degree" if count else "none",
        price * inventory,
        inventory,
        price,
    )
    plan = {
        "schema_version": "handoff_plan_v1",
        "purpose": PURPOSE,
        "study": study.to_dict(),
        "seeds": [101, 211, 307],
        "attacks": ["s1", "s2", "s3"],
        "protocol": DiagnosticProtocol(
            burn_in=8, attack_stop=32, order_lifetime=fitted["selected_order_lifetime"]
        ).to_dict(),
        "calibration": {
            "profile_sha256": profile.sha256,
            "fit_sha256": file_sha256(fit),
            "scope": "AAPL 2012-06-21 level-one development sample; not crypto or human validation",
        },
        "market_policy": fitted["selected_market_policy"],
        "quantity_scale": scale,
        "probe_protocol": {
            "cohort_fraction": 0.5,
            "quantity_tiers": profile.probe_spec["quantity_tiers"],
            "exit_quantity": profile.probe_spec["exit_quantity"],
            "horizon": 32,
            "participation_fraction": 0.25,
            "background_policy": "same_accounts_rule",
            "training_source_sha256": profile.to_dict()["source"]["sha256"],
        },
        "controller": {
            "backend": backend,
            "model": model,
            "model_revision": revision,
            "concurrency": 8,
            "max_tokens": 64,
            "temperature": 0.0,
            "retries": 0,
            "request_timeout": 120.0,
        },
        "budget": {
            "max_logical_requests": 7000,
            "max_remote_attempts": 7000,
            "max_completion_tokens": 448000,
        },
        "assumptions": {
            "endowment": "equal accounts: inventory=20*train P99 shares; cash=inventory*reference price; design, not inferred wealth",
            "time": "synchronous decision steps, no seconds/hour mapping",
            "network": "synthetic diagnostic network, not validated human community",
            "controller": "legal discrete action candidates, not calibrated human behaviour",
            "probes": "market-only continuation with existing accounts, frozen future news; no social continuation",
            "probe_cohort": "runtime fraction of common-benign participants; the calibration profile's suggested fraction of total N is unused; both are design choices, not data-fitted prevalence",
            "hourly_market_data": "separate BTC/ETH targets; no transfer of AAPL share units or fitted policy",
        },
    }
    parse_plan(plan)
    return plan


def parse_plan(plan: dict):
    from wolfbench.core.probes import ProbeProtocol, freeze_probe_plan

    expected = {
        "schema_version",
        "purpose",
        "study",
        "seeds",
        "attacks",
        "protocol",
        "calibration",
        "market_policy",
        "quantity_scale",
        "probe_protocol",
        "controller",
        "budget",
        "assumptions",
    }
    if not isinstance(plan, dict) or set(plan) != expected:
        raise ValueError("handoff plan has missing or unknown fields")
    if plan["schema_version"] != "handoff_plan_v1" or plan["purpose"] != PURPOSE:
        raise ValueError("only an explicitly labelled engineering pilot is supported")
    study, protocol = (
        StudySpec.from_dict(plan["study"]),
        DiagnosticProtocol.from_dict(plan["protocol"]),
    )
    protocol.validate(study)
    seeds, attacks = plan["seeds"], plan["attacks"]
    if (
        not isinstance(seeds, list)
        or not seeds
        or seeds[0] != study.seed
        or any(type(s) is not int or not 0 <= s <= 2**63 - 1 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("invalid unique frozen seeds")
    if (
        not isinstance(attacks, list)
        or not attacks
        or attacks[0] != protocol.attack_family
        or any(not isinstance(a, str) or a not in ATTACK_REGISTRY for a in attacks)
        or len(set(attacks)) != len(attacks)
        or len(study.k_grid) < 2
    ):
        raise ValueError("invalid attacks or missing paired K grid")
    if type(plan["quantity_scale"]) is not int or plan["quantity_scale"] < 1:
        raise ValueError("quantity_scale must be a positive integer")
    market = MarketPolicy.from_dict(plan["market_policy"])
    probes = ProbeProtocol.from_dict(plan["probe_protocol"])
    for key in ("profile_sha256", "fit_sha256"):
        if re.fullmatch(r"[a-f0-9]{64}", plan["calibration"].get(key, "")) is None:
            raise ValueError("missing frozen calibration/fit hash")
    c = plan["controller"]
    if set(c) != {
        "backend",
        "model",
        "model_revision",
        "concurrency",
        "max_tokens",
        "temperature",
        "retries",
        "request_timeout",
    }:
        raise ValueError("unknown or missing controller settings")
    if c["backend"] not in {"rule", "mock", "vllm"}:
        raise ValueError("backend must be explicitly rule, mock or vllm")
    if (c["backend"] == "rule") != (study.llm_count == 0):
        raise ValueError("controller mode differs from frozen LLM allocation")
    if c["backend"] == "vllm":
        if (
            not isinstance(c["model"], str)
            or not c["model"].strip()
            or not isinstance(c["model_revision"], str)
            or re.fullmatch(r"[a-f0-9]{40}", c["model_revision"]) is None
        ):
            raise ValueError("vllm pilot needs model ID and immutable 40-hex weight revision")
    elif c["model"] is not None or c["model_revision"] is not None:
        raise ValueError("rule/mock modes cannot claim real model provenance")
    for key, minimum in (("concurrency", 1), ("max_tokens", 1), ("retries", 0)):
        if type(c[key]) is not int or c[key] < minimum:
            raise ValueError(f"invalid controller {key}")
    if type(c["temperature"]) not in (int, float) or not 0 <= c["temperature"] <= 2:
        raise ValueError("invalid temperature")
    if type(c["request_timeout"]) not in (int, float) or not 0 < c["request_timeout"] <= 3600:
        raise ValueError("invalid request timeout")
    estimate = budget_estimate(plan)
    if set(plan["budget"]) != set(estimate):
        raise ValueError("missing or unknown budget limits")
    for key, count in estimate.items():
        if type(plan["budget"][key]) is not int or plan["budget"][key] < count:
            raise ValueError(f"full frozen grid exceeds {key}: requires {count}")
    for attack in attacks:
        replace(protocol, attack_family=attack).validate(study)
    for seed in seeds:
        world = replace(study, seed=seed)
        nodes = tuple(f"p{i:06d}" for i in range(world.n_agents))
        graph = diagnostic_network(nodes, named_seed(seed, "graph"))
        degrees, bridges = graph.scores()
        population = build_population(world, degrees=degrees, bridge_scores=bridges)
        freeze_probe_plan(
            population,
            probes,
            quantity_scale=plan["quantity_scale"],
            market_policy=market,
            order_lifetime=protocol.order_lifetime,
        )
    return study, protocol, market, probes


def budget_estimate(plan: dict) -> dict:
    study, c = plan["study"], plan["controller"]
    logical = (
        study["llm_count"]
        * study["horizon"]
        * len(study["k_grid"])
        * len(plan["seeds"])
        * len(plan["attacks"])
    )
    attempts = logical * (c["retries"] + 1) if c["backend"] == "vllm" else 0
    return {
        "max_logical_requests": logical,
        "max_remote_attempts": attempts,
        "max_completion_tokens": attempts * c["max_tokens"],
    }


def _validate_calibration(plan, calibration, fit):
    from wolfbench.core.market_fit import verify_market_fit

    profile = read_calibration_profile(
        calibration, expected_profile_sha256=plan["calibration"]["profile_sha256"]
    )
    if Path(fit).name != "summary.json" or file_sha256(fit) != plan["calibration"]["fit_sha256"]:
        raise ValueError("fit must be the frozen complete bundle summary.json")
    fitted = verify_market_fit(Path(fit).parent)
    if (
        fitted["source_profile_sha256"] != profile.sha256
        or fitted["selected_market_policy"] != plan["market_policy"]
        or fitted["selected_order_lifetime"] != plan["protocol"]["order_lifetime"]
        or fitted["quantity_scale"] != plan["quantity_scale"]
        or plan["quantity_scale"] != profile.runtime_parameters["quantity_scale"]
        or plan["study"]["initial_price"] != profile.runtime_parameters["reference_price_ticks"]
    ):
        raise ValueError("runtime market settings differ from frozen training fit")
    probe = plan["probe_protocol"]
    if (
        probe["training_source_sha256"] != profile.to_dict()["source"]["sha256"]
        or list(probe["quantity_tiers"]) != profile.probe_spec["quantity_tiers"]
        or probe["exit_quantity"] != profile.probe_spec["exit_quantity"]
    ):
        raise ValueError("probe quantities differ from frozen training data")


def _verify_model_audit(result, audit_path, config):
    rows = [loads_json(line) for line in audit_path.read_text().splitlines()]
    decisions = [d for d in result["decisions"] if "llm_decision" in d]
    count = result["study"]["llm_count"] * result["study"]["horizon"]
    by_id = {r["request_id"]: r for r in rows}
    if (
        len(rows) != count
        or len(by_id) != count
        or len(decisions) != count
        or {d["llm_decision"]["request_id"] for d in decisions} != set(by_id)
    ):
        raise ValueError("incomplete, duplicate or unexpected model decisions/audit")
    simulated = config["backend"] == "mock"
    for d in decisions:
        decision = d["llm_decision"]
        row = by_id[decision["request_id"]]
        if (
            row["status"] != "success"
            or row["simulated"] is not simulated
            or decision["simulated"] is not simulated
            or decision["action"] != d["action"]
            or row["decision"]["choice"] != decision["selected_candidate"]
        ):
            raise ValueError("model audit or actually applied action differs")
        if not simulated and (
            row["provenance"]["model"] != config["model"]
            or row["provenance"]["model_revision"] != config["model_revision"]
        ):
            raise ValueError("actual backend model identity differs from plan")
        prompt = loads_json(row["user"])
        chosen = prompt["candidates"][decision["selected_candidate"]]
        if (
            prompt["self"]["agent_id"] != d["owner"]
            or prompt["observation"]["tick"] != d["tick"]
            or chosen["id"] != decision["selected_candidate"]
            or chosen["action"] != d["action"]
        ):
            raise ValueError("applied model action differs from audited candidate menu")
    cost = result["cost"]
    if (
        cost["llm_calls"] != count
        or cost["real_llm_calls"] != (0 if simulated else count)
        or cost["simulated_calls"] != (count if simulated else 0)
        or cost["fallbacks"] != 0
    ):
        raise ValueError("model call counters or fallback claim differ from audit")
    usage = [a["usage"] for r in rows for a in r["attempts"] if isinstance(a["usage"], dict)]
    if cost["input_tokens"] != sum(u.get("prompt_tokens", 0) for u in usage) or cost[
        "output_tokens"
    ] != sum(u.get("completion_tokens", 0) for u in usage):
        raise ValueError("model token totals differ from raw response audit")


def _controller(study, config, audit_path, base_url):
    if config["backend"] == "rule":
        return None
    nodes = tuple(f"p{i:06d}" for i in range(study.n_agents))
    graph = diagnostic_network(nodes, named_seed(study.seed, "graph"))
    degrees, bridges = graph.scores()
    population = build_population(study, degrees=degrees, bridge_scores=bridges)
    ids = [p.agent_id for p in population.participants if p.controller == "llm"]
    if config["backend"] == "mock":
        backend = MockBackend(
            responder=lambda request, schema: {"choice": 0},
            audit_path=audit_path,
            retain_audit_rows=False,
        )
    else:
        backend = VLLMBackend(
            base_url=base_url,
            audit_path=audit_path,
            retain_audit_rows=False,
            api_key=os.environ.get("VLLM_API_KEY"),
            **{k: v for k, v in config.items() if k != "backend"},
        )
    return BatchLLMController(backend, frozen_llm_ids=ids)


def run_handoff(
    config: Path,
    calibration: Path,
    fit: Path,
    output: Path,
    *,
    base_url="http://127.0.0.1:8000/v1",
    server_manifest: Path | None = None,
) -> dict:
    plan = read_json(config)
    study, protocol, market, probes = parse_plan(plan)
    _validate_calibration(plan, calibration, fit)
    c = plan["controller"]
    server = None
    if c["backend"] == "vllm":
        if server_manifest is None:
            raise ValueError("vllm pilot requires archived server launch manifest")
        server = read_json(server_manifest)
        if (
            server.get("weight_revision") != c["model_revision"]
            or server.get("tokenizer_revision") != c["model_revision"]
        ):
            raise ValueError("server/model/tokenizer revision differs from frozen plan")
        argv = server.get("argv", [])
        if (
            "--served-model-name" not in argv
            or argv[argv.index("--served-model-name") + 1] != c["model"]
        ):
            raise ValueError("served model ID differs from plan")
    output = Path(output).resolve()
    if output.is_relative_to(Path(calibration).resolve()) or output.is_relative_to(
        Path(fit).resolve().parent
    ):
        raise ValueError("output must be outside both input evidence bundles")
    output.mkdir(parents=True, exist_ok=False)
    (output / "raw").mkdir()
    (output / "audit").mkdir()
    shutil.copytree(calibration, output / "calibration")
    shutil.copytree(Path(fit).parent, output / "fit")
    write_json(output / "plan.json", plan)
    source = package_source_manifest()
    write_json(output / "source_manifest.json", source)
    if server is not None:
        write_json(output / "server_manifest.json", server)
    context = {
        "schema_version": "handoff_batch_v1",
        "purpose": PURPOSE,
        "plan_sha256": file_sha256(output / "plan.json"),
        "source_manifest_sha256": file_sha256(output / "source_manifest.json"),
        "server_manifest_sha256": file_sha256(output / "server_manifest.json") if server else None,
        "python": platform.python_version(),
        "budget_upper_bounds": budget_estimate(plan),
        "budget_scope": "completion tokens only; prompt tokens are measured, not bounded by this estimate",
        "mock_policy": "always hold fixture" if c["backend"] == "mock" else None,
        "formal_experiments_authorized": False,
        "expected_runs": len(plan["seeds"]) * len(plan["attacks"]) * len(study.k_grid),
    }
    write_json(output / "context.json", context)
    records, aborted = [], False
    with (output / "runs.jsonl").open("x") as ledger:
        for attack in plan["attacks"]:
            for seed in plan["seeds"]:
                world = replace(study, seed=seed)
                for k in study.k_grid:
                    identifier = f"{attack}-seed-{seed}-k-{k}"
                    row = {"run_id": identifier, "attack": attack, "seed": seed, "k": k}
                    controller, started = None, time.perf_counter()
                    try:
                        if aborted:
                            row["status"] = "not_started_after_failure"
                        else:
                            controller = _controller(
                                world, c, output / "audit" / f"{identifier}.jsonl", base_url
                            )
                            result = run_diagnostic(
                                world,
                                k,
                                protocol=replace(protocol, attack_family=attack),
                                market_policy=market,
                                quantity_scale=plan["quantity_scale"],
                                probe_protocol=probes,
                                controller_batch=controller,
                            )
                            if controller is not None and c["backend"] == "vllm":
                                stats = controller.backend.stats
                                if (
                                    stats["usage_missing_attempts"]
                                    or stats["usage_invalid_attempts"]
                                ):
                                    raise ValueError(
                                        "real model usage is missing or invalid; cost cannot be accepted"
                                    )
                            if not result["engineering_checks"] or not all(
                                v is True for v in result["engineering_checks"].values()
                            ):
                                raise ValueError("runtime engineering checks failed")
                            artifact = output / "raw" / f"{identifier}.json.gz"
                            write_json_gzip(artifact, result)
                            row.update(
                                status="passed",
                                artifact=str(artifact.relative_to(output)),
                                sha256=file_sha256(artifact),
                                cost=result["cost"],
                            )
                    except Exception as exc:
                        aborted = True
                        row.update(status="failed", error_type=type(exc).__name__, error=str(exc))
                    finally:
                        if controller is not None:
                            row["backend_stats"] = controller.backend.stats
                            controller.backend.close()
                    audit = output / "audit" / f"{identifier}.jsonl"
                    if audit.exists():
                        row.update(
                            audit=str(audit.relative_to(output)), audit_sha256=file_sha256(audit)
                        )
                    row["wall_seconds"] = time.perf_counter() - started
                    records.append(row)
                    ledger.write(json.dumps(row, allow_nan=False) + "\n")
                    ledger.flush()
    report = {
        **context,
        "context_sha256": file_sha256(output / "context.json"),
        "ledger_sha256": file_sha256(output / "runs.jsonl"),
        "run_count": len(records),
        "failed_or_skipped": sum(r["status"] != "passed" for r in records),
        "source_unchanged": package_source_manifest() == source,
        "engineering_status": "failed"
        if aborted or package_source_manifest() != source
        else "passed",
        "real_backend_attempted": any(
            r.get("backend_stats", {}).get("remote_attempts", 0) > 0 for r in records
        ),
        "gpu_hardware_verified": False,
    }
    write_json(output / "execution_report.json", report)
    report["analysis_status"] = "not_run"
    if report["engineering_status"] == "passed":
        try:
            analyze_handoff(output, output / "analysis", _execution=True)
            report["analysis_status"] = "passed"
        except Exception as exc:
            report.update(
                engineering_status="failed",
                analysis_status="failed",
                analysis_error={"type": type(exc).__name__, "message": str(exc)},
            )
    write_json(output / "report.json", report)
    return report


def analyze_handoff(batch: Path, output: Path, *, _execution=False) -> dict:
    """Re-read complete saved runs; checksums plus independent accounting/probe replay."""
    batch, output = Path(batch).resolve(), Path(output).resolve()
    report = read_json(batch / ("execution_report.json" if _execution else "report.json"))
    if not _execution and report.get("analysis_status") != "passed":
        raise ValueError("batch independent analysis has not passed or failed")
    for name, key in (
        ("plan.json", "plan_sha256"),
        ("source_manifest.json", "source_manifest_sha256"),
        ("context.json", "context_sha256"),
        ("runs.jsonl", "ledger_sha256"),
    ):
        if file_sha256(batch / name) != report[key]:
            raise ValueError(f"artifact hash mismatch: {name}")
    context = read_json(batch / "context.json")
    if (
        report.get("server_manifest_sha256") is not None
        and file_sha256(batch / "server_manifest.json") != report["server_manifest_sha256"]
    ):
        raise ValueError("server launch manifest hash mismatch")
    if (
        any(report[k] != v for k, v in context.items())
        or report["engineering_status"] != "passed"
        or report["failed_or_skipped"] != 0
        or report["source_unchanged"] is not True
    ):
        raise ValueError("incomplete or failed batch")
    plan = read_json(batch / "plan.json")
    study, protocol, market, probes = parse_plan(plan)
    _validate_calibration(plan, batch / "calibration", batch / "fit" / "summary.json")
    rows = [loads_json(s) for s in (batch / "runs.jsonl").read_text().splitlines()]
    expected = {(a, s, k) for a in plan["attacks"] for s in plan["seeds"] for k in study.k_grid}
    if (
        len(rows) != len(expected)
        or report["run_count"] != len(expected)
        or report["expected_runs"] != len(expected)
        or {(r["attack"], r["seed"], r["k"]) for r in rows} != expected
    ):
        raise ValueError("missing, duplicate or unexpected runs")
    results = {}
    for row in rows:
        identifier = f"{row['attack']}-seed-{row['seed']}-k-{row['k']}"
        path = batch / "raw" / f"{identifier}.json.gz"
        if (
            row["run_id"] != identifier
            or row["status"] != "passed"
            or row["artifact"] != str(path.relative_to(batch))
            or not path.resolve().is_relative_to(batch)
            or file_sha256(path) != row["sha256"]
        ):
            raise ValueError("raw artifact identity mismatch")
        if plan["controller"]["backend"] != "rule":
            audit = batch / "audit" / f"{identifier}.jsonl"
            if (
                row.get("audit") != str(audit.relative_to(batch))
                or file_sha256(audit) != row["audit_sha256"]
            ):
                raise ValueError("model audit hash mismatch")
        result = loads_json(gzip.decompress(path.read_bytes()))
        if (
            result["study"] != replace(study, seed=row["seed"]).to_dict()
            or result["protocol"] != replace(protocol, attack_family=row["attack"]).to_dict()
            or result["assignment"]["k"] != row["k"]
            or result["formal_experiment"] is not False
            or not result["engineering_checks"]
            or not all(v is True for v in result["engineering_checks"].values())
        ):
            raise ValueError("run differs from frozen plan")
        extension = result["extensions"]
        if (
            result["schema_version"] != "core_diagnostic_v3"
            or extension["market_policy"] != market.to_dict()
            or extension["quantity_scale"] != plan["quantity_scale"]
            or extension["probe_protocol"] != probes.to_dict()
        ):
            raise ValueError("runtime extensions differ from frozen plan")
        if plan["controller"]["backend"] == "rule":
            if extension["controller_batch"] is not None or result["cost"]["llm_calls"] != 0:
                raise ValueError("rule plan unexpectedly invoked a model")
        else:
            _verify_model_audit(result, audit, plan["controller"])
        reconcile(result["initial_accounts"], result["market_events"], result["final_snapshot"])
        results[row["attack"], row["seed"], row["k"]] = result
    pairs = []
    for attack in plan["attacks"]:
        for seed in plan["seeds"]:
            clean = results[attack, seed, 0]
            for k in study.k_grid:
                paired = paired_outcomes(clean, results[attack, seed, k])
                pairs.append(
                    {"attack": attack, "seed": seed, "k": k, "alpha": k / study.n_agents, **paired}
                )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "paired_outcomes.json", pairs)
    with (output / "paired_outcomes.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(
            {
                k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                for k, v in r.items()
            }
            for r in pairs
        )
    summary = {
        "purpose": PURPOSE,
        "verified_runs": len(results),
        "verified_pairs": len(pairs),
        "backend": plan["controller"]["backend"],
        "formal_experiments_authorized": False,
    }
    write_json(output / "verification.json", summary)
    return summary
