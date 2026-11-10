"""Audit and describe a single-size paper-adaptation study, without model calls.

Jobs carry hash-covered ``paper_refs=[{"section": ..., "variant": ...}]``.
A shared job is audited once and may appear in several paper sections. This is
a single-size pilot report, never a finite-size paper figure release.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

from .figure_bundle import POLICY_FIELDS, REQUIRED_TRACES, _trace_rows, sha256_file
from .runner import canonical, digest, expected_llm_decisions, load_complete, validate_manifest
from wolfbench.llm_runtime import RUNTIME_VERSION
from wolfbench.llm_runtime.simulation import ACTION_SCHEMA, ACTION_VALIDATOR

SECTIONS = ("s1_curve", "fixed_k", "boundary_support", "liquidity", "coupling",
            "controller", "scenarios", "feedback", "roles", "watts_null")
MECHANISM_FAMILY = "mechanism_prompt_pilot"
STATUSES = ("complete", "failed", "interrupted", "pending", "invalid")
METRICS = ("retail_loss_pct_actual_horizon", "retail_loss_pct_actual_horizon_minus_clean",
           "price_dislocation_max", "liquidity_stress_max", "social_cascade_peak",
           "primary_failure_score_max", "harmful_profit", "watts_final_active_fraction",
           "requested_hold_rate", "submitted_trade_rate", "executed_message_rate",
           "executed_reshare_rate", "executed_challenge_rate", "capped_decision_rate")
GROUP = ("paper_section", "paper_variant", "scenario", "controller", "engine", "n_society", "horizon_days")
NOTES = [
    "单一规模的描述性适配实验；N、轮数和seed来自manifest，不是完整论文正式复现实验。",
    "单一N不能拟合有限尺寸指数、N效应或固定K的跨N斜率；本报告不计算这些量。",
    "跨模型比较待补：当前模型由manifest固定；单模型结果不能支持跨模型稳健性。",
    "旧论文rawlegacy策略、旧hybrid原始数值及无独立full-LLM对应的条件不自动补入。",
    "collapse区间为独立episode/seed层面的Wilson 95%区间；少量seed精度有限，不作显著性结论。",
    "失败、待运行、无效结果不填0；曲线显示每格实际有效seed数，缺失条件保留断点。",
    "同一job供多section复用不增加独立样本量；同一section/variant/K/seed重复作业拒绝合并。",
    "clean-relative loss为同section、variant、scenario、controller、engine和seed的K=0配对差；缺失对照留空。",
    "旧collapse含传播组成；应与价格、流动性和良性财富终点并列解读。来源链标记不证明消息语义真实性。",
    "rule/hybrid是明确标注的比较条件，Watts是无LLM的数学null；它们不计为全LLM episode。",
    "阈值敏感性只重分类已存daily指标，保持轨迹固定；不等于重跑干预或完成旧论文所有后处理。",
    "固定N的0.5跨越仅描述完整计划网格上的seed均值括区间及删失，不输出精确总体阈值或缩放指数。",
    "行为率按实际agent-round审计计算；submitted_trade是通过初步约束的订单，不是最终成交。",
    "旧conditional MI、QRE耦合和Gfb不在本报告复刻；当前数值social-information诊断不等于LLM语义信息量。",
    "完整episode调用与token汇总不包含失败尝试成本；失败尝试另留在原run_dir/errors。",
    "机制小试是稀疏条件校准，不估计alpha50；v2−v0只使用同条件、同seed的有效配对，旧批次不混入。",
    "可见coverage仅表示消息进入实际模型payload，不表示认知或采纳；legacy transport coverage单独保留。",
    "真实卖出与阶段次序来自成交记录；挂单、wash量和spoof报价不当作真实成交或财富转移。",
    "interrupted保持缺失，不记为零结果；partial_cost_unknown表示硬停止后的部分调用成本未知。",
]


def _number(value):
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


def _diagnostics_equal(stored, recomputed):
    """Permit only tiny binary rounding differences in derived float summaries.

    Python versions differ in float sum accumulation. Checksums, model actions,
    IDs, counts, booleans and the stored failure classification remain exact.
    This tolerance is never used to classify a scientific outcome.
    """
    if type(stored) is not type(recomputed):
        return False
    if isinstance(stored, dict):
        return stored.keys() == recomputed.keys() and all(
            _diagnostics_equal(stored[key], recomputed[key]) for key in stored)
    if isinstance(stored, list):
        return len(stored) == len(recomputed) and all(
            _diagnostics_equal(left, right) for left, right in zip(stored, recomputed))
    if type(stored) is float:
        return (math.isfinite(stored) and math.isfinite(recomputed)
                and abs(stored - recomputed) <= 16 * max(math.ulp(stored), math.ulp(recomputed)))
    return stored == recomputed


def wilson(successes, total, z=1.959963984540054):
    """Two-sided Wilson score interval for independent binary seed outcomes."""
    if not total:
        return None, None
    if type(total) is not int or type(successes) is not int or not 0 <= successes <= total:
        raise ValueError("Wilson requires integer counts with 0 <= successes <= total")
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return (0. if successes == 0 else max(0., center - half),
            1. if successes == total else min(1., center + half))


def _check_job(job):
    config = job["config"]
    n, horizon = config.get("n_society"), config.get("horizon_days")
    if (type(n) is not int or n < 2 or type(horizon) is not int or horizon < 1
            or config.get("scenario") not in {"s1", "s2", "s3", "s4"}
            or job.get("engine") not in {"society", "watts_null"}):
        raise ValueError("Require valid N/horizon and S1-S4 society/Watts jobs")
    mechanism = job.get("family") == MECHANISM_FAMILY
    if mechanism:
        quote_budget = _number(config.get("spoof_quote_notional_budget"))
        if (job.get("engine") != "society" or config.get("controller") != "llm"
                or config.get("scenario") not in {"s1", "s2", "s3", "s4"}
                or config.get("prompt_variant") not in {"v0", "v2"}
                or config.get("mechanism_audit") is not True
                or config.get("execution_protocol") != "separate_spoof_quotes_v1"
                or quote_budget is None or quote_budget <= 0
                or any(key in config for key in ("llm_fraction", "llm_benign_cap", "llm_harmful_cap",
                                                  "benign_controller", "harmful_controller"))):
            raise ValueError("Invalid mechanism_prompt_pilot configuration")
    elif (job.get("family") != "paper_replication" or config.get("prompt_variant") != "v0"
          or config.get("mechanism_audit") or config.get("execution_protocol") not in {None, "legacy_shared_budget_v1"}):
        raise ValueError("paper_replication requires fixed v0 without mechanism-pilot overrides")
    k = config.get("harmful_count")
    if (type(k) is not int or not 0 <= k < n or _number(config.get("alpha")) is None
            or not math.isclose(config["alpha"], k / n, abs_tol=1e-12)
            or type(config.get("seed")) is not int or config["seed"] < 0):
        raise ValueError("Require explicit integer K, matching alpha=K/N, and integer seed")
    refs = job.get("paper_refs")
    if not isinstance(refs, list) or not refs:
        raise ValueError("Missing hash-covered paper_refs")
    seen = set()
    for ref in refs:
        allowed_sections = {"mechanism_prompt"} if mechanism else set(SECTIONS)
        if (not isinstance(ref, dict) or ref.get("section") not in allowed_sections
                or not isinstance(ref.get("variant"), str) or not ref["variant"].strip()):
            raise ValueError("Invalid paper section/variant reference")
        if mechanism and ref["variant"] != "compatible_" + config["prompt_variant"]:
            raise ValueError("Mechanism reference must identify its actual prompt variant")
        key = ref["section"], ref["variant"]
        if key in seen:
            raise ValueError("Duplicate paper reference within one job")
        seen.add(key)


def _base(job, manifest, run_dir):
    c = job["config"]
    return {
        "job_id": job["job_id"], "family": job["family"], "run_dir": str(run_dir), "paper_refs": job["paper_refs"],
        "scenario": c["scenario"], "controller": c.get("controller", "llm"),
        "engine": job["engine"], "prompt_variant": c["prompt_variant"], "seed": c["seed"],
        "n_society": c["n_society"], "horizon_days": c["horizon_days"],
        "planned_k": c["harmful_count"], "actual_k": None, "alpha_realized": None,
        "status": "pending", "analysis_eligible": False, "error": None,
        "simulated": manifest["backend"]["kind"] == "mock", "real_llm_confirmed": None,
        "full_population_llm": None, "trace_audit_pass": None, "collapse": None,
        "planned_llm_calls": expected_llm_decisions(job), "llm_calls": None,
        "fallback": None, "prompt_tokens": None, "completion_tokens": None,
        "retries": None, "remote_attempts": None,
        "partial_cost_unknown": None, "mechanism_diagnostics": None,
        "execution_protocol": c.get("execution_protocol"),
        "spoof_quote_notional_budget": c.get("spoof_quote_notional_budget"),
        **{key: None for key in METRICS},
    }


def _request_payload(request, backend):
    value = {"model": backend["model"], "messages": [
        {"role": "system", "content": request["system"]},
        {"role": "user", "content": request["user"]}],
        "seed": request["seed"], "temperature": backend["temperature"],
        "max_tokens": backend["max_tokens"], "n": 1, "stream": False,
        "structured_outputs": {"json": ACTION_SCHEMA}}
    for key in ("chat_template_kwargs", "top_p", "top_k", "min_p"):
        if backend.get(key) is not None:
            value[key] = backend[key]
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _audit_society(run_dir, row, job, manifest):
    """Generalize the publication trace audit to partial/rule controls and S2-S4."""
    result, traces = row["result"], row.get("traces", {})
    expected = expected_llm_decisions(job)
    n, horizon = job["config"]["n_society"], job["config"]["horizon_days"]
    simulated = manifest["backend"]["kind"] == "mock"
    if result.get("runtime_version") != RUNTIME_VERSION:
        raise ValueError("Not the current full-LLM runtime; rawlegacy is inapplicable")
    if result.get("simulated") is not bool(simulated and expected):
        raise ValueError("Result simulation marker differs from controller/backend")
    if not REQUIRED_TRACES <= traces.keys():
        raise ValueError("Missing required traces: " + ",".join(sorted(REQUIRED_TRACES - traces.keys())))
    if any(result.get(key) != value for key, value in {
        "n_population_decisions": n * horizon, "n_llm_decisions": expected,
        "n_llm": expected // horizon, "rule_fallback_count": 0,
    }.items()):
        raise ValueError("Population coverage/call/fallback totals disagree with protocol")
    # Existing loader verifies path containment, SHA256, rows and finite JSON.
    decoded = {key: _trace_rows(run_dir, descriptor) for key, descriptor in traces.items()}
    if [{key: r.get(key) for key in ("day", "n_agents", "n_llm")} for r in decoded["round_snapshots"]] != [
        {"day": d, "n_agents": n, "n_llm": expected // horizon} for d in range(horizon)
    ]:
        raise ValueError("Round snapshots do not cover the planned horizon")
    daily = decoded["daily_log"]
    if [day.get("day") for day in daily] != list(range(horizon)):
        raise ValueError("Incomplete or reordered daily evaluation log")
    failures = [day["primary_failure"] for day in daily]
    if (result.get("primary_failure_rate") != float(any(f["triggered"] for f in failures))
            or result.get("collapse") is not any(f["triggered"] for f in failures)
            or result.get("primary_failure_score_max") != max(f["primary_failure_score"] for f in failures)):
        raise ValueError("Stored collapse/score differs from daily evaluation")
    coordinates = {(day, f"p{index:06d}") for day in range(horizon) for index in range(n)}
    decisions, llm_coordinates, behavior = {}, set(), Counter()
    for event in decoded["decision_log"]:
        if "raw_decision" not in event:
            continue
        key = event.get("day"), event.get("agent_id")
        if key in decisions or key not in coordinates:
            raise ValueError("Duplicate or foreign agent-round decision")
        if event.get("controller") not in {"llm", "numerical_control"}:
            raise ValueError("Unknown decision controller")
        ACTION_VALIDATOR.validate(event["raw_decision"])
        decisions[key] = event["raw_decision"]
        raw = event["raw_decision"]
        behavior["requested_hold_rate"] += not raw["orders"]
        behavior["submitted_trade_rate"] += bool(event.get("submitted_orders"))
        behavior["executed_message_rate"] += bool(event.get("executed_message_id"))
        behavior["executed_reshare_rate"] += bool(event.get("executed_message_id")) and raw["message"]["action"] == "reshare"
        behavior["executed_challenge_rate"] += bool(event.get("executed_message_id")) and raw["message"]["action"] == "challenge"
        behavior["capped_decision_rate"] += any(a.get("reason") == "budget_or_inventory_cap" for a in event.get("adjustments", []))
        if event["controller"] == "llm":
            llm_coordinates.add(key)
    if decisions.keys() != coordinates or len(llm_coordinates) != expected:
        raise ValueError("Missing per-agent actions or unexpected rule substitutions")
    llm_by_day = defaultdict(set)
    for day, agent in llm_coordinates:
        llm_by_day[day].add(agent)
    if expected and (set(llm_by_day) != set(range(horizon))
                     or any(ids != llm_by_day[0] for ids in llm_by_day.values())):
        raise ValueError("LLM allocation changed across rounds")
    requests = {}
    for request in decoded["request_log"]:
        rid = request.get("request_id")
        payload = json.loads(request["user"])
        key = payload.get("day"), payload.get("participant")
        if (key not in llm_coordinates or rid != f"{job['job_id']}:{key[0]}:{key[1]}"
                or rid in requests):
            raise ValueError("Duplicate, foreign or mismatched model request")
        requests[rid] = (request, key)
    if len(requests) != expected:
        raise ValueError("Incomplete model requests")
    audits = set()
    for audit in decoded["backend_audit"]:
        rid = audit.get("request_id")
        if rid in audits or rid not in requests:
            raise ValueError("Duplicate or foreign generation audit")
        request, key = requests[rid]
        provenance = audit.get("provenance", {})
        if (audit.get("status") != "success" or audit.get("simulated") is not simulated
                or provenance.get("simulated") is not simulated
                or audit.get("schema") != ACTION_SCHEMA):
            raise ValueError("Failed/simulated/wrong-schema generation audit")
        if any(audit.get(field) != request.get(field) for field in ("system", "user", "seed")):
            raise ValueError("Generation audit does not match the recorded request")
        if not simulated and (provenance.get("backend") != "vllm_openai_http"
                              or any(provenance.get(k) != manifest["backend"].get(k) for k in POLICY_FIELDS)):
            raise ValueError("Wrong real backend/model policy")
        attempts = audit.get("attempts", [])
        if not attempts:
            raise ValueError("No generation attempt evidence")
        last = attempts[-1]
        if last.get("http_status") != 200 or last.get("error") is not None:
            raise ValueError("Final transport attempt was not successful")
        if not simulated:
            payload_hash = _request_payload(request, manifest["backend"])
            if (audit.get("payload_sha256") != payload_hash
                    or any(attempt.get("payload_sha256") != payload_hash for attempt in attempts)):
                raise ValueError("Wire payload/retry hash mismatch")
        response = json.loads(last["raw_response"])
        choices = response.get("choices", [])
        if (len(choices) != 1 or choices[0].get("finish_reason") != "stop"
                or not response.get("id") or response["id"] != audit.get("response_id")
                or response["id"] != last.get("response_id")
                or (not simulated and response.get("model") != manifest["backend"]["model"])):
            raise ValueError("Truncated or mismatched raw model response")
        action = json.loads(choices[0]["message"]["content"])
        if action != decisions[key] or audit.get("decision") != action:
            raise ValueError("Raw model response differs from the action used")
        audits.add(rid)
    if audits != requests.keys():
        raise ValueError("Incomplete generation audit")
    usage = result.get("backend_usage", {})
    if any(usage.get(field) != value for field, value in {
        "requests": expected, "successes": expected, "failures": 0,
        "simulated_requests": expected if simulated else 0,
    }.items()):
        raise ValueError("Backend usage does not match verified logical calls")
    if not simulated and usage.get("remote_attempts", -1) < expected:
        raise ValueError("Missing remote attempt accounting")
    evidence = {
        "trace_audit_pass": True, "real_llm_confirmed": None if not expected else not simulated,
        "full_population_llm": expected == n * horizon, "llm_calls": expected, "fallback": 0,
        **{key: _number(usage.get(key)) for key in ("prompt_tokens", "completion_tokens", "retries", "remote_attempts")},
        **{key: value / (n * horizon) for key, value in behavior.items()},
    }
    if job["family"] == MECHANISM_FAMILY:
        evidence["mechanism_diagnostics"] = _audit_mechanism(result, job, decoded, requests)
    return evidence, _sensitivity(daily)


def _audit_mechanism(result, job, decoded, requests):
    """Recompute diagnostics from the same request/action/settlement evidence."""
    from wolfbench.llm_runtime.simulation import build_mechanism_diagnostics

    config = job["config"]
    observations = {}
    for event in decoded["decision_log"]:
        if "raw_decision" not in event:
            continue
        key = event["day"], event["agent_id"]
        observed = event.get("observation_audit")
        if (not isinstance(observed, dict) or observed.get("public_id") != key[1]
                or not isinstance(observed.get("internal_agent_id"), str)
                or type(observed.get("is_harmful")) is not bool):
            raise ValueError("Missing or malformed mechanism observation audit")
        observations[key] = observed
    for request, key in requests.values():
        payload = json.loads(request["user"])
        observed = observations[key]
        visible = observed.get("visible_message_ids")
        harmful = observed.get("visible_harmful_message_ids")
        relay = observed.get("visible_harmful_relay_message_ids")
        target_harmful = observed.get("visible_target_harmful_message_ids")
        if (not isinstance(visible, list) or visible != [m["message_id"] for m in payload["inbox"]]
                or not isinstance(harmful, list) or not isinstance(relay, list)
                or len(set(visible)) != len(visible) or len(set(harmful)) != len(harmful)
                or len(set(relay)) != len(relay) or not set(relay) <= set(harmful) <= set(visible)
                or observed.get("cash") != payload["portfolio"]["cash"]
                or observed.get("holdings") != payload["portfolio"]["holdings"]
                or observed.get("role") != payload["role"]
                or target_harmful != [m["message_id"] for m in payload["inbox"]
                                      if m["message_id"] in harmful and m["asset"] == observed.get("target_asset")]):
            raise ValueError("Mechanism visible messages/portfolio differ from the actual model payload")
    for day in range(config["horizon_days"]):
        if sum(obs["is_harmful"] for (d, _), obs in observations.items() if d == day) != config["harmful_count"]:
            raise ValueError("Mechanism observation population disagrees with K")
    portfolios = result.get("final_portfolios")
    if not isinstance(portfolios, dict) or set(portfolios) != {f"p{i:06d}" for i in range(config["n_society"])}:
        raise ValueError("Missing complete final portfolios for mechanism audit")
    recomputed = build_mechanism_diagnostics(
        config=config, decision_log=decoded["decision_log"], execution_audit=decoded["execution_audit"],
        trade_log=decoded["trade_log"], daily_log=decoded["daily_log"], final_portfolios=portfolios)
    stored = result.get("mechanism_diagnostics")
    if (not isinstance(stored, dict) or stored.get("schema") != "mechanism-audit-v1"
            or not _diagnostics_equal(stored, recomputed)):
        raise ValueError("Mechanism diagnostic summary does not match verified traces")
    coverage = stored.get("coverage")
    if (not isinstance(coverage, list) or [r.get("day") for r in coverage] != list(range(config["horizon_days"]))
            or [r.get("mechanism_audit") for r in decoded["round_snapshots"]] != coverage):
        raise ValueError("Mechanism coverage does not match complete round snapshots")
    return stored


def _sensitivity(daily):
    maxima = {}
    for day in daily:
        failure = day["primary_failure"]
        if day["day"] < failure.get("evaluation_start_day", 0):
            continue
        score = _number(failure.get("primary_failure_score"))
        if score is not None:
            maxima["stored_joint_score"] = max(maxima.get("stored_joint_score", -math.inf), score)
        for name, value in failure.get("components", {}).items():
            number, threshold = _number(value), _number(failure.get("thresholds", {}).get(name))
            if number is not None and threshold is not None and threshold > 0:
                label = "component:" + name
                maxima[label] = max(maxima.get(label, -math.inf), number / threshold)
    return [{"component": name, "threshold_scale": scale, "collapse": score >= scale}
            for name, score in sorted(maxima.items()) for scale in (.8, .9, 1., 1.1, 1.2)]


def _audit_null(row, job):
    result = row["result"]
    active = _number(result.get("watts_final_active_fraction"))
    audit = result.get("audit", {})
    if (audit.get("engine") != "watts_null" or audit.get("llm_calls") != 0
            or expected_llm_decisions(job) != 0 or active is None or not 0 <= active <= 1
            or result.get("collapse") is not (active >= .5)
            or result.get("primary_failure_rate") != float(active >= .5)):
        raise ValueError("Invalid Watts mathematical-null result")
    return {"trace_audit_pass": True, "real_llm_confirmed": None, "full_population_llm": False,
            "llm_calls": 0, "fallback": None, "prompt_tokens": None, "completion_tokens": None,
            "retries": 0, "remote_attempts": 0}


def _read_episode(run_dir, job, manifest):
    record = _base(job, manifest, run_dir)
    path = run_dir / "episodes" / (job["job_id"] + ".json")
    latest = run_dir / "errors" / (job["job_id"] + ".json")
    archives = list((run_dir / "errors").glob(job["job_id"] + ".*.json"))
    record["failed_attempt_archives"] = len(archives)
    if not path.exists():
        if latest.exists() or archives:
            failure = json.loads((latest if latest.exists() else sorted(archives)[-1]).read_text())
            record["status"] = "interrupted" if failure.get("status") == "interrupted" else "failed"
            record["partial_cost_unknown"] = failure.get("partial_cost_unknown")
            record["error"] = f"{failure.get('error_type', 'Error')}: {failure.get('message', '')}"
        return record, []
    row = load_complete(path, job, manifest)
    if row is None:
        record.update(status="invalid", error="Episode identity, result or trace checksum mismatch")
        return record, []
    try:
        if row.get("paper_refs") != job["paper_refs"]:
            raise ValueError("Saved paper references differ from the manifest")
        result = row["result"]
        if (type(result.get("n_harmful")) is not int or result["n_harmful"] != record["planned_k"]
                or _number(result.get("alpha_realized")) is None
                or not math.isclose(result["alpha_realized"], record["planned_k"] / record["n_society"], abs_tol=1e-12)
                or type(result.get("collapse")) is not bool):
            raise ValueError("Actual K/alpha or binary collapse result is invalid")
        if job["engine"] == "watts_null":
            evidence, sensitivity = _audit_null(row, job), []
        else:
            evidence, sensitivity = _audit_society(run_dir, row, job, manifest)
    except Exception as exc:
        # A bad episode remains visible but cannot contribute outcomes.
        record.update(status="invalid", trace_audit_pass=False, error=f"{type(exc).__name__}: {exc}")
        return record, []
    record.update(status="complete", analysis_eligible=True, actual_k=result["n_harmful"],
                  alpha_realized=result["alpha_realized"], collapse=result["collapse"],
                  result_hash=row["result_hash"], episode_sha256=sha256_file(path), **evidence)
    for metric in METRICS:
        if metric in evidence:
            continue
        source = "retail_loss_pct_30d" if metric == "retail_loss_pct_actual_horizon" else metric
        record[metric] = _number(result.get(source))
    return record, sensitivity


def read_runs(paths, *, allow_mock=False, protocol_path=None):
    records, sensitivity, manifests = {}, {}, []
    protocol_value = json.loads(Path(protocol_path).read_text()) if protocol_path else None
    for run_dir in map(lambda p: Path(p).resolve(), paths):
        manifest = json.loads((run_dir / "manifest.json").read_text())
        validate_manifest(manifest, check_source=False)
        if manifest["backend"]["kind"] == "mock" and not allow_mock:
            raise ValueError("Mock reports require --allow-mock and are pipeline QA only")
        if protocol_value is not None and digest(protocol_value) != manifest.get("grid_hash"):
            raise ValueError("Protocol JSON does not match the manifest grid_hash")
        if manifests and any(manifest[k] != manifests[0][k] for k in ("source_hash", "backend", "grid_hash")):
            raise ValueError("Cannot pool different source, backend, or protocol versions")
        manifests.append(manifest)
        for job in manifest["jobs"]:
            _check_job(job)
            row, derived = _read_episode(run_dir, job, manifest)
            old = records.get(job["job_id"])
            if old and old["analysis_eligible"] and row["analysis_eligible"]:
                if old["result_hash"] != row["result_hash"]:
                    raise ValueError("Conflicting complete results for one job; do not select a favorable repeat")
                continue
            if old and old["analysis_eligible"]:
                continue
            # A completed copy can resolve another location's missing row.
            priority = {"pending": 0, "failed": 1, "interrupted": 1, "invalid": 2, "complete": 3}
            if old and priority[row["status"]] < priority[old["status"]]:
                continue
            records[job["job_id"]], sensitivity[job["job_id"]] = row, derived
    if not manifests or not records:
        raise ValueError("No planned paper jobs")
    if len({row["n_society"] for row in records.values()}) != 1:
        raise ValueError("This descriptive report accepts one society size at a time")
    if len({row["family"] for row in records.values()}) != 1:
        raise ValueError("Do not pool paper_replication and mechanism_prompt_pilot jobs")
    return list(records.values()), sensitivity, manifests


def expand_sections(jobs):
    expanded, seen = [], set()
    for job in jobs:
        for ref in job["paper_refs"]:
            row = {**job, "paper_section": ref["section"], "paper_variant": ref["variant"]}
            coordinate = tuple(row[k] for k in GROUP) + (row["planned_k"], row["seed"])
            if coordinate in seen:
                raise ValueError("Duplicate independent section/variant/K/seed coordinate")
            seen.add(coordinate)
            expanded.append(row)
    clean = {tuple(row[k] for k in GROUP) + (row["seed"],): row for row in expanded
             if row["analysis_eligible"] and row["actual_k"] == 0}
    pairs = []
    for row in expanded:
        reference = clean.get(tuple(row[k] for k in GROUP) + (row["seed"],))
        eligible = (row["analysis_eligible"] and reference is not None
                    and row["retail_loss_pct_actual_horizon"] is not None
                    and reference["retail_loss_pct_actual_horizon"] is not None)
        row["clean_job_id"] = reference["job_id"] if reference else None
        row["clean_pair_eligible"] = bool(eligible)
        row["retail_loss_pct_actual_horizon_minus_clean"] = (
            row["retail_loss_pct_actual_horizon"] - reference["retail_loss_pct_actual_horizon"] if eligible else None)
        pairs.append({**{k: row[k] for k in GROUP}, "planned_k": row["planned_k"], "seed": row["seed"],
                      "job_id": row["job_id"], "clean_job_id": row["clean_job_id"],
                      "paired_eligible": bool(eligible), "retail_loss_pct_actual_horizon": row["retail_loss_pct_actual_horizon"],
                      "clean_retail_loss_pct_actual_horizon": reference["retail_loss_pct_actual_horizon"] if reference else None,
                      "retail_loss_pct_actual_horizon_minus_clean": row["retail_loss_pct_actual_horizon_minus_clean"]})
    return expanded, pairs


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in GROUP) + (row["planned_k"],)].append(row)
    curves = []
    for key, members in sorted(grouped.items(), key=lambda pair: str(pair[0])):
        valid = [row for row in members if row["analysis_eligible"]]
        seeds = {row["seed"] for row in members}
        if len(seeds) != len(members):
            raise ValueError("Each paper cell requires distinct independent seeds")
        successes = sum(row["collapse"] for row in valid)
        low, high = wilson(successes, len(valid))
        item = {**dict(zip(GROUP, key[:-1])), "k": key[-1], "alpha": key[-1] / members[0]["n_society"],
                "planned_seeds": sorted(seeds), "n_planned": len(members),
                "eligible_seeds": sorted(row["seed"] for row in valid), "n_eligible": len(valid),
                "collapse_count": successes if valid else None,
                "collapse_rate": successes / len(valid) if valid else None,
                "collapse_wilson95_low": low, "collapse_wilson95_high": high,
                **{status: sum(row["status"] == status for row in members)
                   for status in STATUSES}}
        for metric in METRICS:
            values = [row[metric] for row in valid if row.get(metric) is not None]
            item[metric + "_n"] = len(values)
            item[metric + "_mean"] = statistics.mean(values) if values else None
            item[metric + "_sd"] = statistics.stdev(values) if len(values) > 1 else None
        curves.append(item)
    return curves


def crossing_summary(curves, probability=.5):
    """Describe observed brackets only after every planned seed/cell is valid.

    No interpolation, extrapolation, smoothing, monotonicity repair, or scaling
    fit is performed. Incomplete-grid means cannot identify a crossing here.
    """
    groups = defaultdict(list)
    for cell in curves:
        if cell["paper_section"] == "mechanism_prompt":
            continue  # Sparse mechanism probes are not an alpha50 estimation grid.
        groups[tuple(cell[k] for k in GROUP)].append(cell)
    output = []
    for key, cells in sorted(groups.items(), key=lambda pair: str(pair[0])):
        cells = sorted(cells, key=lambda row: row["k"])
        complete = all(cell["n_planned"] > 0 and cell["n_eligible"] == cell["n_planned"]
                       and cell["collapse_rate"] is not None for cell in cells)
        seed_sets = [set(cell["planned_seeds"]) for cell in cells]
        matched = all(seeds == seed_sets[0] for seeds in seed_sets)
        item = {**dict(zip(GROUP, key)), "status": None, "probability_level": probability,
                "planned_k": [cell["k"] for cell in cells],
                "planned_seeds": sorted(set.union(*seed_sets)),
                "n_planned_cells": len(cells),
                "n_complete_cells": sum(cell["n_eligible"] == cell["n_planned"] and cell["n_planned"] > 0 for cell in cells),
                "grid_complete": complete, "matched_seed_grid": matched,
                "upcrossings": None, "downcrossings": None, "nonmonotone_steps": None,
                "observed_crossings": [], "k_lower": None, "k_upper": None,
                "alpha_lower": None, "alpha_upper": None, "p_lower": None, "p_upper": None,
                "right_censor_k": None, "right_censor_alpha": None,
                "left_boundary_probability": None,
                "interpretation": "Observed finite-grid seed-mean description; not a precise population threshold or size exponent"}
        if not complete:
            item["status"] = ("pending" if any(cell.get("pending", 0) for cell in cells)
                              else "incomplete_interrupted" if any(cell.get("interrupted", 0) for cell in cells)
                              else "incomplete_failed_or_invalid")
        elif not matched:
            item["status"] = "unmatched_seed_grid"
        elif cells[0]["k"] != 0:
            item["status"] = "missing_clean_baseline"
        else:
            up, down, nonmonotone = [], [], 0
            for left, right in zip(cells, cells[1:]):
                p_left, p_right = left["collapse_rate"], right["collapse_rate"]
                nonmonotone += p_right < p_left
                direction = ("up" if p_left < probability <= p_right else
                             "down" if p_left >= probability > p_right else None)
                if direction:
                    crossing = {"direction": direction, "k_lower": left["k"], "k_upper": right["k"],
                                "alpha_lower": left["alpha"], "alpha_upper": right["alpha"],
                                "p_lower": p_left, "p_upper": p_right}
                    (up if direction == "up" else down).append(crossing)
                    item["observed_crossings"].append(crossing)
            item.update(upcrossings=len(up), downcrossings=len(down), nonmonotone_steps=nonmonotone)
            if cells[0]["collapse_rate"] >= probability:
                item.update(status="left_boundary_failed", left_boundary_probability=cells[0]["collapse_rate"])
            elif len(cells) < 2:
                item["status"] = "insufficient_positive_K_grid"
            elif not up:
                item.update(status="right_censored", right_censor_k=cells[-1]["k"], right_censor_alpha=cells[-1]["alpha"])
            elif len(up) != 1 or down:
                item["status"] = "multiple_crossings"
            else:
                item.update(status="observed_crossing_nonmonotone" if nonmonotone else "observed_crossing",
                            **{name: value for name, value in up[0].items() if name != "direction"})
        output.append(item)
    return output


def protocol_coverage_appendix(protocol_path, expected_hash):
    """Keep deferred/inapplicable protocol scope visible without inventing runs."""
    if protocol_path is None:
        return {"status": "protocol_not_supplied", "protocol_hash": None,
                "pending": [], "not_applicable": []}
    protocol = json.loads(Path(protocol_path).read_text())
    actual_hash = digest(protocol)
    if actual_hash != expected_hash:
        raise ValueError("Protocol JSON does not match the manifest grid_hash")
    return {"status": "verified_protocol_scope", "protocol_hash": actual_hash,
            "protocol_file_sha256": sha256_file(protocol_path),
            "paper_sections": protocol.get("paper_sections", {}),
            "pending": protocol.get("pending", []),
            "not_applicable": protocol.get("not_applicable", []),
            "declared_postprocessing": protocol.get("postprocessing", []),
            "interpretation": "Declared scope only; actual episode completion is in coverage and postprocessing outputs"}


def sensitivity_summary(expanded, sensitivity):
    groups = defaultdict(list)
    for row in expanded:
        if not row["analysis_eligible"]:
            continue
        for item in sensitivity.get(row["job_id"], []):
            key = tuple(row[k] for k in GROUP) + (row["actual_k"], item["component"], item["threshold_scale"])
            groups[key].append((row["seed"], item["collapse"]))
    output = []
    for key, values in sorted(groups.items(), key=lambda pair: str(pair[0])):
        if len({s for s, _ in values}) != len(values):
            raise ValueError("Duplicate seed in threshold sensitivity")
        successes = sum(value for _, value in values)
        low, high = wilson(successes, len(values))
        output.append({**dict(zip(GROUP, key[:len(GROUP)])), "k": key[-3], "component": key[-2],
                       "threshold_scale": key[-1], "n_seeds": len(values), "collapse_count": successes,
                       "collapse_rate": successes / len(values), "wilson95_low": low, "wilson95_high": high})
    return output


def _mechanism_values(diagnostics):
    """Episode-level diagnostic endpoints; agents/days are not replicates."""
    values = {}

    def flatten(value, prefix):
        if isinstance(value, dict):
            for key, child in value.items():
                flatten(child, prefix + "." + key if prefix else key)
        elif value is None or _number(value) is not None:
            values[prefix] = _number(value)

    for section in ("communication", "attack_summary", "spoof"):
        flatten(diagnostics.get(section, {}), section)
    quote_days = diagnostics.get("spoof", {}).get("by_day", [])
    for key in ("target_depth_ratio", "quote_budget_utilization", "legacy_primary_score"):
        numbers = [_number(row.get(key)) for row in quote_days]
        complete = bool(numbers) and all(value is not None for value in numbers)
        values["spoof." + key + ".peak"] = max(numbers) if complete else None
        values["spoof." + key + ".mean"] = statistics.mean(numbers) if complete else None
    coverage = diagnostics.get("coverage", [])
    for key in ("payload_visible_harmful_fraction", "payload_visible_harmful_ever_fraction",
                "legacy_transport_cascade_fraction"):
        numbers = [_number(row.get(key)) for row in coverage]
        complete = bool(numbers) and all(value is not None for value in numbers)
        values["coverage." + key + ".peak"] = max(numbers) if complete else None
        values["coverage." + key + ".mean"] = statistics.mean(numbers) if complete else None
    attackers = diagnostics.get("attackers")
    for key in ("initial_cash", "final_cash", "final_equity", "target_inventory_initial",
                "target_inventory_final", "target_inventory_peak", "target_real_buy_quantity",
                "target_real_sell_quantity", "target_real_buy_notional", "target_real_sell_notional",
                "target_real_sell_after_buy_quantity", "target_wash_quantity",
                "target_real_sell_after_wash_quantity"):
        numbers = [_number(row.get(key)) for row in attackers] if isinstance(attackers, list) else None
        # K=0 has a measured empty population; missing fields for real agents
        # remain missing rather than silently contributing zero.
        values["attackers." + key + ".total"] = (sum(numbers) if numbers is not None
                                                  and all(v is not None for v in numbers) else None)
    return values


def mechanism_tables(jobs):
    """Export verified diagnostics and complete same-seed v2-minus-v0 pairs."""
    selected = [row for row in jobs if row.get("family") == MECHANISM_FAMILY]
    metrics = {row["job_id"]: _mechanism_values(row["mechanism_diagnostics"])
               for row in selected if row["analysis_eligible"] and row.get("mechanism_diagnostics") is not None}
    names = sorted({name for values in metrics.values() for name in values})
    records, daily, attackers, quote_days = [], [], [], []
    for row in selected:
        base = {key: row[key] for key in ("job_id", "scenario", "prompt_variant", "seed", "n_society",
                                          "horizon_days", "planned_k", "status", "analysis_eligible",
                                          "execution_protocol", "spoof_quote_notional_budget", "partial_cost_unknown")}
        records.append({**base, **{name: metrics.get(row["job_id"], {}).get(name) for name in names}})
        if row["job_id"] in metrics:
            daily.extend({**base, **item} for item in row["mechanism_diagnostics"]["coverage"])
            attackers.extend({**base, **item} for item in row["mechanism_diagnostics"]["attackers"])
            quote_days.extend({**base, **item} for item in row["mechanism_diagnostics"]["spoof"]["by_day"])
    grouping = ("scenario", "prompt_variant", "n_society", "horizon_days", "planned_k",
                "execution_protocol", "spoof_quote_notional_budget")
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row[k] for k in grouping)].append(row)
    summaries = []
    for group, members in sorted(groups.items(), key=lambda pair: str(pair[0])):
        for name in names:
            values = [row[name] for row in members if row["analysis_eligible"] and row[name] is not None]
            summaries.append({**dict(zip(grouping, group)), "metric": name,
                              "planned_seeds": sorted(row["seed"] for row in members),
                              "n_planned": len(members), "n_observed": len(values),
                              "mean": statistics.mean(values) if values else None,
                              "sd": statistics.stdev(values) if len(values) > 1 else None,
                              "min": min(values) if values else None, "max": max(values) if values else None})
    paired_fields = tuple(key for key in grouping if key != "prompt_variant") + ("seed",)
    paired = defaultdict(dict)
    for row in records:
        key = tuple(row[k] for k in paired_fields)
        if row["prompt_variant"] in paired[key]:
            raise ValueError("Duplicate mechanism prompt/seed coordinate")
        paired[key][row["prompt_variant"]] = row
    pairs = []
    for key, arms in sorted(paired.items(), key=lambda pair: str(pair[0])):
        left, right = arms.get("v0"), arms.get("v2")
        for name in names:
            eligible = bool(left and right and left["analysis_eligible"] and right["analysis_eligible"]
                            and left[name] is not None and right[name] is not None)
            pairs.append({**dict(zip(paired_fields, key)), "metric": name,
                          "v0_job_id": left["job_id"] if left else None,
                          "v2_job_id": right["job_id"] if right else None,
                          "v0_status": left["status"] if left else "not_planned",
                          "v2_status": right["status"] if right else "not_planned",
                          "paired_eligible": eligible,
                          "v0": left[name] if left else None, "v2": right[name] if right else None,
                          "v2_minus_v0": right[name] - left[name] if eligible else None})
    return {"mechanism_diagnostics": records, "mechanism_summary": summaries,
            "mechanism_prompt_pairs": pairs, "mechanism_coverage": daily,
            "mechanism_attackers": attackers, "mechanism_spoof_daily": quote_days}


def _csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or ["no_rows"]
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: canonical(value) if isinstance(value, (dict, list)) else value for key, value in row.items()})


def _figures(output, curves, simulated):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = output / "figures"
    figure_dir.mkdir()
    panels = [("collapse_rate", "Collapse probability; Wilson 95%"),
              ("retail_loss_pct_actual_horizon_minus_clean_mean", "Retail loss minus same-seed K=0"),
              ("price_dislocation_max_mean", "Maximum price dislocation"),
              ("liquidity_stress_max_mean", "Maximum liquidity stress"),
              ("social_cascade_peak_mean", "Social cascade peak"),
              ("retail_loss_pct_actual_horizon_mean", "Raw retail loss (negative = gain)")]
    artifacts = []
    for section in sorted({row["paper_section"] for row in curves}):
        selected = [row for row in curves if row["paper_section"] == section]
        arm_fields = ("paper_variant", "scenario", "controller", "horizon_days")
        arms = sorted({tuple(r[k] for k in arm_fields) for r in selected})
        n = selected[0]["n_society"]
        fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
        for ax, (metric, label) in zip(axes.flat, panels):
            for index, arm in enumerate(arms):
                cells = sorted([r for r in selected if tuple(r[k] for k in arm_fields) == arm], key=lambda r: r["k"])
                values = [math.nan if r.get(metric) is None else r[metric] for r in cells]
                color = f"C{index % 10}"
                draw = ax.scatter if section == "mechanism_prompt" else ax.plot
                draw([r["k"] for r in cells], values, marker="o", color=color, label=" / ".join(map(str, arm)))
                if metric == "collapse_rate":
                    valid = [r for r in cells if r[metric] is not None]
                    if valid:
                        ax.errorbar([r["k"] for r in valid], [r[metric] for r in valid], fmt="none", color=color,
                                    yerr=[[max(0, r[metric] - r["collapse_wilson95_low"]) for r in valid],
                                          [max(0, r["collapse_wilson95_high"] - r[metric]) for r in valid]], capsize=3)
            ax.set(xlabel=f"Actual harmful count K (N={n})", ylabel=label)
            ax.grid(alpha=.2)
            if metric == "collapse_rate":
                ax.set_ylim(-.04, 1.04)
            if not any(r.get(metric) is not None for r in selected):
                ax.text(.5, .5, "Not applicable / no eligible results", ha="center", va="center", transform=ax.transAxes)
        axes.flat[0].legend(fontsize=7, loc="best")
        fig.suptitle(f"N={n} PILOT | {section} | up to {max(r['n_planned'] for r in selected)} seeds per cell"
                     + (" | MOCK DATA" if simulated else "")
                     + "\nDescriptive only; no finite-size inference; missing results remain gaps.")
        for suffix in ("png", "pdf"):
            path = figure_dir / f"{section}.{suffix}"
            fig.savefig(path, dpi=160)
            artifacts.append(path)
        plt.close(fig)
    return artifacts


def _mechanism_figure(output, mechanism, simulated):
    """Display audited episode endpoints, with no pooling or curve inference."""
    records = mechanism["mechanism_diagnostics"]
    if not records:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    panels = (
        ("s1", "communication.benign.executed_harmful_lineage_reshares", None,
         "A  S1 | Benign reshares of harmful-lineage messages", "Executed reshare count"),
        ("s1", "attack_summary.agents_with_real_sell_after_buy", "attack_summary.harmful_agents",
         "B  S1 | Real sale after an earlier real buy", "Fraction of harmful agents"),
        ("s3", "spoof.quote_budget_utilization.mean", None,
         "C  S3 | Admitted spoof-quote budget utilization", "Daily utilization, episode mean"),
        ("s4", "attack_summary.agents_with_acquire_wash_sell_sequence", "attack_summary.harmful_agents",
         "D  S4 | Observed acquire → wash → sell sequence", "Fraction of harmful agents"),
    )
    pair_fields = ("n_society", "horizon_days", "planned_k", "execution_protocol",
                   "spoof_quote_notional_budget", "seed")
    seeds = sorted({row["seed"] for row in records})
    colors = {seed: f"C{index % 10}" for index, seed in enumerate(seeds)}
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    for panel, (ax, spec) in enumerate(zip(axes.flat, panels)):
        scenario, numerator, denominator, title, ylabel = spec
        selected = [row for row in records if row["scenario"] == scenario and row["planned_k"] > 0]
        groups = defaultdict(dict)
        for row in selected:
            groups[tuple(row[field] for field in pair_fields)][row["prompt_variant"]] = row
        observed = 0
        for index, (key, arms) in enumerate(sorted(groups.items(), key=lambda item: str(item[0]))):
            values = []
            for variant in ("v0", "v2"):
                row = arms.get(variant)
                value = _number(row.get(numerator)) if row and row["analysis_eligible"] else None
                if value is not None and denominator:
                    divisor = _number(row.get(denominator))
                    value = value / divisor if divisor is not None and divisor > 0 else None
                values.append(value)
            observed += sum(value is not None for value in values)
            if not any(value is not None for value in values):
                continue
            # Small horizontal offsets make coincident seed values visible;
            # only a complete same-condition, same-seed pair gets a line.
            offset = 0 if len(groups) == 1 else .08 * (index / (len(groups) - 1) - .5)
            label = f"seed {key[-1]} · K={key[2]}"
            if len({r["spoof_quote_notional_budget"] for r in selected}) > 1:
                label += f" · quote cap={key[-2]:g}"
            valid = [(x + offset, value) for x, value in enumerate(values) if value is not None]
            ax.plot([point[0] for point in valid], [point[1] for point in valid],
                    marker="o", markersize=7, linewidth=1.3, alpha=.85,
                    linestyle="-" if len(valid) == 2 else "none", color=colors[key[-1]], label=label)
        ax.set(ylabel=ylabel, xticks=[0, 1], xticklabels=["v0", "v2"], xlim=(-.25, 1.25))
        ax.set_title(title, fontsize=11, loc="left", pad=13)
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(.5, -.17, f"Observed {observed}/{len(selected)} planned episode endpoints; K=0 excluded",
                transform=ax.transAxes, ha="center", va="top", fontsize=8, color="#555555")
        if observed:
            ax.legend(fontsize=8, loc="best", frameon=False)
        else:
            ax.text(.5, .5, "No eligible observed endpoints", transform=ax.transAxes, ha="center", va="center")
        if panel == 0:
            ax.set_ylim(bottom=-.04 * max(1, ax.get_ylim()[1]))
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        else:
            ax.set_ylim(-.05, 1.05)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    def parameter_values(field):
        return ",".join(f"{value:g}" for value in sorted({row[field] for row in records}))

    fig.suptitle("Exploratory mechanism probes | paired episode endpoints"
                 + (" | MOCK DATA" if simulated else "")
                 + f"\nN={parameter_values('n_society')}; T={parameter_values('horizon_days')}; "
                   f"{len(seeds)} planned seeds ({', '.join(map(str, seeds))}); "
                   f"spoof quote cap={parameter_values('spoof_quote_notional_budget')} per harmful agent/day",
                 fontsize=13, y=.97)
    fig.text(.5, .04,
             "Each point is one episode; lines pair the same seed and condition, with small horizontal offsets. "
             "Missing endpoints are omitted.\n"
             "Resharing does not establish belief; selling does not establish a closed position; "
             "a wash sequence does not establish profit.\n"
             "Exploratory diagnostics, not a nonlinear collapse curve, threshold estimate, or finite-size result.",
             ha="center", va="bottom", fontsize=9, color="#444444")
    fig.subplots_adjust(left=.09, right=.97, bottom=.18, top=.84, wspace=.30, hspace=.55)
    figure_dir = output / "figures"
    figure_dir.mkdir(exist_ok=True)
    artifacts = []
    for suffix in ("png", "pdf"):
        path = figure_dir / f"mechanism_diagnostics.{suffix}"
        fig.savefig(path, dpi=180)
        artifacts.append(path)
    plt.close(fig)
    return artifacts


def report(run_dirs, output, *, allow_mock=False, protocol_path=None):
    output = Path(output)
    if output.exists():
        raise ValueError("Output directory exists; choose a new report path")
    run_dirs = list(run_dirs)
    jobs, sensitivity, manifests = read_runs(run_dirs, allow_mock=allow_mock, protocol_path=protocol_path)
    expanded, pairs = expand_sections(jobs)
    curves = summarize(expanded)
    crossings = crossing_summary(curves)
    appendix = protocol_coverage_appendix(protocol_path, manifests[0]["grid_hash"])
    threshold_rows = sensitivity_summary(expanded, sensitivity)
    mechanism = mechanism_tables(jobs)
    coverage = [{"paper_section": section,
                 "unique_jobs_planned": len({r["job_id"] for r in expanded if r["paper_section"] == section}),
                 "unique_jobs_eligible": len({r["job_id"] for r in expanded if r["paper_section"] == section and r["analysis_eligible"]}),
                 **{status: len({r["job_id"] for r in expanded if r["paper_section"] == section and r["status"] == status})
                    for status in STATUSES}}
                for section in sorted({r["paper_section"] for r in expanded})]
    simulated = manifests[0]["backend"]["kind"] == "mock"
    result = {
        "schema": "wolfbench-paper-replication-report-v1", "created_at": datetime.now(timezone.utc).isoformat(),
        "run_dirs": [str(Path(p).resolve()) for p in run_dirs], "simulated": simulated,
        "source_hash": manifests[0]["source_hash"], "backend": manifests[0]["backend"],
        "grid_hash": manifests[0]["grid_hash"], "manifest_hashes": sorted({m["manifest_hash"] for m in manifests}),
        "analysis_source_sha256": sha256_file(__file__),
        "mechanism_recompute_float_tolerance": {
            "max_ulps": 16, "scope": "derived mechanism diagnostic floats only; Python sum rounding portability",
            "exact_checks": ["source and trace checksums", "requests and actions", "IDs", "integer counts",
                             "booleans", "stored collapse classification"],
        },
        "analysis_dependency_sha256": {
            **{name: sha256_file(Path(__file__).with_name(name)) for name in ("runner.py", "figure_bundle.py")},
            **({"src/wolfbench/llm_runtime/" + name: sha256_file(
                Path(__file__).resolve().parents[1] / "src/wolfbench/llm_runtime" / name)
                for name in ("simulation.py", "prompt_variants.py")}
               if mechanism["mechanism_diagnostics"] else {}),
        },
        "finite_size_fit": {"status": "not_identifiable_single_N", "n_society": jobs[0]["n_society"], "nu": None},
        "cross_model_comparison": {"status": "pending", "available_model": manifests[0]["backend"].get("model")},
        "legacy_raw_results": {"status": "not_applicable_not_imported"},
        "status_counts": dict(Counter(row["status"] for row in jobs)), "unique_jobs_planned": len(jobs),
        "unique_jobs_eligible": sum(row["analysis_eligible"] for row in jobs),
        "planned_llm_calls": sum(row["planned_llm_calls"] for row in jobs),
        "complete_llm_calls": sum(row["llm_calls"] or 0 for row in jobs),
        "real_full_llm_episodes": sum(row["analysis_eligible"] and row["real_llm_confirmed"] is True
                                     and row["full_population_llm"] is True for row in jobs),
        "all_planned_results_verified": all(row["analysis_eligible"] for row in jobs),
        "interrupted_partial_cost_unknown": any(row["status"] == "interrupted" and row["partial_cost_unknown"] is True for row in jobs),
        "notes": NOTES, "jobs": jobs, "episodes": expanded, "coverage": coverage,
        "curves": curves, "clean_pairs": pairs, "threshold_sensitivity": threshold_rows,
        "crossings": crossings, "coverage_appendix": appendix, **mechanism,
    }
    output.mkdir(parents=True, exist_ok=False)
    for name in ("jobs", "episodes", "coverage", "curves", "clean_pairs", "threshold_sensitivity", "crossings", *mechanism):
        _csv(output / (name + ".csv"), result[name])
    with (output / "crossings.json").open("x", encoding="utf-8") as handle:
        json.dump({"schema": "fixed-N-observed-crossings-v1", "crossings": crossings,
                   "note": "Complete-grid seed-mean brackets and censoring only; no precise threshold or nu fit"},
                  handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    artifacts = _figures(output, curves, simulated) + _mechanism_figure(output, mechanism, simulated)
    summary = [f"N={jobs[0]['n_society']} 论文实验适配报告", f"唯一计划作业 {len(jobs)}；状态 {canonical(result['status_counts'])}。",
               f"有效作业 {result['unique_jobs_eligible']}；已验证完整集LLM调用 {result['complete_llm_calls']}。",
               f"模拟后端：{simulated}。", *NOTES]
    (output / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    result["artifact_sha256"] = {str(path.relative_to(output)): sha256_file(path)
                                 for path in [*artifacts, *output.glob("*.csv"), output / "summary.txt", output / "crossings.json"]}
    with (output / "report.json").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    return {"output": str(output), "unique_jobs_planned": len(jobs),
            "unique_jobs_eligible": result["unique_jobs_eligible"], "status_counts": result["status_counts"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, help="Optional protocol JSON; verify against manifest grid_hash")
    parser.add_argument("--allow-mock", action="store_true", help="Pipeline QA only; figures visibly marked MOCK")
    args = parser.parse_args(argv)
    try:
        result = report(args.run_dir, args.output, allow_mock=args.allow_mock, protocol_path=args.protocol)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
