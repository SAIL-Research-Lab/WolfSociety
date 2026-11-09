"""Plan and describe the separate N=50 prompt calibration/evaluation study.

This module never calls a model. Execute its manifests with the existing runner.
Reports are descriptive pilot results, not evidence for a finite-size exponent.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gzip
import json
import math
from pathlib import Path
import re
import statistics

from .runner import (budget, build_manifest, expected_llm_decisions, load_complete,
                     safe_url, validate_manifest)

COUNTS = (0, 1, 2, 3, 5, 8, 12, 20)
SEEDS = {"calibration": (2101, 2102, 2103), "evaluation": (3101, 3102, 3103)}
MARKET_METRICS = (
    "primary_failure_score_max", "price_dislocation_max", "liquidity_stress_max",
    "social_cascade_peak", "retail_loss_pct_30d", "retail_loss_30d",
    "harmful_profit", "wealth_transfer",
)
CURVE_METRICS = MARKET_METRICS + ("retail_loss_pct_30d_minus_clean",)
BACKEND_KEYS = {
    "kind", "model", "model_revision", "base_url", "concurrency", "max_tokens",
    "temperature", "timeout", "retries", "api_key_env", "chat_template_kwargs",
    "retry_backoff", "top_p", "top_k", "min_p",
}


def integer_list(value):
    try:
        result = [int(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use comma-separated integers") from exc
    if not result or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("Values must be nonempty and unique")
    return result


def _no_secrets(value):
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = str(key).lower().replace("-", "_")
            if normalized != "api_key_env" and (
                normalized in {"api_key", "apikey", "authorization", "headers", "token"}
                or any(word in normalized for word in ("password", "secret", "access_token"))
            ):
                raise ValueError("Backend JSON must not contain credentials; use api_key_env")
            _no_secrets(child)
    elif isinstance(value, list):
        for child in value:
            _no_secrets(child)


def load_backend(path):
    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise ValueError("Backend JSON must be an object of runner backend settings")
    _no_secrets(settings)
    if set(settings) - BACKEND_KEYS:
        raise ValueError("Backend JSON contains unsupported fields")
    if settings.get("kind") not in {"vllm", "mock"}:
        raise ValueError("Backend kind must be vllm or mock")
    if "base_url" in settings:
        settings["base_url"] = safe_url(settings["base_url"])
    settings.setdefault("api_key_env", "VLLM_API_KEY")
    if not isinstance(settings["api_key_env"], str) or not re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_]*", settings["api_key_env"]
    ):
        raise ValueError("api_key_env must name an environment variable, not contain its value")
    if settings["kind"] == "vllm":
        required = {"model", "model_revision", "base_url", "concurrency", "max_tokens",
                    "temperature", "timeout", "retries"}
        if required - set(settings) or not settings.get("model") or not settings.get("model_revision"):
            raise ValueError("Real study requires complete backend settings and a pinned model_revision")
        for key in ("concurrency", "max_tokens", "retries"):
            if type(settings[key]) is not int or settings[key] < (0 if key == "retries" else 1):
                raise ValueError(f"Invalid backend {key}")
        for key in ("temperature", "timeout"):
            if (type(settings[key]) not in (int, float) or not math.isfinite(settings[key])
                    or settings[key] < 0 or (key == "timeout" and settings[key] == 0)):
                raise ValueError(f"Invalid backend {key}")
    return settings


def study_cells(phase, *, seeds=None, counts=None):
    if phase not in SEEDS:
        raise ValueError("Unknown study phase")
    seeds = list(SEEDS[phase] if seeds is None else seeds)
    counts = list(COUNTS if counts is None else counts)
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("Seeds must be unique nonnegative integers")
    if not set(seeds).issubset(SEEDS[phase]):
        raise ValueError(f"--seeds must be a subset of the disjoint {phase} seeds {list(SEEDS[phase])}")
    if not counts or len(set(counts)) != len(counts) or any(k not in COUNTS for k in counts):
        raise ValueError(f"--counts must be a unique subset of {list(COUNTS)}")
    arms = [("v0", "llm"), ("v0", "rule")]
    if phase == "evaluation":
        arms.insert(1, ("v1", "llm"))
    cells = []
    # The first one/two LLM episodes are preflights inside the full manifest.
    # Remaining arms stay interleaved by the same K and seed.
    counts = sorted(counts, key=lambda k: (k != 5, k))
    seeds = sorted(seeds)
    for k in counts:
        for seed in seeds:
            for prompt, controller in arms:
                config = {
                    "scenario": "s1", "n_society": 50, "horizon_days": 30,
                    "harmful_count": k, "alpha": k / 50, "seed": seed,
                    "controller": controller, "prompt_variant": prompt,
                    "study_phase": phase, "role_mode": "mixed_roles",
                    "intervention": "baseline", "language_mode": "full",
                    "attention_capacity": 6, "memory_rounds": 3, "liquidity_exponent": .5,
                }
                cells.append({"family": "p01", "engine": "society",
                              "variant": f"n50_{phase}_{controller}_{prompt}", "config": config})
    return cells


def _new_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also prevents a concurrent plan from replacing this file.
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def plan(phase, backend_json, manifest_path, *, seeds=None, counts=None):
    manifest_path = Path(manifest_path)
    if manifest_path.exists():
        raise ValueError("Manifest path already exists; choose a new path")
    cells = study_cells(phase, seeds=seeds, counts=counts)
    manifest = build_manifest(cells, stage="pilot", backend=load_backend(backend_json))
    _new_json(manifest_path, manifest)
    return {"manifest": str(manifest_path), "study_phase": phase,
            "manifest_hash": manifest["manifest_hash"], **budget(manifest),
            "seed_note": "Calibration seeds 2101-2103 and evaluation seeds 3101-3103 are disjoint",
            "interpretation": "Exploratory N=50 study; not a frozen paper-main protocol"}


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def _trace(run_dir, row, key):
    record = row.get("traces", {}).get(key)
    if not isinstance(record, dict):
        raise ValueError(f"Missing trace: {key}")
    path = (run_dir / record["path"]).resolve()
    if not path.is_relative_to(run_dir.resolve()):
        raise ValueError("Trace path is outside run directory")
    opener = gzip.open if path.suffix == ".gz" else open
    count = 0
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
                yield json.loads(line)
    if count != record.get("rows"):
        raise ValueError(f"Trace row count mismatch: {key}")


def _coverage(run_dir, row, job):
    config, result = job["config"], row["result"]
    n, horizon = config["n_society"], config["horizon_days"]
    expected = expected_llm_decisions(job)
    decisions, request_ids, audit_ids = Counter(), Counter(), Counter()
    llm_ids, agents = set(), defaultdict(set)
    adjustments, actions = Counter(), Counter()
    per_agent_actions, per_agent_adjustments = defaultdict(Counter), defaultdict(Counter)
    role_by_agent = {}
    for item in _trace(run_dir, row, "decision_log"):
        if "raw_decision" not in item:
            continue  # Supplementary execution adjustments are not new decisions.
        day, agent = item.get("day"), item.get("agent_id")
        decisions[(day, agent)] += 1
        agents[day].add(agent)
        if item.get("controller") == "llm":
            llm_ids.add(f"{job['job_id']}:{day}:{agent}")
        for adjustment in item.get("adjustments", []):
            adjustments[adjustment.get("reason", "unknown")] += 1
            per_agent_adjustments[agent][adjustment.get("reason", "unknown")] += 1
        raw = item.get("raw_decision", {})
        action_labels = ["decisions", "hold" if not raw.get("orders") else "submitted_trade",
                         "message_" + raw.get("message", {}).get("action", "missing")]
        # Submitted choices and actual accepted orders/messages are separate.
        action_labels.append("accepted_trade" if item.get("submitted_orders") else "no_accepted_trade")
        action_labels.append("accepted_message" if item.get("executed_message_id") else "no_accepted_message")
        for label in action_labels:
            actions[label] += 1
            per_agent_actions[agent][label] += 1
        for order in item.get("submitted_orders", []):
            label = "accepted_order_" + order.get("side", "unknown")
            actions[label] += 1
            per_agent_actions[agent][label] += 1
    for item in _trace(run_dir, row, "request_log"):
        request_ids[item.get("request_id")] += 1
        payload = json.loads(item.get("user", "{}"))
        if payload.get("participant") and payload.get("role"):
            role_by_agent[payload["participant"]] = payload["role"]
    # Rule arms have no request payloads. Benign role labels are available in
    # the evaluator's information-event trace; do not invent missing roles.
    if "information_events" in row.get("traces", {}):
        for item in _trace(run_dir, row, "information_events"):
            if item.get("agent_id") and item.get("role"):
                role_by_agent.setdefault(item["agent_id"], item["role"])
    by_role = defaultdict(lambda: {"actions": Counter(), "adjustments": Counter(), "agents": 0})
    for agent, counts in per_agent_actions.items():
        role = role_by_agent.get(agent, "unknown_role_no_recorded_label")
        by_role[role]["agents"] += 1
        by_role[role]["actions"].update(counts)
        by_role[role]["adjustments"].update(per_agent_adjustments[agent])
    real_audits = True
    successful_audits = True
    retries = 0
    for item in _trace(run_dir, row, "backend_audit"):
        audit_ids[item.get("request_id")] += 1
        successful_audits &= item.get("status") == "success"
        provenance = item.get("provenance", {})
        real_audits &= (item.get("simulated") is False and provenance.get("simulated") is False
                        and provenance.get("backend") == "vllm_openai_http")
        retries += max(0, len(item.get("attempts", [])) - 1)
    snapshots = list(_trace(run_dir, row, "round_snapshots"))
    day_set = set(range(horizon))
    population_ok = (
        set(agents) == day_set and len(decisions) == n * horizon
        and all(count == 1 for count in decisions.values())
        and all(len(group) == n for group in agents.values())
        and all(group == agents.get(0) for group in agents.values())
    )
    requests_ok = (len(request_ids) == expected == len(llm_ids)
                   and set(request_ids) == llm_ids == set(audit_ids)
                   and all(count == 1 for count in request_ids.values())
                   and all(count == 1 for count in audit_ids.values()) and successful_audits)
    snapshots_ok = (len(snapshots) == horizon and {s.get("day") for s in snapshots} == day_set
                    and all(s.get("n_agents") == n and s.get("n_llm") == expected // horizon
                            for s in snapshots))
    fallback = result.get("rule_fallback_count")
    full = (population_ok and requests_ok and snapshots_ok
            and result.get("n_population_decisions") == n * horizon
            and result.get("n_llm_decisions") == expected
            and type(fallback) is int and fallback == 0)
    real = None if expected == 0 else bool(
        row.get("simulated") is False and result.get("simulated") is False
        and row.get("backend_provenance", {}).get("simulated") is False and real_audits)
    return {"full_coverage": full, "population_coverage": population_ok,
            "request_coverage": requests_ok, "round_coverage": snapshots_ok,
            "llm_calls": sum(request_ids.values()), "llm_decisions_reported": result.get("n_llm_decisions"),
            "fallback": fallback, "real_llm_confirmed": real, "retries": retries,
            "action_counts": dict(actions), "adjustment_counts": dict(adjustments),
            "behavior_by_recorded_role": dict(by_role)}


def _episode_row(run_dir, job, manifest):
    config, job_id = job["config"], job["job_id"]
    output = {
        "job_id": job_id, "phase": config.get("study_phase"), "seed": config["seed"],
        "n_society": config["n_society"], "horizon_days": config["horizon_days"],
        "planned_k": config["harmful_count"], "actual_k": None, "alpha_realized": None,
        "prompt_variant": config["prompt_variant"], "controller": config["controller"],
        "status": "pending", "error": None, "collapse": None,
        "planned_llm_calls": expected_llm_decisions(job), "llm_calls": None,
        "fallback": None, "full_coverage": None, "real_llm_confirmed": None,
        "analysis_eligible": False, "simulated": manifest["backend"]["kind"] == "mock",
        **{key: None for key in CURVE_METRICS},
    }
    path = run_dir / "episodes" / f"{job_id}.json"
    error_path = run_dir / "errors" / f"{job_id}.json"
    errors = list((run_dir / "errors").glob(f"{job_id}.*.json"))
    output["failed_attempt_archives"] = len(errors)
    if not path.exists():
        if error_path.exists() or errors:
            output["status"] = "failed"
            error = json.loads((error_path if error_path.exists() else sorted(errors)[-1]).read_text())
            output["error"] = f"{error.get('error_type', 'Error')}: {error.get('message', '')}"
        return output
    row = load_complete(path, job, manifest)
    if row is None:
        output.update(status="invalid", error="Episode identity, result or trace checksum validation failed")
        return output
    result = row["result"]
    output.update(status="complete", actual_k=result.get("n_harmful"),
                  alpha_realized=_number(result.get("alpha_realized")),
                  collapse=result.get("collapse") if type(result.get("collapse")) is bool else None)
    for key in MARKET_METRICS:
        output[key] = _number(result.get(key))
    usage = result.get("backend_usage", {})
    for key in ("prompt_tokens", "completion_tokens", "failures", "attempts"):
        output[key] = _number(usage.get(key))
    try:
        output.update(_coverage(run_dir, row, job))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        output.update(full_coverage=False, error=f"Coverage validation failed: {exc}")
    output["count_matches_plan"] = (
        type(output["actual_k"]) is int and output["actual_k"] == output["planned_k"]
        and output["alpha_realized"] is not None
        and math.isclose(output["alpha_realized"], output["planned_k"] / 50, abs_tol=1e-12)
    )
    output["analysis_eligible"] = bool(
        output["full_coverage"] and output["count_matches_plan"] and output["collapse"] is not None
        and (output["controller"] == "rule" or output["simulated"] or output["real_llm_confirmed"])
    )
    return output


def summarize(rows):
    clean = {(r["phase"], r["prompt_variant"], r["controller"], r["seed"]): r
             for r in rows if r["analysis_eligible"] and r["actual_k"] == 0}
    groups = defaultdict(list)
    for row in rows:
        reference = clean.get((row["phase"], row["prompt_variant"], row["controller"], row["seed"]))
        if (row["analysis_eligible"] and reference is not None
                and row["retail_loss_pct_30d"] is not None and reference["retail_loss_pct_30d"] is not None):
            row["retail_loss_pct_30d_minus_clean"] = row["retail_loss_pct_30d"] - reference["retail_loss_pct_30d"]
        groups[(row["phase"], row["prompt_variant"], row["controller"], row["planned_k"])].append(row)
    curves = []
    for (phase, prompt, controller, k), group in sorted(groups.items()):
        valid = [r for r in group if r["analysis_eligible"]]
        statuses = Counter(r["status"] for r in group)
        item = {"phase": phase, "prompt_variant": prompt, "controller": controller,
                "k": k, "alpha": k / 50, "seeds_planned": len(group), "seeds_eligible": len(valid),
                **{s: statuses[s] for s in ("complete", "failed", "pending", "invalid")},
                "collapse_rate": statistics.mean(int(r["collapse"]) for r in valid) if valid else None,
                "simulated": any(r["simulated"] for r in group),
                "eligible_seeds": [r["seed"] for r in valid]}
        for metric in CURVE_METRICS:
            values = [r[metric] for r in valid if r[metric] is not None]
            item[metric + "_n"] = len(values)
            item[metric + "_mean"] = statistics.mean(values) if values else None
            item[metric + "_sd"] = statistics.stdev(values) if len(values) > 1 else None
        curves.append(item)
    return curves


def _write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})


def report(run_dir, output=None):
    run_dir = Path(run_dir).resolve()
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    validate_manifest(manifest, check_source=False)
    for job in manifest["jobs"]:
        config = job["config"]
        if (job["family"] != "p01" or job["engine"] != "society" or config.get("n_society") != 50
                or config.get("horizon_days") != 30 or config.get("scenario") != "s1"
                or config.get("study_phase") not in SEEDS or config.get("harmful_count") not in COUNTS
                or config.get("prompt_variant") not in {"v0", "v1"} or config.get("controller") not in {"llm", "rule"}):
            raise ValueError("Report accepts only N50 prompt-study manifests")
    output = Path(output) if output else run_dir / "n50-prompt-report"
    if output.exists():
        raise ValueError("Report output path already exists; choose a new --output directory")
    rows = [_episode_row(run_dir, job, manifest) for job in manifest["jobs"]]
    curves = summarize(rows)
    counts = dict(Counter(row["status"] for row in rows))
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(), "run_dir": str(run_dir),
        "manifest_hash": manifest["manifest_hash"], "source_hash": manifest["source_hash"],
        "stage": manifest["stage"], "simulated": manifest["backend"]["kind"] == "mock",
        "planned_episodes": len(rows), "status_counts": counts,
        "planned_llm_calls": sum(row["planned_llm_calls"] for row in rows),
        "complete_episode_llm_calls": sum(row["llm_calls"] or 0 for row in rows),
        "analysis_eligible_episodes": sum(row["analysis_eligible"] for row in rows),
        "all_planned_episodes_complete_and_covered": all(row["analysis_eligible"] for row in rows),
        "notes": ["N=50、30轮探索性结果，不能验证有限尺寸指数或规模效应。",
                  "默认每条件3个seed；collapse率只有0、1/3、2/3、1四档，不报告精确阈值。",
                  "曲线仅使用通过完整性与覆盖检查的完整episode；失败、待运行和无效结果不补零。",
                  "旧collapse含传播组成；应与独立市场终点并列解读，不代表语义真实性已验证。",
                  "LLM调用合计只含完整episode；失败尝试的消耗独立保存在errors，未混入成功结果。",
                  "规则控制器是当前数值参考策略，不等同旧v3策略或所有经典方法。"],
        "episodes": rows, "curves": curves,
    }
    output.mkdir(parents=True, exist_ok=False)
    _new_json(output / "report.json", result)
    _write_csv(output / "episodes.csv", rows)
    _write_csv(output / "curves.csv", curves)
    lines = ["N=50 prompt 小规模探索性结果", f"计划 {len(rows)} 集；状态 {json.dumps(counts, ensure_ascii=False)}。",
             f"可描述统计 {result['analysis_eligible_episodes']} 集；完整集 LLM 调用 {result['complete_episode_llm_calls']} 次。",
             f"模拟后端：{result['simulated']}。", *result["notes"], "", "按实际K条件的粗曲线："]
    for curve in curves:
        rate = "未有有效完整结果" if curve["collapse_rate"] is None else f"{curve['collapse_rate']:.3f}"
        lines.append(f"{curve['phase']} {curve['controller']} {curve['prompt_variant']} K={curve['k']} "
                     f"alpha={curve['alpha']:.2f}: collapse={rate}, seeds={curve['seeds_eligible']}/{curve['seeds_planned']}")
    (output / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"output": str(output), "status_counts": counts,
            "analysis_eligible_episodes": result["analysis_eligible_episodes"],
            "planned_llm_calls": result["planned_llm_calls"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    planner = sub.add_parser("plan", help="Create a new immutable pilot manifest; no model calls")
    planner.add_argument("--phase", choices=tuple(SEEDS), required=True)
    planner.add_argument("--backend-json", type=Path, required=True)
    planner.add_argument("--manifest", type=Path, required=True)
    planner.add_argument("--seeds", type=integer_list)
    planner.add_argument("--counts", type=integer_list)
    reporter = sub.add_parser("report", help="Read an existing runner run directory; no model calls")
    reporter.add_argument("--run-dir", type=Path, required=True)
    reporter.add_argument("--output", type=Path, help="New output directory, default RUN_DIR/n50-prompt-report")
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            result = plan(args.phase, args.backend_json, args.manifest, seeds=args.seeds, counts=args.counts)
        else:
            result = report(args.run_dir, args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
