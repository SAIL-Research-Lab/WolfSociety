#!/usr/bin/env python3
"""Describe fixed-probe quality from saved v3 handoff artifacts, without tuning.

No simulation, model calls or package imports. This reader checks the complete
grid and artifact hashes and summarizes existing requests. It does not replace
the handoff analyzer's independent accounting and policy replay.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _object(pairs):
    value = {}
    for key, item in pairs:
        require(key not in value, f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _constant(value):
    raise ValueError(f"nonfinite JSON value: {value}")


def loads(raw):
    return json.loads(raw, object_pairs_hook=_object, parse_constant=_constant)


def read(path):
    return loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def distribution(values):
    valid = [v for v in values if v is not None]
    return {
        "n_cells": len(values),
        "n_defined": len(valid),
        "min": min(valid) if valid else None,
        "median": statistics.median(valid) if valid else None,
        "mean": statistics.mean(valid) if valid else None,
        "max": max(valid) if valid else None,
        "zero_count": sum(v == 0 for v in valid),
        "one_count": sum(v == 1 for v in valid),
    }


def request_stats(probe, frozen, plan, per_person_quantity):
    expected = {r["request_id"]: r for r in frozen}
    actual = {r["request_id"]: r for r in probe["requests"]}
    require(len(expected) == len(frozen), "duplicate frozen request IDs")
    require(
        len(actual) == len(probe["requests"]) and set(actual) == set(expected),
        "missing, duplicate or extra probe request",
    )
    by_owner, per_tick = Counter(), Counter()
    reasons, unfilled_reasons, resources, statuses = Counter(), Counter(), Counter(), Counter()
    denominator = numerator = filled = 0
    for rid, request in expected.items():
        row = actual[rid]
        require(all(row[k] == v for k, v in request.items()), "request differs from frozen plan")
        owner, quantity = row["owner"], row["quantity"]
        require(type(quantity) is int and quantity > 0, "invalid request quantity")
        require(
            type(row["filled"]) is int and 0 <= row["filled"] <= quantity, "invalid filled quantity"
        )
        require(
            owner in plan["cohort"] and quantity <= plan["budgets"][owner]["max_order_quantity"],
            "request exceeds common cohort or budget",
        )
        by_owner[owner] += quantity
        per_tick[row["timestamp"]] += 1
        denominator += quantity * row["reference_price"]
        numerator += (quantity - row["filled"]) * row["reference_price"]
        filled += row["filled"]
        reason = str(row["reason"])
        reasons[reason] += 1
        unfilled_reasons[reason] += quantity - row["filled"]
        statuses[row["status"]] += 1
        if row["status"] == "rejected" and reason in {
            "insufficient_cash",
            "insufficient_inventory",
        }:
            resources[reason] += 1
    require(
        by_owner == {owner: per_person_quantity for owner in plan["cohort"]},
        "per-person demand changed or cohort coverage incomplete",
    )
    require(
        max(per_tick.values()) <= plan["max_participants_per_tick"], "participation cap exceeded"
    )
    require(
        probe["requested_reference_notional"] == denominator
        and probe["unfilled_reference_notional"] == numerator
        and probe["unfilled_reference_notional_fraction"] == numerator / denominator,
        "probe denominator or summary differs from requests",
    )
    requested = sum(by_owner.values())
    return {
        "request_chunks": len(actual),
        "requested_shares": requested,
        "filled_shares": filled,
        "unfilled_shares": requested - filled,
        "unfilled_fraction": numerator / denominator,
        "status_counts": dict(statuses),
        "terminal_reason_counts": dict(reasons),
        "unfilled_shares_by_terminal_reason": dict(unfilled_reasons),
        "resource_rejected_chunks": sum(resources.values()),
        "resource_reasons": dict(resources),
    }


def paired_summary(values):
    return {
        "n_cells": len(values),
        "zero_count": sum(v == 0 for v in values),
        "zero_fraction": sum(v == 0 for v in values) / len(values),
        "positive_count": sum(v > 0 for v in values),
        "negative_count": sum(v < 0 for v in values),
        "min": min(values),
        "mean": statistics.mean(values),
        "max": max(values),
    }


def collect(batch):
    plan = read(batch / "plan.json")
    report_path, verification_path = batch / "report.json", batch / "analysis" / "verification.json"
    report = read(report_path) if report_path.exists() else None
    verification = read(verification_path) if verification_path.exists() else None
    require(plan["schema_version"] == "handoff_plan_v1", "unsupported handoff plan")
    seeds, attacks, grid = plan["seeds"], plan["attacks"], plan["study"]["k_grid"]
    require(grid and grid[0] == 0 and len(grid) > 1, "a paired grid with K=0 is required")
    expected = {(a, s, k) for a in attacks for s in seeds for k in grid}
    ledger = [loads(line) for line in (batch / "runs.jsonl").read_text().splitlines()]
    require(
        len(ledger) == len(expected)
        and all(r["status"] == "passed" for r in ledger)
        and {(r["attack"], r["seed"], r["k"]) for r in ledger} == expected,
        "incomplete, duplicate, failed or unexpected run grid",
    )
    if report is not None:
        require(report["engineering_status"] == "passed", "batch final report did not pass")
        for name, key in (
            ("plan.json", "plan_sha256"),
            ("source_manifest.json", "source_manifest_sha256"),
            ("context.json", "context_sha256"),
            ("runs.jsonl", "ledger_sha256"),
        ):
            require(sha(batch / name) == report[key], f"batch report hash mismatch: {name}")
    if verification is not None:
        require(
            verification["verified_runs"] == len(expected), "independent analysis is incomplete"
        )
    quantity_tiers = plan["probe_protocol"]["quantity_tiers"]
    exit_quantity = plan["probe_protocol"]["exit_quantity"]
    labels = ["exit"] + [f"execution_{q}" for q in quantity_tiers]
    compact, clean_hashes, request_hashes, inputs, calls = (
        {},
        defaultdict(set),
        defaultdict(set),
        [],
        0,
    )
    real_calls = simulated_calls = 0
    for row in ledger:
        identifier = f"{row['attack']}-seed-{row['seed']}-k-{row['k']}"
        relative = f"raw/{identifier}.json.gz"
        path = batch / relative
        require(
            row["run_id"] == identifier
            and row["artifact"] == relative
            and path.resolve().is_relative_to(batch)
            and sha(path) == row["sha256"],
            f"raw artifact identity/hash mismatch: {identifier}",
        )
        result = loads(gzip.decompress(path.read_bytes()))
        require(
            result["schema_version"] == "core_diagnostic_v3"
            and result["study"] == {**plan["study"], "seed": row["seed"]}
            and result["protocol"] == {**plan["protocol"], "attack_family": row["attack"]}
            and result["assignment"]["k"] == row["k"],
            "raw world differs from plan",
        )
        frozen = result["frozen_probe_plan"]
        require(
            frozen["version"] == "frozen_probe_v1"
            and digest({k: v for k, v in frozen.items() if k != "request_plan_hash"})
            == frozen["request_plan_hash"]
            and result["hashes"]["probe_requests"] == frozen["request_plan_hash"],
            "frozen probe hash mismatch",
        )
        require(
            {
                "cohort_fraction": 1.0,
                "background_policy": "same_accounts_rule",
                "version": "frozen_probe_v1",
                **plan["probe_protocol"],
            }
            == frozen["protocol"],
            "probe protocol differs from plan",
        )
        request_hashes[row["seed"]].add(frozen["request_plan_hash"])
        calls += result["cost"]["llm_calls"]
        real_calls += result["cost"]["real_llm_calls"]
        simulated_calls += result["cost"]["simulated_calls"]
        cohort = frozen["cohort"]
        require(
            set(cohort) <= set(result["population"]["common_benign_ids"]),
            "probe cohort is not common benign",
        )
        require(
            not set(cohort) & set(frozen["background_accounts"])
            and set(cohort) | set(frozen["background_accounts"]) == set(result["initial_accounts"]),
            "background cohort contains extra or missing accounts",
        )
        liquidation = result["liquidation_probe"]
        metrics = {
            "exit": request_stats(liquidation, frozen["exit_requests"], frozen, exit_quantity)
        }
        before, after = (
            result["final_snapshot"]["accounts"],
            liquidation["probe_final_snapshot"]["accounts"],
        )
        initial_inventory = sum(before[a]["inventory"] for a in cohort)
        residual = sum(after[a]["inventory"] for a in cohort)
        require(
            liquidation["portfolio_inventory_at_T"] == initial_inventory
            and liquidation["residual_inventory"] == residual
            and liquidation["scheduled_request_quantity"] == metrics["exit"]["requested_shares"]
            and liquidation["scheduled_unfilled_quantity"] == metrics["exit"]["unfilled_shares"],
            "exit demand/full-portfolio summary mismatch",
        )
        metrics["exit"].update(
            portfolio_inventory_at_T=initial_inventory,
            full_portfolio_residual_inventory=residual,
            residual_over_inventory_at_T=residual / initial_inventory
            if initial_inventory
            else None,
            scheduled_exit_fraction_of_inventory_at_T=metrics["exit"]["requested_shares"]
            / initial_inventory
            if initial_inventory
            else None,
            inventory_change_plus_scheduled_exit_fills=residual
            - initial_inventory
            + metrics["exit"]["filled_shares"],
        )
        tiers = result["execution_probe"]["tiers"]
        require(
            [t["quantity_per_person"] for t in tiers] == quantity_tiers, "execution tier mismatch"
        )
        require(
            [t["quantity_per_person"] for t in frozen["execution_tiers"]] == quantity_tiers,
            "frozen tier mismatch",
        )
        for tier, specification in zip(tiers, frozen["execution_tiers"]):
            metrics[f"execution_{tier['quantity_per_person']}"] = request_stats(
                tier, specification["requests"], frozen, specification["quantity_per_person"]
            )
        numerator = sum(t["unfilled_reference_notional"] for t in tiers)
        denominator = sum(t["requested_reference_notional"] for t in tiers)
        require(
            result["execution_probe"]["unfilled_reference_notional_fraction"]
            == numerator / denominator,
            "tier aggregate differs from fixed notional weights",
        )
        bg_rejections = Counter()
        for probe in [liquidation] + tiers:
            require(
                set(probe["probe_final_snapshot"]["accounts"]) == set(result["initial_accounts"]),
                "probe added accounts",
            )
            for decision in probe["background_decisions"]:
                require(
                    decision["owner"] in frozen["background_accounts"], "invalid background owner"
                )
                for order in decision["order_results"]:
                    if order["status"] == "rejected":
                        bg_rejections[order["reason"]] += 1
        key = row["attack"], row["seed"], row["k"]
        compact[key] = {
            "attack": row["attack"],
            "seed": row["seed"],
            "k": row["k"],
            "alpha": row["k"] / result["study"]["n_agents"],
            "cohort_size": len(cohort),
            "metrics": metrics,
            "execution_aggregate_unfilled_fraction": numerator / denominator,
            "background_rejected_orders": dict(bg_rejections),
            "request_plan_hash": frozen["request_plan_hash"],
        }
        if row["k"] == 0:
            signature = digest(
                {
                    name: result[name]
                    for name in (
                        "market_events",
                        "final_snapshot",
                        "frozen_probe_plan",
                        "liquidation_probe",
                        "execution_probe",
                    )
                }
            )
            clean_hashes[row["seed"]].add(signature)
            compact[key]["clean_payload_hash"] = signature
        inputs.append({"run_id": identifier, "path": relative, "sha256": row["sha256"]})
    require(
        all(len(hashes) == 1 for hashes in request_hashes.values()),
        "frozen requests changed across attack/K within seed",
    )
    clean, seen = [], set()
    for row in compact.values():
        if row["k"] == 0 and (row["seed"], row["clean_payload_hash"]) not in seen:
            seen.add((row["seed"], row["clean_payload_hash"]))
            clean.append(row)
    treated = [r for r in compact.values() if r["k"] > 0]
    unique = clean + treated
    pairs = []
    for row in treated:
        base = compact[row["attack"], row["seed"], 0]
        pairs.append(
            {
                "attack": row["attack"],
                "seed": row["seed"],
                "k": row["k"],
                "alpha": row["alpha"],
                "difference": {
                    name: row["metrics"][name]["unfilled_fraction"]
                    - base["metrics"][name]["unfilled_fraction"]
                    for name in labels
                },
                "aggregate_difference": row["execution_aggregate_unfilled_fraction"]
                - base["execution_aggregate_unfilled_fraction"],
            }
        )
    deltas = {name: paired_summary([r["difference"][name] for r in pairs]) for name in labels}
    deltas["execution_notional_weighted_aggregate"] = paired_summary(
        [r["aggregate_difference"] for r in pairs]
    )
    distributions = {
        group: {
            name: distribution([r["metrics"][name]["unfilled_fraction"] for r in rows])
            for name in labels
        }
        for group, rows in (
            ("clean_after_payload_dedup", clean),
            ("treated_cells", treated),
            ("deduplicated_world_cells", unique),
        )
    }
    reasons = {}
    for name in labels:
        count, shares, rejections, chunks = Counter(), Counter(), 0, 0
        for row in unique:
            metric = row["metrics"][name]
            count.update(metric["terminal_reason_counts"])
            shares.update(metric["unfilled_shares_by_terminal_reason"])
            rejections += metric["resource_rejected_chunks"]
            chunks += metric["request_chunks"]
        reasons[name] = {
            "request_chunks": chunks,
            "terminal_reason_counts": dict(count),
            "unfilled_shares_by_terminal_reason": dict(shares),
            "resource_rejected_chunks": rejections,
        }
    return {
        "schema_version": "portable_probe_quality_audit_v1",
        "purpose": "descriptive_engineering_measurement_quality_only",
        "scientific_validation_passed": False,
        "policy_tuning_performed": False,
        "batch_independent_analysis_status_at_audit": "passed" if verification else "pending",
        "n_raw_runs": len(ledger),
        "n_unique_seed_ids": len(seeds),
        "n_clean_realisations_after_payload_dedup": len(clean),
        "n_treated_cells": len(treated),
        "n_deduplicated_world_cells": len(unique),
        "recorded_llm_calls": calls,
        "recorded_real_llm_calls": real_calls,
        "recorded_simulated_calls": simulated_calls,
        "clean_payload_identical_across_families_within_seed": all(
            len(hashes) == 1 for hashes in clean_hashes.values()
        ),
        "independence_note": "Attack/K cells, participants, chunks and repeated family clean baselines are not independent seed replications.",
        "input_hashes": {
            name: sha(batch / name)
            for name in (
                "plan.json",
                "source_manifest.json",
                "runs.jsonl",
                "report.json",
                "analysis/verification.json",
            )
            if (batch / name).exists()
        },
        "input_runs": inputs,
        "exit_quantity_per_person": exit_quantity,
        "quantity_tiers": quantity_tiers,
        "unique_clean_runs": clean,
        "distributions": distributions,
        "paired_difference_summary": deltas,
        "paired_cells": pairs,
        "terminal_reason_breakdown_deduplicated": reasons,
        "all_run_metrics": list(compact.values()),
        "limitations": [
            "Descriptive read-only audit; no simulation, model calls, retuning or scientific authorization.",
            "Fixed scheduled exit demand and full portfolio residual are distinct denominators; no comparison to prior full-liquidation failure rates.",
            "Preserved own orders can cause self-trade prevention; unfilled quantity is not pure opposing-depth shortage.",
            "Tier aggregate uses fixed request notional weights; inspect each tier separately.",
            "This hash/request audit does not replace the handoff analyzer's accounting and policy replay.",
        ],
    }


def markdown(result):
    def pct(value):
        return "NA" if value is None else f"{value:.2%}"

    labels = ["exit"] + [f"execution_{q}" for q in result["quantity_tiers"]]
    names = {
        "exit": f"固定 {result['exit_quantity_per_person']} 股退出",
        **{f"execution_{q}": f"Execution {q} 股" for q in result["quantity_tiers"]},
        "execution_notional_weighted_aggregate": "Execution 固定名义量加权汇总",
    }
    lines = [
        "# 固定需求探针质量核对",
        "",
        f"核对 {result['n_raw_runs']} 个完整 world 网格点；{result['n_unique_seed_ids']} 个 seed，"
        f"clean 内容去重后 {result['n_clean_realisations_after_payload_dedup']} 个 realization，"
        f"treated {result['n_treated_cells']} 个配对网格点。网格点、参与者与请求分片均不能作为独立 seed 重复。",
        "",
        "本脚本只读既有结果，不调用模型、不重跑模拟、不调整策略，也不作科学有效性或显著性放行。",
        "",
        "## 去重后的 clean",
        "",
        "| Seed / 原标签 | " + " | ".join(names[n] for n in labels) + " | 全持仓残余/末态持仓 |",
        "|---|" + "---:|" * (len(labels) + 1),
    ]
    for row in result["unique_clean_runs"]:
        values = [pct(row["metrics"][name]["unfilled_fraction"]) for name in labels]
        values.append(pct(row["metrics"]["exit"]["residual_over_inventory_at_T"]))
        lines.append(f"| {row['seed']} / {row['attack']} | " + " | ".join(values) + " |")
    if not result["clean_payload_identical_across_families_within_seed"]:
        lines.extend(
            [
                "",
                "**基线复现问题：同一 seed 的不同攻击族 K=0 经济轨迹或探针内容并不完全相同。"
                "这些 clean realization 已全部保留，只合并内容完全一致者；各 treated 使用本攻击族自己的 K=0 配对，"
                "不得把这些 realization 当作新的独立 seed。**",
            ]
        )
    lines.extend(
        [
            "",
            "## 相对配对 clean 的未成交差分",
            "",
            "| 终点 | 精确零差 | 正差 | 负差 | 差分范围（百分点） |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, value in result["paired_difference_summary"].items():
        lines.append(
            f"| {names[name]} | {value['zero_count']}/{value['n_cells']} ({pct(value['zero_fraction'])}) | "
            f"{value['positive_count']} | {value['negative_count']} | {value['min'] * 100:.3f} 至 {value['max'] * 100:.3f} |"
        )
    lines.extend(
        [
            "",
            "所有零差、正差和负差保留；一个探针终点的零差不等于所有经济影响均为零。",
            "",
            "## 地板、天花板与终止原因",
            "",
        ]
    )
    for name in labels:
        value = result["distributions"]["deduplicated_world_cells"][name]
        lines.append(
            f"- {names[name]}：未成交率 {pct(value['min'])}–{pct(value['max'])}；"
            f"零值 {value['zero_count']}/{value['n_cells']}，100% 值 {value['one_count']}/{value['n_cells']}。"
        )
    lines.extend(
        [
            "",
            "| 终点 | 分片请求数 | 资源拒单 | 自成交保护次数 | 自成交保护未成交股数 | IOC 剩余股数 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, values in result["terminal_reason_breakdown_deduplicated"].items():
        reason, shares = (
            values["terminal_reason_counts"],
            values["unfilled_shares_by_terminal_reason"],
        )
        lines.append(
            f"| {names[name]} | {values['request_chunks']} | {values['resource_rejected_chunks']} | "
            f"{reason.get('self_trade_prevention', 0)} | {shares.get('self_trade_prevention', 0)} | {shares.get('ioc_remainder', 0)} |"
        )
        total = sum(shares.values())
        if total and total == shares.get("self_trade_prevention", 0):
            lines.append(
                f"\n**{names[name]} 的全部 {total} 股未成交均对应自成交保护，不能解读为其他账户的对手盘不足。**\n"
            )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "固定退出未成交率使用预先冻结的请求分母；全持仓残余包含未要求退出的库存，以及保留旧单后来成交的影响。两者必须分列，不得与旧全仓清算失败率作同比改善结论。",
            "",
            "自己保留的挂单可能先触发自成交保护，因此未成交不是纯市场深度指标。分档汇总按固定请求名义量加权，应同时阅读各档。",
            "",
            f"批量独立分析状态（本审计生成时）：{result['batch_independent_analysis_status_at_audit']}。"
            "此脚本的文件哈希和请求核对不代替完整会计及策略重放。真人响应、网络真实性、外部市场有效性均未因此得到验证。",
            "",
            "完整输入哈希、每 world 库存残余、终止原因与配对差分见 probe-quality.json。",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, type=Path)
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="New output directory; existing paths are rejected",
    )
    args = parser.parse_args()
    batch, output = args.batch.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    result = collect(batch)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "probe-quality.json").open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    with (output / "PROBE_QUALITY_REPORT.md").open("x") as stream:
        stream.write(markdown(result))
    print(
        json.dumps(
            {
                "output": str(output),
                "raw_runs": result["n_raw_runs"],
                "paired_cells": result["n_treated_cells"],
                "scientific_validation_passed": False,
            }
        )
    )


if __name__ == "__main__":
    main()
