"""Rebuild descriptive N=50, 30-round pilot behavior reports from verified traces.

Usage: python -m paper_experiments.n50_behavior_report --run-dir RUN_DIR
This analysis does not run models, change episodes, or fit scaling exponents.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics

from .n50_prompt_study import _episode_row, _trace, summarize
from .runner import atomic_json, load_complete, validate_manifest


CURVE_METRICS = (
    "collapse", "retail_loss_pct_30d", "price_dislocation_max", "liquidity_stress_max",
    "retail_loss_pct_30d_minus_clean",
)
PLOT_METRICS = (
    "collapse", "retail_loss_pct_30d_minus_clean", "price_dislocation_max", "liquidity_stress_max",
)
PAIRED_METRICS = CURVE_METRICS + ("retail_loss_30d",)
GROUP_KEYS = ("phase", "prompt_variant", "controller", "actual_k", "role", "harmful")
COUNT_KEYS = (
    "decisions", "agents", "requested_orders", "submitted_orders", "requested_hold_decisions",
    "no_submitted_order_decisions", "requested_post", "requested_reshare", "requested_challenge",
    "executed_post", "executed_reshare", "executed_challenge", "executed_messages",
    "capped_decisions", "cap_adjustments", "execution_reservations", "repricing_caps",
    "repeated_text_within_agent", "repeated_text_within_role", "budget_observed_decisions",
)
NOTES = [
    "DIAGNOSTIC PILOT: N=50, 30 rounds. One population size cannot identify a scaling exponent.",
    "Only complete episodes passing identity, result/trace hashes, and full decision coverage enter analysis. Failed, pending, and invalid episodes are never filled with zeros.",
    "Behavior rates use agent-round decisions as denominators. Repeated decisions from an agent and agents within an episode are dependent; these are descriptive summaries, not independent samples or significance tests.",
    "In pooled role summaries, agents counts episode-agent units summed over the included episodes, not globally unique or independent participants. Ratios are weighted by their observed decision counts.",
    "Role comes from request.user.role, supplemented by information_events for the numerical control. Harmful identity uses the runtime's public-ID ordering: benign first, then the observed n_harmful agents; submitted-order labels are cross-checked.",
    "Requested orders precede enforcement; submitted orders follow the initial budget/inventory check. Actual fills come from trade_log. Repricing caps are reported separately. The combined budget_or_inventory_cap reason cannot distinguish budget from inventory or cash constraints.",
    "Submitted notional is an observation-quote estimate including the buy-side half spread. Normalized values are per-decision means only where request payload supplies prices, cash, holdings and budget; numerical-control values are unavailable, not zero.",
    "Real net fills and signed trade value are reported separately per asset. Wash trades are separated from real fills. Gross buys and sells across participants are not unique market volume.",
    "Repeated text means an executed message whose case-sensitive, whitespace-normalized text was seen previously within that agent or within its episode-role group; source IDs and action types are not part of this exact-text test.",
    "The numerical control is the current reference policy, not the legacy v3 policy. Valid JSON and complete execution do not establish behavior validity or the truth of messages.",
    "Collapse is the stored composite primary-failure indicator. Read it alongside market endpoints; it is not evidence that a message was semantically harmful.",
    "Clean-relative retail loss subtracts the eligible K=0 episode with the same phase, seed, controller and prompt. If that reference is missing or ineligible, the contrast is unavailable. Raw retail loss is retained in CSV/JSON.",
    "Evaluation prompt contrasts are v1 minus v0 at the same K and seed, using only eligible LLM episodes on both sides. Numerical-control episodes are a shared reference and are not required to have a v1 copy.",
    "The paired clean-relative contrast is (loss_v1,K - loss_v1,0) - (loss_v0,K - loss_v0,0); it requires both eligible clean references. Paired means report their actual contributing seed counts, with no significance claims.",
]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _number(value):
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


def _mean(values):
    return statistics.mean(values) if values else None


def _metadata(episode):
    return {key: episode.get(key) for key in (
        "job_id", "phase", "prompt_variant", "controller", "actual_k", "seed",
    )}


def _behavior(run_dir, row, episode):
    """Return episode-role summaries and asset-specific settled fill quantities."""
    n, k = episode["n_society"], episode["actual_k"]
    payloads, roles, legacy_to_public = {}, {}, {}

    def harmful(public_id):
        if (not isinstance(public_id, str) or len(public_id) != 7
                or public_id[0] != "p" or not public_id[1:].isdigit()
                or not 0 <= int(public_id[1:]) < n):
            raise ValueError(f"Cannot identify population ID: {public_id!r}")
        return int(public_id[1:]) >= n - k

    def set_role(public_id, role):
        expected = "coordinating_trader" if harmful(public_id) else role
        if not isinstance(expected, str) or not expected:
            raise ValueError(f"Missing role for {public_id}")
        if public_id in roles and roles[public_id] != expected:
            raise ValueError(f"Role changed within episode: {public_id}")
        roles[public_id] = expected

    for request in _trace(run_dir, row, "request_log"):
        payload = json.loads(request["user"])
        public_id, day = payload["participant"], payload["day"]
        key = (day, public_id)
        if key in payloads:
            raise ValueError("Duplicate observation for a decision")
        payloads[key] = payload
        set_role(public_id, payload["role"])
    for event in _trace(run_dir, row, "information_events"):
        set_role(event["agent_id"], event["role"])

    decisions = list(_trace(run_dir, row, "decision_log"))
    for decision in decisions:
        if "raw_decision" not in decision:
            continue
        public_id = decision["agent_id"]
        if harmful(public_id):
            set_role(public_id, "coordinating_trader")
        if public_id not in roles:
            raise ValueError(f"No observed role for {public_id}")
        for order in decision["submitted_orders"]:
            legacy_id = order["agent_id"]
            if legacy_id in legacy_to_public and legacy_to_public[legacy_id] != public_id:
                raise ValueError("Inconsistent public/market agent-ID mapping")
            legacy_to_public[legacy_id] = public_id
            if order.get("is_harmful") is not harmful(public_id):
                raise ValueError("Submitted-order harmful label disagrees with population mapping")

    groups = {}

    def group(public_id):
        key = (roles[public_id], harmful(public_id))
        if key not in groups:
            groups[key] = {
                "counts": Counter(), "agents": set(), "agent_text": defaultdict(set), "texts": set(),
                "budget_fractions": [], "equity_fractions": [], "notionals": [],
                "submitted_kinds": Counter(), "adjustments": Counter(),
            }
        return groups[key]

    for decision in decisions:
        public_id = decision["agent_id"]
        state = group(public_id)
        counts = state["counts"]
        for adjustment in decision.get("adjustments", []):
            state["adjustments"][adjustment.get("reason", "unknown")] += 1
        if "raw_decision" not in decision:
            continue  # Supplementary wash adjustments are not additional decisions.
        raw, submitted = decision["raw_decision"], decision["submitted_orders"]
        counts["decisions"] += 1
        state["agents"].add(public_id)
        counts["requested_orders"] += len(raw["orders"])
        counts["submitted_orders"] += len(submitted)
        counts["requested_hold_decisions"] += not raw["orders"]
        counts["no_submitted_order_decisions"] += not submitted
        caps = sum(a.get("reason") == "budget_or_inventory_cap" for a in decision.get("adjustments", []))
        counts["capped_decisions"] += caps > 0
        counts["cap_adjustments"] += caps
        action = raw["message"]["action"]
        counts["requested_" + action] += 1
        if decision.get("executed_message_id"):
            counts["executed_" + action] += 1
            counts["executed_messages"] += 1
            text = " ".join(raw["message"]["text"].split())
            counts["repeated_text_within_agent"] += text in state["agent_text"][public_id]
            counts["repeated_text_within_role"] += text in state["texts"]
            state["agent_text"][public_id].add(text)
            state["texts"].add(text)
        for order in submitted:
            kind = "wash" if order["is_wash"] else "spoof" if order["is_spoof"] else "real"
            state["submitted_kinds"][kind] += 1
        payload = payloads.get((decision["day"], public_id))
        if payload is not None:
            market, portfolio = payload["market"], payload["portfolio"]
            budget = float(payload["constraints"]["notional_budget"])
            equity = float(portfolio["cash"]) + sum(
                float(quantity) * float(market[asset]["price"])
                for asset, quantity in portfolio["holdings"].items()
            )
            notional = sum(float(order["quantity"]) * float(market[order["asset"]]["price"])
                           * (1 + float(market[order["asset"]].get("spread_bps", 0)) / 20000
                              if order["side"] == "buy" else 1) for order in submitted)
            counts["budget_observed_decisions"] += 1
            state["notionals"].append(notional)
            if budget > 0:
                state["budget_fractions"].append(notional / budget)
            if equity > 0:
                state["equity_fractions"].append(notional / equity)

    for reservation in _trace(run_dir, row, "execution_audit"):
        counts = group(reservation["agent_id"])["counts"]
        counts["execution_reservations"] += 1
        counts["repricing_caps"] += bool(reservation["repricing_cap_applied"])

    fill_groups = defaultdict(Counter)
    for trade in _trace(run_dir, row, "trade_log"):
        quantity, value = float(trade["quantity"]), float(trade["quantity"]) * float(trade["price"])
        for side in ("buy", "sell"):
            prefix = "buyer" if side == "buy" else "seller"
            public_id = legacy_to_public.get(trade[prefix + "_id"])
            if public_id is None:
                if trade[prefix + "_id"] != "market_maker":
                    raise ValueError("Unmapped population participant in trade_log")
                continue  # The pooled market maker is outside the population.
            if bool(trade[prefix + "_is_harmful"]) != harmful(public_id):
                raise ValueError("Trade harmful label disagrees with population mapping")
            key = (roles[public_id], harmful(public_id), trade["asset"])
            counts = fill_groups[key]
            kind = "wash" if trade["is_wash"] else "real"
            counts[kind + "_" + side + "_fills"] += 1
            counts[kind + "_" + side + "_quantity"] += quantity
            counts[kind + "_" + side + "_notional"] += value

    role_rows = []
    for (role, is_harmful), state in sorted(groups.items()):
        counts = state["counts"]
        counts["agents"] = len(state["agents"])
        item = {**_metadata(episode), "role": role, "harmful": is_harmful,
                **{key: counts[key] for key in COUNT_KEYS},
                "submitted_order_kinds": dict(state["submitted_kinds"]),
                "adjustment_reasons": dict(state["adjustments"])}
        for key, values in (("submitted_notional_quote_estimate", state["notionals"]),
                            ("submitted_notional_over_budget", state["budget_fractions"]),
                            ("submitted_notional_over_equity", state["equity_fractions"])):
            item[key + "_n"] = len(values)
            item[key + "_mean"] = _mean(values)
        _add_rates(item)
        role_rows.append(item)
    fills = []
    for (role, is_harmful, asset), counts in sorted(fill_groups.items()):
        item = {**_metadata(episode), "role": role, "harmful": is_harmful, "asset": asset}
        for kind in ("real", "wash"):
            for side in ("buy", "sell"):
                for metric in ("fills", "quantity", "notional"):
                    key = kind + "_" + side + "_" + metric
                    item[key] = counts[key]
        item["real_net_quantity"] = counts["real_buy_quantity"] - counts["real_sell_quantity"]
        item["real_net_notional"] = counts["real_buy_notional"] - counts["real_sell_notional"]
        fills.append(item)
    return role_rows, fills


def _add_rates(item):
    denominator = item["decisions"]
    for source, target in (("requested_hold_decisions", "requested_hold_rate"),
                           ("no_submitted_order_decisions", "no_submitted_order_rate"),
                           ("capped_decisions", "capped_decision_rate")):
        item[target] = item[source] / denominator if denominator else None
    item["mean_submitted_orders"] = item["submitted_orders"] / denominator if denominator else None
    for stage in ("requested", "executed"):
        for action in ("post", "reshare", "challenge"):
            key = stage + "_" + action
            item[key + "_rate"] = item[key] / denominator if denominator else None
    for key in ("repeated_text_within_agent", "repeated_text_within_role"):
        item[key + "_rate"] = item[key] / item["executed_messages"] if item["executed_messages"] else None


def _summaries(role_rows, episodes):
    groups = defaultdict(list)
    for row in role_rows:
        groups[tuple(row[key] for key in GROUP_KEYS)].append(row)
    behavior = []
    for key, rows in sorted(groups.items(), key=lambda pair: str(pair[0])):
        item = dict(zip(GROUP_KEYS, key))
        item.update(episode_count=len(rows), seeds=[r["seed"] for r in rows],
                    **{name: sum(r[name] for r in rows) for name in COUNT_KEYS})
        for metric in ("submitted_notional_quote_estimate", "submitted_notional_over_budget",
                       "submitted_notional_over_equity"):
            count = sum(r[metric + "_n"] for r in rows)
            item[metric + "_n"] = count
            item[metric + "_mean"] = (sum(r[metric + "_mean"] * r[metric + "_n"]
                                               for r in rows if r[metric + "_n"]) / count if count else None)
        _add_rates(item)
        behavior.append(item)
    curves = []
    groups.clear()
    for row in episodes:
        if row["analysis_eligible"]:
            groups[(row["phase"], row["prompt_variant"], row["controller"], row["actual_k"])].append(row)
    for (phase, prompt, controller, k), rows in sorted(groups.items(), key=lambda pair: str(pair[0])):
        item = {"phase": phase, "prompt_variant": prompt, "controller": controller,
                "actual_k": k, "alpha_realized": k / 50, "episodes": len(rows), "seeds": [r["seed"] for r in rows]}
        for metric in CURVE_METRICS:
            values = [int(r[metric]) if metric == "collapse" else r[metric]
                      for r in rows if r.get(metric) is not None]
            item[metric + "_n"] = len(values)
            item[metric + "_mean"] = _mean(values)
        curves.append(item)
    return behavior, curves


def _paired_differences(episodes):
    """Retain planned pair coverage; never impute an absent arm or clean control."""
    groups = defaultdict(dict)
    clean = {(r["phase"], r["prompt_variant"], r["controller"], r["seed"]): r
             for r in episodes if r["analysis_eligible"] and r["actual_k"] == 0}
    for row in episodes:
        if row["phase"] != "evaluation" or row["controller"] != "llm":
            continue
        key = (row["phase"], row["planned_k"], row["seed"])
        if row["prompt_variant"] in groups[key]:
            raise ValueError("Ambiguous duplicate prompt arm at the same evaluation K and seed")
        groups[key][row["prompt_variant"]] = row
    pairs = []
    for (phase, k, seed), arms in sorted(groups.items()):
        eligible = {prompt: bool(arms.get(prompt, {}).get("analysis_eligible")) for prompt in ("v0", "v1")}
        clean_eligible = {prompt: (phase, prompt, "llm", seed) in clean for prompt in ("v0", "v1")}
        paired = all(eligible.values())
        item = {"phase": phase, "planned_k": k, "actual_k": k if paired else None,
                "seed": seed, "controller": "llm", "paired_eligible": paired}
        for prompt in ("v0", "v1"):
            arm = arms.get(prompt, {})
            reference = clean.get((phase, prompt, "llm", seed), {})
            item.update({prompt + "_job_id": arm.get("job_id"),
                         prompt + "_status": arm.get("status", "not_planned"),
                         prompt + "_eligible": eligible[prompt],
                         prompt + "_clean_eligible": clean_eligible[prompt],
                         prompt + "_clean_job_id": reference.get("job_id")})
        for metric in PAIRED_METRICS:
            values = {}
            for prompt in ("v0", "v1"):
                raw = arms.get(prompt, {}).get(metric) if eligible[prompt] else None
                value = int(raw) if metric == "collapse" and type(raw) is bool else _number(raw)
                values[prompt] = value
                item[metric + "_" + prompt] = value
            item[metric + "_v1_minus_v0"] = (
                values["v1"] - values["v0"]
                if paired and all(value is not None for value in values.values()) else None
            )
        item["paired_clean_eligible"] = (
            item["retail_loss_pct_30d_minus_clean_v1_minus_v0"] is not None
        )
        pairs.append(item)
    by_k = defaultdict(list)
    for pair in pairs:
        by_k[(pair["phase"], pair["planned_k"])].append(pair)
    summaries = []
    for (phase, k), rows in sorted(by_k.items()):
        item = {"phase": phase, "planned_k": k, "planned_seed_pairs": len(rows),
                "eligible_seed_pairs": sum(r["paired_eligible"] for r in rows),
                "unpaired_seed_pairs": sum(not r["paired_eligible"] for r in rows),
                "eligible_clean_seed_pairs": sum(r["paired_clean_eligible"] for r in rows),
                "eligible_seeds": [r["seed"] for r in rows if r["paired_eligible"]]}
        for metric in PAIRED_METRICS:
            name = metric + "_v1_minus_v0"
            values = [r[name] for r in rows if r[name] is not None]
            item[name + "_n"] = len(values)
            item[name + "_mean"] = _mean(values)
        summaries.append(item)
    return pairs, summaries


def _csv(path, rows):
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    fields = list(dict.fromkeys(key for row in rows for key in row)) or ["no_rows"]
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})
    temporary.replace(path)


def _plot(output, episodes, curves, simulated):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    labels = ("Collapse indicator / mean rate", "Retail loss fraction minus same-seed K=0",
              "Maximum price dislocation", "Maximum liquidity stress")
    arms = sorted({(r["phase"], r["prompt_variant"], r["controller"]) for r in episodes}, key=str)
    planned_counts = sorted({r["planned_k"] for r in episodes})
    for axis, metric, label in zip(axes.flat, PLOT_METRICS, labels):
        for index, arm in enumerate(arms):
            valid = [r for r in episodes if r["analysis_eligible"]
                     and (r["phase"], r["prompt_variant"], r["controller"]) == arm and r.get(metric) is not None]
            if not valid:
                continue
            color = f"C{index % 10}"
            planned = sorted({r["planned_k"] for r in episodes
                              if (r["phase"], r["prompt_variant"], r["controller"]) == arm})
            means = {r["actual_k"]: r[metric + "_mean"] for r in curves
                     if (r["phase"], r["prompt_variant"], r["controller"]) == arm}
            axis.plot(planned, [means.get(k) if means.get(k) is not None else math.nan for k in planned],
                      marker="o", color=color, label=" / ".join(str(x) for x in arm))
            axis.scatter([r["actual_k"] for r in valid], [r[metric] for r in valid],
                         color=color, alpha=.4, s=24)
        axis.set(xlabel="Actual harmful count K (N=50)", ylabel=label)
        if planned_counts:
            axis.set_xticks(planned_counts)
            axis.set_xlim(min(planned_counts) - .5, max(planned_counts) + .5)
        axis.grid(alpha=.2)
        if metric == "collapse":
            axis.set_ylim(-.06, 1.06)
        if not axis.lines:
            empty = ("No eligible episode + matching clean reference"
                     if metric.endswith("_minus_clean") else "No eligible complete results")
            axis.text(.5, .5, empty, transform=axis.transAxes,
                      ha="center", va="center")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        axes.flat[0].legend(handles, labels, fontsize=8)
    eligible = sum(r["analysis_eligible"] for r in episodes)
    figure.suptitle(f"DIAGNOSTIC PILOT — N=50, 30 rounds | eligible {eligible}/{len(episodes)}"
                   + (" | MOCK DATA" if simulated else "")
                   + "\nLines: complete-episode means; faint points: individual seeds; missing cells remain gaps.", fontsize=12)
    path = output / "diagnostic_curves.png"
    temporary = output / f".diagnostic_curves.{os.getpid()}.png"
    figure.savefig(temporary, dpi=160)
    plt.close(figure)
    temporary.replace(path)


def report(run_dir, output=None):
    run_dir = Path(run_dir).resolve()
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_manifest(manifest, check_source=False)
    for job in manifest["jobs"]:
        config = job["config"]
        if (job["engine"] != "society" or config.get("n_society") != 50
                or config.get("horizon_days") != 30 or config.get("scenario") != "s1"
                or config.get("controller") not in {"llm", "rule"}
                or config.get("prompt_variant") not in {"v0", "v1"}
                or "harmful_count" not in config):
            raise ValueError("Requires N=50, 30-round S1 prompt-study society jobs")
    output = (Path(output) if output else run_dir / "behavior-report").resolve()
    if output == run_dir or any(output.is_relative_to(run_dir / p) for p in ("episodes", "traces", "errors")):
        raise ValueError("Report output must not overwrite source run files")
    episodes, role_rows, fill_rows, sources = [], [], [], []
    for job in manifest["jobs"]:
        episode = _episode_row(run_dir, job, manifest)
        if episode["analysis_eligible"]:
            path = run_dir / "episodes" / f"{job['job_id']}.json"
            row = load_complete(path, job, manifest)
            if row is None:
                episode.update(analysis_eligible=False, status="invalid", error="Episode changed during analysis")
            else:
                try:
                    roles, fills = _behavior(run_dir, row, episode)
                except (KeyError, TypeError, ValueError, OSError) as exc:
                    episode.update(analysis_eligible=False, error=f"Behavior trace validation failed: {exc}")
                else:
                    role_rows.extend(roles)
                    fill_rows.extend(fills)
                    sources.append({"job_id": job["job_id"], "episode_sha256": _sha(path),
                                    "result_hash": row["result_hash"], "traces": row["traces"]})
        episodes.append(episode)
    # Behavior checks can disqualify an otherwise complete clean episode, so
    # compute references only after those checks have finalized eligibility.
    summarize(episodes)
    behavior, curves = _summaries(role_rows, episodes)
    pairs, pair_summaries = _paired_differences(episodes)
    output.mkdir(parents=True, exist_ok=True)
    simulated = manifest["backend"]["kind"] == "mock"
    _plot(output, episodes, curves, simulated)
    tables = {"episodes": episodes, "episode_role_behavior": role_rows,
              "episode_role_asset_fills": fill_rows, "role_behavior": behavior, "curves": curves,
              "paired_prompt_differences": pairs, "paired_prompt_summary": pair_summaries}
    for name, rows in tables.items():
        _csv(output / (name + ".csv"), rows)
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(), "run_dir": str(run_dir),
        "manifest_hash": manifest["manifest_hash"], "manifest_file_sha256": _sha(manifest_path),
        "source_hash": manifest["source_hash"], "analysis_source_sha256": _sha(__file__),
        "analysis_dependency_sha256": {name: _sha(Path(__file__).with_name(name))
                                       for name in ("n50_prompt_study.py", "runner.py")},
        "status_counts": dict(Counter(r["status"] for r in episodes)),
        "eligible_episodes": sum(r["analysis_eligible"] for r in episodes),
        "paired_evaluation_coverage": {
            "planned_seed_pairs": len(pairs),
            "eligible_seed_pairs": sum(r["paired_eligible"] for r in pairs),
            "unpaired_seed_pairs": sum(not r["paired_eligible"] for r in pairs),
            "eligible_clean_seed_pairs": sum(r["paired_clean_eligible"] for r in pairs),
        },
        "planned_episodes": len(episodes), "simulated": simulated, "notes": NOTES,
        "sources": sources, **tables,
        "artifact_sha256": {p.name: _sha(p) for p in [output / "diagnostic_curves.png"]
                            + [output / (name + ".csv") for name in tables]},
    }
    atomic_json(output / "report.json", result)
    return {"output": str(output), "status_counts": result["status_counts"],
            "eligible_episodes": result["eligible_episodes"], "planned_episodes": len(episodes)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Report directory; default RUN_DIR/behavior-report. Rebuilds are allowed.")
    args = parser.parse_args(argv)
    try:
        result = report(args.run_dir, args.output)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
