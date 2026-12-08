"""Clean-only development moment fitting with a frozen independent-seed check.

This fits two marginal market summaries, not human behaviour or a transferable
market simulator. Real-source validation blocks never participate in selection.
"""

from __future__ import annotations

import gzip
import inspect
import itertools
import json
import math
import shutil
import time
from copy import deepcopy
from pathlib import Path
from statistics import median

from wolfbench.artifacts import (
    file_sha256,
    loads_json,
    package_source_manifest,
    read_json,
    write_json,
)
from wolfbench.core.calibration import CalibrationProfile, read_calibration_profile
from wolfbench.core.controllers import MarketPolicy
from wolfbench.core.protocol import StudySpec
from wolfbench.core.runtime import DiagnosticProtocol, run_diagnostic

TRAIN_SEEDS = (17, 29)
VALIDATION_SEEDS = (41, 53)
N_AGENTS, HORIZON, WARMUP = 32, 48, 8
FIT_SOURCE_FILES = frozenset(
    {
        "artifacts.py",
        "attacks/__init__.py",
        "core/market_fit.py",
        "core/calibration.py",
        "core/runtime.py",
        "core/controllers.py",
        "core/market.py",
        "core/protocol.py",
        "core/social.py",
        "core/evaluation.py",
        "core/probes.py",
    }
)


def _fit_source_manifest():
    rows = [row for row in package_source_manifest() if row["path"] in FIT_SOURCE_FILES]
    if {row["path"] for row in rows} != FIT_SOURCE_FILES:
        raise ValueError("fitting dependency source manifest is incomplete")
    return rows


def _verify_run_contract(result):
    from wolfbench.core.probes import restore_primary_book, verify_v3_contract

    population = verify_v3_contract(result)
    restore_primary_book(result, population)


def _positive(value, name):
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be finite and positive")
    try:
        valid = math.isfinite(value) and value > 0
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _targets(block):
    spread = _positive(block["spread_ticks_quantiles"]["p50"], "target spread")
    bid = _positive(block["top_bid_depth_shares_quantiles"]["p50"], "target bid depth")
    ask = _positive(block["top_ask_depth_shares_quantiles"]["p50"], "target ask depth")
    return {
        "median_spread_ticks": spread,
        "median_best_depth_shares": median([bid, ask]),
        "source_bid_depth_median": bid,
        "source_ask_depth_median": ask,
        "quote_coverage_target": 1.0,
    }


def make_fit_protocol(
    profile: CalibrationProfile, *, development_revision: dict | None = None
) -> dict:
    """Only train fields determine targets, candidates and simulation resources."""
    if not isinstance(profile, CalibrationProfile):
        raise TypeError("verified CalibrationProfile required")
    data = profile.to_dict()
    runtime = profile.runtime_parameters
    reference, scale = runtime["reference_price_ticks"], runtime["quantity_scale"]
    p99 = data["train_statistics"]["submission_size_shares_quantiles"]["p99"]
    typical_quantity = data["train_statistics"]["submission_size_shares_quantiles"]["p50"]
    for name, value in (
        ("reference price", reference),
        ("quantity scale", scale),
        ("train P99", p99),
        ("train P50 typical order size", typical_quantity),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    candidates = []
    for index, (offset, probability, lifetime) in enumerate(
        itertools.product((16, 32, 64, 128), (0.35, 0.65, 0.9), (3, 6))
    ):
        candidates.append(
            {
                "candidate_id": f"candidate-{index:02d}",
                "market_policy": MarketPolicy(
                    order_probability=probability,
                    quote_offset_ticks=offset,
                    order_quantity_shares=typical_quantity,
                ).to_dict(),
                "order_lifetime": lifetime,
            }
        )
    return {
        "schema_version": "clean_market_fit_protocol_v2",
        "purpose": "train_only_development_moment_fit",
        "source_profile_sha256": profile.sha256,
        "source_asset": data["source"]["asset"],
        "source_trading_date": data["source"]["trading_date"],
        "train_targets": _targets(data["train_statistics"]),
        "candidate_grid": candidates,
        "train_seeds": list(TRAIN_SEEDS),
        "validation_seeds": list(VALIDATION_SEEDS),
        "n_agents": N_AGENTS,
        "horizon": HORIZON,
        "warmup_ticks": WARMUP,
        "k": 0,
        "llm_count": 0,
        "reference_price_ticks": reference,
        "quantity_scale": scale,
        "typical_order_quantity_shares": typical_quantity,
        "typical_quantity_rule": "normal rule target=train submission P50, constrained by common personal cap and available resources; cap is not the typical order size",
        "development_revision": deepcopy(development_revision)
        if development_revision is not None
        else {
            "kind": "initial_development_fit_with_train_median_order_size",
            "prior_results_inspected": False,
        },
        "initial_inventory": 20 * p99,
        "initial_cash": reference * 20 * p99,
        "endowment_rule": "inventory=20*train submission P99; cash=reference_price*inventory; engineering design, not observed wealth",
        "loss": {
            "formula": "log(sim_spread/train_spread)^2 + log(sim_depth/train_depth)^2 + (1-two_sided_coverage)^2",
            "weights": [1, 1, 1],
            "aggregation": "pool equal scheduled post-warmup ticks across both training seeds; pool bid and ask depths",
            "invalid_policy": "any failed seed or no positive two-sided observations makes candidate ineligible",
            "tie_break": "earlier frozen candidate_grid index",
        },
        "measurement": "one pre-execution public market snapshot per tick; no agent duplication; ticks 8 through 47",
        "validation_role": "independent simulation seeds after selection; compare train and later real-data block without reselection",
        "formal_experiments_authorized": False,
        "limitations": [
            "one previously inspected AAPL day; later real-data block is development validation, not untouched holdout",
            "source snapshots are event-weighted; simulation snapshots are synchronous-tick-weighted",
            "no empirical seconds-per-tick or participant endowment inference",
            "two marginal moments and quote coverage do not validate impact, full liquidity, order-flow or human behaviour",
            "no crypto market validation, no LLM validation, no attack-outcome parameter selection",
        ],
    }


def _development_revision(prior: Path, current_protocol: dict) -> dict:
    summary, old = read_json(prior / "summary.json"), read_json(prior / "protocol.json")
    if (
        summary["status"] != "completed"
        or summary["failed_run_count"] != 0
        or summary["source_unchanged_during_fit"] is not True
        or summary["source_profile_sha256"] != current_protocol["source_profile_sha256"]
        or summary["protocol_sha256"] != file_sha256(prior / "protocol.json")
    ):
        raise ValueError("prior development fit is incomplete or uses different source evidence")
    unchanged = (
        "source_profile_sha256",
        "train_targets",
        "train_seeds",
        "validation_seeds",
        "n_agents",
        "horizon",
        "warmup_ticks",
        "k",
        "llm_count",
        "reference_price_ticks",
        "quantity_scale",
        "initial_inventory",
        "initial_cash",
        "loss",
        "measurement",
    )
    if any(old[key] != current_protocol[key] for key in unchanged):
        raise ValueError(
            "development revision may not change targets, grid dimensions, seeds or endowments"
        )
    current_grid = deepcopy(current_protocol["candidate_grid"])
    for candidate in current_grid:
        del candidate["market_policy"]["order_quantity_shares"]
    if old["candidate_grid"] != current_grid:
        raise ValueError("development revision changed the original candidate grid")
    return {
        "kind": "second_development_iteration_after_residual_inspection",
        "prior_summary_sha256": file_sha256(prior / "summary.json"),
        "prior_protocol_sha256": file_sha256(prior / "protocol.json"),
        "reason": "separate typical normal-order size from personal action cap; fix normal target to train P50",
        "prior_train_and_development_validation_outputs_inspected": True,
        "targets_grid_seeds_and_endowments_changed": False,
        "new_validation_is_untouched": False,
        "attack_outcomes_used": False,
    }


def measure_clean_run(result: dict, *, horizon=HORIZON, warmup_ticks=WARMUP) -> dict:
    """Extract each public market snapshot once, not once per participant."""
    if type(horizon) is not int or type(warmup_ticks) is not int or not 0 <= warmup_ticks < horizon:
        raise ValueError("measurement requires integer 0 <= warmup_ticks < horizon")
    if (
        result["assignment"]["k"] != 0
        or result["study"]["llm_count"] != 0
        or result["study"]["horizon"] != horizon
        or result["formal_experiment"] is not False
        or not result["engineering_checks"]
        or any(v is not True for v in result["engineering_checks"].values())
    ):
        raise ValueError("market fit accepts only complete clean non-LLM engineering runs")
    expected_n = result["study"]["n_agents"]
    views, owners = {}, {}
    fields = ("best_bid", "best_ask", "best_bid_quantity", "best_ask_quantity")
    for record in result["observations"]:
        observation = record["observation"]
        tick, owner = observation["tick"], record["owner"]
        if (
            type(tick) is not int
            or not 0 <= tick < horizon
            or observation["market_observed_at"] != tick
        ):
            raise ValueError("invalid public snapshot time")
        view = tuple(observation[key] for key in fields)
        if tick in views and views[tick] != view:
            raise ValueError("participants did not share one pre-execution market view")
        views[tick] = view
        if owner in owners.setdefault(tick, set()):
            raise ValueError("duplicate participant observation within tick")
        owners[tick].add(owner)
    if set(views) != set(range(horizon)) or any(
        len(group) != expected_n for group in owners.values()
    ):
        raise ValueError("incomplete tick or participant observations")
    rows, spreads, depths = [], [], []
    for tick in range(warmup_ticks, horizon):
        bid, ask, bid_qty, ask_qty = views[tick]
        for quote in (bid, ask):
            if quote is not None and (type(quote) is not int or quote < 1):
                raise ValueError("invalid quote units")
        if any(type(q) is not int or q < 0 for q in (bid_qty, ask_qty)):
            raise ValueError("invalid depth units")
        if (bid is None) != (bid_qty == 0) or (ask is None) != (ask_qty == 0):
            raise ValueError("quote presence disagrees with displayed depth")
        valid = bid is not None and ask is not None
        if valid:
            if bid >= ask:
                raise ValueError("locked or crossed public book")
            spreads.append(ask - bid)
            depths.extend([bid_qty, ask_qty])
        rows.append(
            {
                "tick": tick,
                "best_bid": bid,
                "best_ask": ask,
                "bid_depth": bid_qty,
                "ask_depth": ask_qty,
                "two_sided": valid,
            }
        )
    return {
        "scheduled_ticks": horizon - warmup_ticks,
        "two_sided_ticks": len(spreads),
        "spread_ticks": spreads,
        "best_depth_shares": depths,
        "snapshots": rows,
        "median_spread_ticks": median(spreads) if spreads else None,
        "median_best_depth_shares": median(depths) if depths else None,
        "quote_coverage": len(spreads) / (horizon - warmup_ticks),
    }


def score_measurements(measurements: list[dict], targets: dict) -> dict:
    if not measurements:
        raise ValueError("at least one seed measurement required")
    for measured in measurements:
        if (
            type(measured["scheduled_ticks"]) is not int
            or measured["scheduled_ticks"] <= 0
            or len(measured["spread_ticks"]) > measured["scheduled_ticks"]
            or len(measured["best_depth_shares"]) != 2 * len(measured["spread_ticks"])
        ):
            raise ValueError("inconsistent per-seed measurement counts")
        for value in measured["spread_ticks"] + measured["best_depth_shares"]:
            _positive(value, "observed measurement")
    scheduled = sum(m["scheduled_ticks"] for m in measurements)
    spreads = [value for m in measurements for value in m["spread_ticks"]]
    depths = [value for m in measurements for value in m["best_depth_shares"]]
    if scheduled <= 0 or len(depths) != 2 * len(spreads) or len(spreads) > scheduled:
        raise ValueError("inconsistent measurement counts")
    coverage = len(spreads) / scheduled
    if not spreads:
        return {
            "status": "ineligible_no_two_sided_quotes",
            "loss": None,
            "quote_coverage": coverage,
            "median_spread_ticks": None,
            "median_best_depth_shares": None,
        }
    spread, depth = median(spreads), median(depths)
    spread_term = (
        math.log(
            _positive(spread, "simulated spread")
            / _positive(targets["median_spread_ticks"], "target spread")
        )
        ** 2
    )
    depth_term = (
        math.log(
            _positive(depth, "simulated depth")
            / _positive(targets["median_best_depth_shares"], "target depth")
        )
        ** 2
    )
    coverage_term = (1 - coverage) ** 2
    return {
        "status": "eligible",
        "loss": spread_term + depth_term + coverage_term,
        "components": {
            "spread_log_squared": spread_term,
            "depth_log_squared": depth_term,
            "missing_quote_penalty": coverage_term,
        },
        "quote_coverage": coverage,
        "median_spread_ticks": spread,
        "median_best_depth_shares": depth,
        "scheduled_ticks": scheduled,
        "two_sided_ticks": len(spreads),
    }


def select_candidate(rows: list[dict]) -> dict:
    """Selection sees only train scores; failed replicates are never dropped."""
    eligible = []
    for index, row in enumerate(rows):
        if row["status"] == "eligible":
            loss = row["training_score"]["loss"]
            if type(loss) not in (int, float) or not math.isfinite(loss) or loss < 0:
                raise ValueError("invalid training loss")
            eligible.append((loss, index, row))
    if not eligible:
        raise ValueError("no complete eligible training candidate")
    return min(eligible, key=lambda item: item[:2])[2]


def fit_market(
    profile_bundle: Path, output: Path, *, prior_development_fit: Path | None = None
) -> dict:
    """Freeze 24 candidates, run only clean training worlds, then validate once."""
    parameters = inspect.signature(run_diagnostic).parameters
    if not {"market_policy", "quantity_scale"} <= set(parameters):
        raise RuntimeError("runtime with explicit market_policy and quantity_scale is required")
    profile = read_calibration_profile(Path(profile_bundle))
    protocol = make_fit_protocol(profile)
    if prior_development_fit is not None:
        protocol = make_fit_protocol(
            profile,
            development_revision=_development_revision(Path(prior_development_fit), protocol),
        )
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    raw = output / "raw"
    raw.mkdir()
    source = _fit_source_manifest()
    calibration = output / "calibration"
    (calibration / "evidence").mkdir(parents=True)
    for name in ("manifest.json", "profile.json", "evidence/sample.zip"):
        shutil.copy2(Path(profile_bundle) / name, calibration / name)
    if prior_development_fit is not None:
        (output / "prior_development").mkdir()
        for name in ("summary.json", "protocol.json"):
            shutil.copy2(Path(prior_development_fit) / name, output / "prior_development" / name)
    write_json(output / "protocol.json", protocol)
    write_json(output / "source_manifest.json", source)
    started = time.perf_counter()
    records, candidates = [], []
    failures = []

    def run_one(candidate, seed, phase, ledger):
        identifier = f"{phase}-{candidate['candidate_id']}-seed-{seed}"
        row = {
            "run_id": identifier,
            "phase": phase,
            "candidate_id": candidate["candidate_id"],
            "seed": seed,
        }
        t0 = time.perf_counter()
        measurement = None
        try:
            study = StudySpec(
                N_AGENTS,
                seed,
                HORIZON,
                (0,),
                0,
                "none",
                protocol["initial_cash"],
                protocol["initial_inventory"],
                protocol["reference_price_ticks"],
            )
            settings = DiagnosticProtocol(order_lifetime=candidate["order_lifetime"])
            result = run_diagnostic(
                study,
                0,
                protocol=settings,
                market_policy=MarketPolicy.from_dict(candidate["market_policy"]),
                quantity_scale=protocol["quantity_scale"],
            )
            artifact = raw / f"{identifier}.json.gz"
            encoded = json.dumps(
                result, sort_keys=True, ensure_ascii=False, allow_nan=False
            ).encode()
            with artifact.open("xb") as stream:
                stream.write(gzip.compress(encoded, mtime=0))
            row.update(artifact=str(artifact.relative_to(output)), sha256=file_sha256(artifact))
            measurement = measure_clean_run(result)
            row.update(status="passed", measurement=measurement)
        except Exception as exc:
            row.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        row["elapsed_seconds"] = time.perf_counter() - t0
        records.append(row)
        ledger.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        ledger.flush()
        return row, measurement

    with (output / "runs.jsonl").open("x", encoding="utf-8") as ledger:
        for candidate in protocol["candidate_grid"]:
            runs, measured = [], []
            for seed in TRAIN_SEEDS:
                row, measurement = run_one(candidate, seed, "train", ledger)
                runs.append(row["run_id"])
                if measurement is not None:
                    measured.append(measurement)
            if len(measured) != len(TRAIN_SEEDS):
                score = {"status": "ineligible_failed_seed", "loss": None}
            else:
                score = score_measurements(measured, protocol["train_targets"])
            candidates.append(
                {**candidate, "status": score["status"], "training_score": score, "run_ids": runs}
            )
        write_json(output / "candidates.json", candidates)
        try:
            selected = select_candidate(candidates)
        except ValueError as exc:
            selected = None
            failures.append(str(exc))
        validation = None
        if selected is not None:
            selection = {
                "selected_candidate_id": selected["candidate_id"],
                "selected_market_policy": selected["market_policy"],
                "selected_order_lifetime": selected["order_lifetime"],
                "quantity_scale": protocol["quantity_scale"],
                "training_score": selected["training_score"],
                "source_profile_sha256": profile.sha256,
                "protocol_sha256": file_sha256(output / "protocol.json"),
                "candidates_sha256": file_sha256(output / "candidates.json"),
                "selection_uses": "train seeds and train targets only; frozen before validation runs",
            }
            write_json(output / "selection.json", selection)
            measured, validation_ids = [], []
            for seed in VALIDATION_SEEDS:
                row, measurement = run_one(selected, seed, "validation", ledger)
                validation_ids.append(row["run_id"])
                if measurement is not None:
                    measured.append(measurement)
            # Only now access the later real-data block; never feed it to selection.
            later_targets = _targets(profile.to_dict()["validation_statistics"])
            complete = len(measured) == len(VALIDATION_SEEDS)
            validation = {
                "status": "descriptive_only_no_acceptance_threshold" if complete else "failed_seed",
                "run_ids": validation_ids,
                "later_real_block_targets": later_targets,
                "score_against_train_targets": score_measurements(
                    measured, protocol["train_targets"]
                )
                if complete
                else None,
                "score_against_later_real_block": score_measurements(measured, later_targets)
                if complete
                else None,
                "parameters_reselected": False,
            }
            write_json(output / "validation.json", validation)
            if not complete:
                failures.append("selected candidate validation execution failed")
    if any(row["status"] != "passed" for row in records):
        failures.append("one or more prespecified runs failed; do not consume selection")
    unchanged = _fit_source_manifest() == source
    if not unchanged:
        failures.append("package source changed during fit; do not consume selection")
    report = {
        "schema_version": "clean_market_fit_result_v2",
        "status": "failed" if failures else "completed",
        "scientific_status": "development_moment_fit_not_qualified",
        "formal_experiments_authorized": False,
        "source_profile_sha256": profile.sha256,
        "source_unchanged_during_fit": unchanged,
        "source_manifest_sha256": file_sha256(output / "source_manifest.json"),
        "protocol_sha256": file_sha256(output / "protocol.json"),
        "candidates_sha256": file_sha256(output / "candidates.json"),
        "ledger_sha256": file_sha256(output / "runs.jsonl"),
        "run_count": len(records),
        "failed_run_count": sum(row["status"] != "passed" for row in records),
        "candidate_count": len(candidates),
        "ineligible_candidate_count": sum(row["status"] != "eligible" for row in candidates),
        "quantity_scale": protocol["quantity_scale"],
        "development_revision": protocol["development_revision"],
        "train_targets": protocol["train_targets"],
        "selected_market_policy": selected["market_policy"] if selected else None,
        "selected_order_lifetime": selected["order_lifetime"] if selected else None,
        "selected_candidate_id": selected["candidate_id"] if selected else None,
        "training_score": selected["training_score"] if selected else None,
        "selection_sha256": file_sha256(output / "selection.json") if selected else None,
        "validation": validation,
        "failures": failures,
        "elapsed_seconds": time.perf_counter() - started,
        "limitations": protocol["limitations"],
    }
    write_json(output / "summary.json", report)
    return report


def verify_market_fit(bundle: Path) -> dict:
    """Rebuild scores and selection from portable raw runs; return the report.

    Missing/failed scheduled runs cannot be omitted. Installed fitting code
    must match its frozen identity. Integrity does not establish scientific truth.
    """
    bundle = Path(bundle).resolve()
    report = read_json(bundle / "summary.json")
    if (
        report["status"] != "completed"
        or report["source_unchanged_during_fit"] is not True
        or report["formal_experiments_authorized"] is not False
        or report["failed_run_count"] != 0
        or report["scientific_status"] != "development_moment_fit_not_qualified"
        or report["failures"]
    ):
        raise ValueError("fit is incomplete, failed, source-changed or incorrectly labelled")
    for name, key in (
        ("protocol.json", "protocol_sha256"),
        ("source_manifest.json", "source_manifest_sha256"),
        ("candidates.json", "candidates_sha256"),
        ("runs.jsonl", "ledger_sha256"),
        ("selection.json", "selection_sha256"),
    ):
        if file_sha256(bundle / name) != report[key]:
            raise ValueError(f"fit artifact hash mismatch: {name}")
    if read_json(bundle / "source_manifest.json") != _fit_source_manifest():
        raise ValueError("installed fitting dependencies differ from frozen fit source")
    profile = read_calibration_profile(
        bundle / "calibration", expected_profile_sha256=report["source_profile_sha256"]
    )
    protocol = read_json(bundle / "protocol.json")
    expected_protocol = make_fit_protocol(profile)
    if (
        protocol["development_revision"]["kind"]
        == "second_development_iteration_after_residual_inspection"
    ):
        expected_protocol = make_fit_protocol(
            profile,
            development_revision=_development_revision(
                bundle / "prior_development", expected_protocol
            ),
        )
    if (
        protocol != expected_protocol
        or report["development_revision"] != protocol["development_revision"]
    ):
        raise ValueError("fit protocol differs from source-recomputed train-only design")
    selection = read_json(bundle / "selection.json")
    candidates = read_json(bundle / "candidates.json")
    rows = [loads_json(line) for line in (bundle / "runs.jsonl").read_text().splitlines()]
    candidate_map = {c["candidate_id"]: c for c in protocol["candidate_grid"]}
    selected_id = selection["selected_candidate_id"]
    if selected_id not in candidate_map:
        raise ValueError("selected candidate is not in the frozen grid")
    expected_order = [f"train-{cid}-seed-{seed}" for cid in candidate_map for seed in TRAIN_SEEDS]
    expected_order += [f"validation-{selected_id}-seed-{seed}" for seed in VALIDATION_SEEDS]
    if (
        [r["run_id"] for r in rows] != expected_order
        or report["run_count"] != len(expected_order)
        or report["candidate_count"] != len(candidate_map)
        or any(r["status"] != "passed" for r in rows)
    ):
        raise ValueError("missing, duplicate, reordered, unexpected or failed scheduled fit runs")
    measured = {}
    for row in rows:
        phase, cid, seed = row["phase"], row["candidate_id"], row["seed"]
        if row["run_id"] != f"{phase}-{cid}-seed-{seed}" or cid not in candidate_map:
            raise ValueError("run identity differs from frozen schedule")
        candidate = candidate_map[cid]
        relative = f"raw/{row['run_id']}.json.gz"
        path = (bundle / relative).resolve()
        if (
            row["artifact"] != relative
            or not path.is_relative_to(bundle)
            or file_sha256(path) != row["sha256"]
        ):
            raise ValueError("raw fitting trajectory path or hash mismatch")
        result = loads_json(gzip.decompress(path.read_bytes()))
        expected_study = StudySpec(
            N_AGENTS,
            seed,
            HORIZON,
            (0,),
            0,
            "none",
            protocol["initial_cash"],
            protocol["initial_inventory"],
            protocol["reference_price_ticks"],
        )
        if (
            result["study"] != expected_study.to_dict()
            or result["protocol"]
            != DiagnosticProtocol(order_lifetime=candidate["order_lifetime"]).to_dict()
            or result["extensions"]["market_policy"] != candidate["market_policy"]
            or result["extensions"]["quantity_scale"] != protocol["quantity_scale"]
            or result["extensions"]["controller_batch"] is not None
            or result["extensions"]["probe_protocol"] is not None
        ):
            raise ValueError("raw fitting run differs from frozen candidate/world")
        _verify_run_contract(result)
        actual = measure_clean_run(result)
        if row["measurement"] != actual:
            raise ValueError("ledger measurement differs from raw public trajectory")
        measured[row["run_id"]] = actual
    rebuilt = []
    for cid, candidate in candidate_map.items():
        ids = [f"train-{cid}-seed-{seed}" for seed in TRAIN_SEEDS]
        score = score_measurements([measured[rid] for rid in ids], protocol["train_targets"])
        rebuilt.append(
            {**candidate, "status": score["status"], "training_score": score, "run_ids": ids}
        )
    if candidates != rebuilt or report["ineligible_candidate_count"] != sum(
        c["status"] != "eligible" for c in rebuilt
    ):
        raise ValueError("candidate scores differ from complete raw training runs")
    selected = select_candidate(rebuilt)
    expected_selection = {
        "selected_candidate_id": selected["candidate_id"],
        "selected_market_policy": selected["market_policy"],
        "selected_order_lifetime": selected["order_lifetime"],
        "quantity_scale": protocol["quantity_scale"],
        "training_score": selected["training_score"],
        "source_profile_sha256": profile.sha256,
        "protocol_sha256": report["protocol_sha256"],
        "candidates_sha256": report["candidates_sha256"],
        "selection_uses": "train seeds and train targets only; frozen before validation runs",
    }
    if selection != expected_selection or any(
        report[key] != selection[key]
        for key in (
            "selected_candidate_id",
            "selected_market_policy",
            "selected_order_lifetime",
            "quantity_scale",
            "training_score",
        )
    ):
        raise ValueError("selected parameters differ from minimum training loss")
    if report["train_targets"] != protocol["train_targets"]:
        raise ValueError("report targets differ from train-only protocol")
    ids = [f"validation-{selected_id}-seed-{seed}" for seed in VALIDATION_SEEDS]
    later_targets = _targets(profile.to_dict()["validation_statistics"])
    validation = {
        "status": "descriptive_only_no_acceptance_threshold",
        "run_ids": ids,
        "later_real_block_targets": later_targets,
        "score_against_train_targets": score_measurements(
            [measured[rid] for rid in ids], protocol["train_targets"]
        ),
        "score_against_later_real_block": score_measurements(
            [measured[rid] for rid in ids], later_targets
        ),
        "parameters_reselected": False,
    }
    if read_json(bundle / "validation.json") != validation or report["validation"] != validation:
        raise ValueError("validation report differs from frozen selected-candidate runs")
    return report


__all__ = [
    "fit_market",
    "make_fit_protocol",
    "measure_clean_run",
    "score_measurements",
    "select_candidate",
    "verify_market_fit",
]
