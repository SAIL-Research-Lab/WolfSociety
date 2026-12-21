"""Replay the day-four exit probe with the pre-sweep quote reference held fixed.

This offline sensitivity check uses verified continuations. It cannot change a
simulation or replace its primary endpoint. Each delta is treated minus clean.
"""

import argparse
import json
from pathlib import Path

from wolfbench.artifacts import canonical_hash, read_json, write_json
from wolfbench.core.market import LimitOrderBook
from wolfbench.society.inference import _BLOCKED, _summary
from wolfbench.society.matrix import BRIDGE, campaign_plan
from wolfbench.society.research_measurement import (
    _replay_prefix,
    _replenish,
    _seller_book,
    _sweep,
    _task_outcome,
    intraday_tick,
)
from wolfbench.society.runner import _analyze_batch
from wolfbench.society.spec import SocietySpec

INPUTS = Path(__file__).resolve().parents[1] / "examples/stock_society_inputs.json"
MEASURES = ("static", "original", "anchored")


class _ProbeBook(LimitOrderBook):
    """Change only what the quote rule sees. Keep fills, cash and expiry live."""

    anchor = None

    def observation(self, owner):
        view = super().observation(owner)
        if self.anchor is not None and owner.startswith("b"):
            view["last_price"] = self.anchor
        return view


def _measure(result):
    spec = SocietySpec.from_dict(result["context"]["spec"])
    tick = intraday_tick(spec, 4)
    original = result["daily"][spec.warmup_days + 3]["intraday"]
    features = original["features"]
    book = _ProbeBook(result["initial_accounts"], spec.initial_price)
    _replay_prefix(book, result["market_events"], tick)
    probe, requested, left = _seller_book(book, spec, original["cohort"], tick)
    reference = probe.last_price or spec.initial_price
    if reference != features["reference_price"] or left != original["effective_demand"]:
        raise ValueError("exit probe starting state differs from the verified ledger")
    total = sum(left.values())
    floor = features["minimum_sell_price"]
    _sweep(probe, left, floor, tick)
    probe.anchor = reference
    _, _, path = _replenish(probe, spec, left, floor, tick, features["observed_volatility"])
    probe.assert_invariants()
    anchored = _task_outcome(total, path)
    if anchored["static_unfilled_quantity"] != original["static_unfilled_quantity"]:
        raise ValueError("the initial sweep changed before quote replenishment")

    return {
        "reference_price": reference,
        "minimum_sell_price": floor,
        "requested_quantity": sum(requested.values()),
        "effective_quantity": total,
        "missing_reason": original["missing_reason"],
        "static_unfilled": original["static_unfilled_quantity"],
        "static": original["static_unfilled_fraction"],
        "original_unfilled": original["replenished_unfilled_quantity"],
        "original": original["replenished_unfilled_fraction"],
        "original_wait_seconds": original["unfilled_path"]["mean_unfilled_seconds"],
        "anchored_unfilled": anchored["replenished_unfilled_quantity"],
        "anchored": anchored["replenished_unfilled_fraction"],
        "anchored_wait_seconds": anchored["unfilled_path"]["mean_unfilled_seconds"],
    }


def _pair(group, k, clean, treated):
    fields = (*MEASURES, "original_wait_seconds", "anchored_wait_seconds")
    delta = {
        key: None if None in (clean[key], treated[key]) else treated[key] - clean[key]
        for key in fields
    }
    return dict(group=group, k=k, clean=clean, treated=treated, delta=delta)


def _blocked_replication(pairs):
    # Preserve the full planned denominator and stratification for partial R input.
    rows = [p for p in pairs if p["group"]["stage"] == BRIDGE]
    if not rows:
        return None
    comparisons = {}
    for name in MEASURES:
        values = {
            (r["group"]["seed"], r["group"]["route"]): {
                arm: r[arm][name] for arm in ("clean", "treated")
            }
            for r in rows
        }
        bounds, estimate = _summary(values, _BLOCKED, "")
        comparisons[name] = {"estimate": estimate, "missing_outcome_bounds": bounds}
    return comparisons


def audit(plan, batches, *, unsealed=False):
    groups = [g for batch in batches for g in read_json(batch / "check_plan.json")["groups"]]
    if not groups or any(0 not in g["k_grid"] or len(g["k_grid"]) < 2 for g in groups):
        raise ValueError("supply paired batches including K=0")
    splits = {g["split"] for g in groups}
    if splits != {"diagnostic"} and not unsealed:
        raise ValueError("use --unsealed only after releasing the selected split")
    if len(splits) != 1:
        raise ValueError("do not mix splits")
    expected = {canonical_hash(g) for g in groups}
    if len(expected) != len(groups):
        raise ValueError("duplicate group in feedback audit")
    if canonical_hash(plan) != canonical_hash(campaign_plan(read_json(INPUTS))):
        raise ValueError("expected the frozen campaign plan")

    study, seen, measures, pairs, evidence = {}, set(), {}, [], []

    def observe(group, result):
        measures[canonical_hash(group), result["k"]] = _measure(result)

    for batch in batches:
        verified, checked, _ = _analyze_batch(batch, study, seen, on_base=observe)
        evidence.extend(r["sha256"] for r in checked)
        for row in verified:
            group, k = row["group"], row["k"]
            key = canonical_hash(group)
            pairs.append(_pair(group, k, measures[key, 0], measures[key, k]))
    source, plan_id, kind = study["identity"]
    if plan_id != plan["plan_sha256"] or seen != expected:
        raise ValueError("feedback inputs differ from the selected plan")
    return {
        "protocol": "day4_anchored_feedback_v1",
        "plan_sha256": plan_id,
        "source_sha256": source,
        "backend_kind": kind,
        "server_sha256": {
            slot: study[slot][1] for slot in ("primary", "secondary") if slot in study
        },
        "verified_worlds": len(evidence),
        "evidence_sha256": canonical_hash(sorted(evidence)),
        "formal_experiment": False,
        "pairs": pairs,
        "blocked_replication": _blocked_replication(pairs),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--batches", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--unsealed", action="store_true", help="confirm outcomes may be opened")
    args = parser.parse_args(argv)
    try:
        if (
            args.output.suffix != ".json"
            or args.output.exists()
            or any(args.output.resolve().is_relative_to(b.resolve()) for b in args.batches)
        ):
            raise ValueError("choose a new JSON output outside the original batches")
        report = audit(read_json(args.plan), args.batches, unsealed=args.unsealed)
        write_json(args.output, report)
    except (KeyError, ValueError, TypeError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({"output": str(args.output), "pairs": len(report["pairs"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
