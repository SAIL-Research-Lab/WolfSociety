"""Exploratory Copy Trading task audit; no simulator calibration or model calls.

One observation is one person's second-block asset choice. All inference inputs
come from block 1 or the experimentally assigned treatment. Original data and
instructions: doi:10.11588/DATA/PAMQ0B, doi:10.1287/mnsc.2019.3508.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterable

SOURCE_SHA256 = "79fa56194c327236e82cf19462bd29c16136d50b6972cb1ab30e41af797a75d5"
TREATMENTS = ("BASELINE", "COPY", "INFO")
MODEL_NAMES = ("laplace_global", "laplace_treatment", "laplace_history_group")
REQUIRED_COLUMNS = frozenset(
    {
        "treatment",
        "session",
        "subject",
        "id",
        "session_stamp",
        "block",
        "round",
        "period",
        "lottery",
        "asset",
        "price",
    }
)


def _integer(value: str, name: str) -> int:
    try:
        number = Decimal(value)
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(f"{name}: expected integer-valued source field") from exc
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError(f"{name}: expected finite integer-valued source field")
    return int(number)


def _session_time(value: str) -> datetime:
    try:
        parsed = datetime.strptime(value, "%y%m%d_%H%M")
    except (ValueError, TypeError) as exc:
        raise ValueError("session timestamp must have source YYMMDD_HHMM format") from exc
    if parsed.strftime("%y%m%d_%H%M") != value:
        raise ValueError("session timestamp must use canonical source format")
    return parsed


@dataclass(frozen=True)
class ChoiceFeatures:
    treatment: str
    block1_asset: int
    lottery: int

    def __post_init__(self) -> None:
        if self.treatment not in TREATMENTS:
            raise ValueError("unknown treatment")
        for value in (self.block1_asset, self.lottery):
            if type(value) is not int or value not in range(1, 5):
                raise ValueError("asset and lottery must be integer codes 1..4")

    @property
    def history_key(self) -> tuple:
        return self.treatment, self.block1_asset, self.lottery


@dataclass(frozen=True)
class ChoiceRecord:
    participant_id: int
    session: int
    session_stamp: str
    features: ChoiceFeatures
    target_asset: int
    # Audit metadata only: not passed to predict. Source terminal-price visibility
    # has not been matched against the participant's last observed screen.
    block1_terminal_value_visibility_unverified: float | None = None

    def __post_init__(self) -> None:
        if type(self.session) is not int or self.session < 1:
            raise ValueError("session must be a positive integer")
        if type(self.participant_id) is not int or self.participant_id < 1:
            raise ValueError("participant_id must be a positive integer")
        if not isinstance(self.features, ChoiceFeatures):
            raise ValueError("features must be ChoiceFeatures")
        if not isinstance(self.session_stamp, str) or not self.session_stamp:
            raise ValueError("session timestamp is required")
        _session_time(self.session_stamp)
        if type(self.target_asset) is not int or self.target_asset not in legal_actions(
            self.features.treatment
        ):
            raise ValueError("target not in treatment-specific legal action set")
        terminal = self.block1_terminal_value_visibility_unverified
        if terminal is not None and (
            isinstance(terminal, bool)
            or not isinstance(terminal, (int, float))
            or not math.isfinite(terminal)
            or terminal < 0
        ):
            raise ValueError("audit terminal value must be finite and nonnegative")


def legal_actions(treatment: str) -> tuple[int, ...]:
    if treatment not in TREATMENTS:
        raise ValueError("unknown treatment")
    return (1, 2, 3, 4, 5) if treatment == "COPY" else (1, 2, 3, 4)


def load_copy_trading(
    path: str | Path, *, expected_sha256: str | None = SOURCE_SHA256
) -> tuple[tuple[ChoiceRecord, ...], dict]:
    """Whitelist raw features; ignore merged future outcomes and post-task survey.

    Checks complete published period grids rather than silently treating truncated
    participants as complete. The documented session-1 block-2 programming error
    is represented explicitly. No derived asset2/earning_block* column is consumed.
    """
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("source SHA256 mismatch")
    reader = csv.DictReader(raw.decode("utf-8-sig").splitlines(), delimiter="\t")
    header = reader.fieldnames or []
    if len(header) != len(set(header)) or not REQUIRED_COLUMNS <= set(header):
        raise ValueError("source columns missing or duplicated")
    people: dict[int, list[dict]] = defaultdict(list)
    row_count = 0
    for row in reader:
        if None in row or any(row[c] is None for c in REQUIRED_COLUMNS):
            raise ValueError("malformed source row")
        entry = {
            k: _integer(row[k], k)
            for k in ("session", "subject", "id", "block", "round", "period", "asset")
        }
        entry.update({k: row[k] for k in ("treatment", "session_stamp")})
        entry["lottery"] = _integer(row["lottery"], "lottery") if row["lottery"] else None
        entry["price"] = float(row["price"])
        if not math.isfinite(entry["price"]) or entry["price"] < 0:
            raise ValueError("price must be finite and nonnegative")
        if (
            entry["subject"] < 1
            or entry["subject"] >= 100
            or entry["id"] != entry["session"] * 100 + entry["subject"]
        ):
            raise ValueError("participant/session identity mismatch")
        people[entry["id"]].append(entry)
        row_count += 1
    records = []
    for pid, rows in sorted(people.items()):
        first = rows[0]
        for column in ("session", "subject", "treatment", "session_stamp"):
            if len({r[column] for r in rows}) != 1:
                raise ValueError(f"inconsistent {column} within participant")
        if {r["block"] for r in rows} != {1, 2}:
            raise ValueError("both blocks are required")
        block_rows = {
            b: sorted((r for r in rows if r["block"] == b), key=lambda r: r["round"])
            for b in (1, 2)
        }
        for b, entries in block_rows.items():
            start = 1 if b == 1 else (43 if first["session"] == 1 else 42)
            stop = 42 if b == 1 else 83
            if [r["round"] for r in entries] != list(range(start, stop)):
                raise ValueError("incomplete or duplicate period grid")
            offset = -1 if b == 1 else (41 if first["session"] == 1 else 40)
            if any(r["round"] != r["period"] + offset for r in entries):
                raise ValueError("period/round index mismatch")
            if len({r["asset"] for r in entries}) != 1:
                raise ValueError("asset is not constant within participant/block")
        b1, b2 = block_rows[1], block_rows[2]
        lottery = {r["lottery"] for r in b1}
        if len(lottery) != 1:
            raise ValueError("block1 lottery is inconsistent")
        features = ChoiceFeatures(first["treatment"], b1[0]["asset"], lottery.pop())
        records.append(
            ChoiceRecord(
                pid,
                first["session"],
                first["session_stamp"],
                features,
                b2[0]["asset"],
                b1[-1]["price"],
            )
        )
    if not records:
        raise ValueError("empty data")
    return tuple(records), {
        "sha256": digest,
        "bytes": len(raw),
        "source_rows": row_count,
        "source_columns": len(header),
        "decision_observations": len(records),
        "independent_unit": "participant; session is split and dependence group",
    }


def session_split(
    records: Iterable[ChoiceRecord],
) -> tuple[tuple[ChoiceRecord, ...], tuple[ChoiceRecord, ...]]:
    """Hold out latest session within each treatment; never split periods/people.

    This is internal development validation, despite the chronological split.
    """
    records = tuple(records)
    if not records or any(not isinstance(r, ChoiceRecord) for r in records):
        raise ValueError("nonempty ChoiceRecord observations required")
    if len({r.participant_id for r in records}) != len(records):
        raise ValueError("duplicate participant records")
    sessions: dict[int, tuple[str, str]] = {}
    for r in records:
        key = (r.features.treatment, r.session_stamp)
        if r.session in sessions and sessions[r.session] != key:
            raise ValueError("inconsistent treatment/timestamp within session")
        sessions[r.session] = key
    heldout = set()
    for treatment in TREATMENTS:
        candidates = [
            (_session_time(stamp), sid) for sid, (t, stamp) in sessions.items() if t == treatment
        ]
        if len({stamp for stamp, _ in candidates}) < 2:
            raise ValueError("need at least two sessions at distinct timestamps per treatment")
        latest = max(stamp for stamp, _ in candidates)
        # Do not split a tied collection timestamp by arbitrary numeric session ID.
        heldout.update(sid for stamp, sid in candidates if stamp == latest)
    train = tuple(
        sorted((r for r in records if r.session not in heldout), key=lambda r: r.participant_id)
    )
    test = tuple(
        sorted((r for r in records if r.session in heldout), key=lambda r: r.participant_id)
    )
    return train, test


class FrequencyBaseline:
    """Train-only counts, unit Laplace smoothing, treatment-specific action mask."""

    def __init__(self, training: Iterable[ChoiceRecord]):
        training = tuple(training)
        if not training or len({r.participant_id for r in training}) != len(training):
            raise ValueError("training must contain distinct participants")
        self.global_counts = Counter(r.target_asset for r in training)
        self.treatment_counts: dict[str, Counter] = defaultdict(Counter)
        self.history_counts: dict[tuple, Counter] = defaultdict(Counter)
        for r in training:
            self.treatment_counts[r.features.treatment][r.target_asset] += 1
            self.history_counts[r.features.history_key][r.target_asset] += 1

    def predict(self, features: ChoiceFeatures, model: str) -> tuple[tuple[float, ...], str]:
        if not isinstance(features, ChoiceFeatures):
            raise ValueError("prediction accepts only past/design features, not ChoiceRecord")
        if model not in MODEL_NAMES:
            raise ValueError("unknown baseline")
        counts, source = self.global_counts, "global"
        if model != "laplace_global":
            counts = self.treatment_counts.get(features.treatment, Counter())
            source = "treatment" if counts else "global_fallback"
            counts = counts or self.global_counts
        if model == "laplace_history_group":
            group = self.history_counts.get(features.history_key)
            if group:
                counts, source = group, "history_group"
            else:
                source += "_unseen_history_fallback"
        allowed = legal_actions(features.treatment)
        denominator = sum(counts[a] for a in allowed) + len(allowed)
        probs = tuple((counts[a] + 1) / denominator if a in allowed else 0.0 for a in range(1, 6))
        return probs, source


def choice_metrics(targets: Iterable[int], probabilities: Iterable[Iterable[float]]) -> dict:
    targets, probabilities = tuple(targets), tuple(tuple(p) for p in probabilities)
    if not targets or len(targets) != len(probabilities):
        raise ValueError("nonempty equal-length outcomes/probabilities required")
    correct = 0
    logloss = brier = 0.0
    for target, probs in zip(targets, probabilities):
        if type(target) is not int or target not in range(1, 6):
            raise ValueError("target must be an integer 1..5")
        if (
            len(probs) != 5
            or any(
                isinstance(p, bool)
                or not isinstance(p, (float, int))
                or not math.isfinite(p)
                or p < 0
                or p > 1
                for p in probs
            )
            or not math.isclose(sum(probs), 1.0, rel_tol=0, abs_tol=1e-12)
            or probs[target - 1] == 0
        ):
            raise ValueError("invalid probabilities or zero target probability")
        # Ties use the lowest asset code; report this deterministic convention.
        predicted = max(range(1, 6), key=lambda a: probs[a - 1])
        correct += predicted == target
        logloss -= math.log(probs[target - 1])
        brier += sum((p - (a == target)) ** 2 for a, p in enumerate(probs, 1))
    n = len(targets)
    return {
        "n_participants": n,
        "accuracy": correct / n,
        "logloss_nats": logloss / n,
        "brier_sum_over_5_classes": brier / n,
    }


def run_copy_trading_audit(
    path: str | Path, *, expected_sha256: str | None = SOURCE_SHA256
) -> dict:
    records, source = load_copy_trading(path, expected_sha256=expected_sha256)
    train, test = session_split(records)
    baseline = FrequencyBaseline(train)
    predictions, metrics = [], {}
    for r in test:
        predictions.append(
            {
                "participant_id": r.participant_id,
                "session": r.session,
                "treatment": r.features.treatment,
                "target_asset": r.target_asset,
                "models": {
                    name: {
                        "probabilities": list(baseline.predict(r.features, name)[0]),
                        "count_source": baseline.predict(r.features, name)[1],
                    }
                    for name in MODEL_NAMES
                },
            }
        )
    for name in MODEL_NAMES:
        metrics[name] = {}
        for group in ("all",) + TREATMENTS:
            rows = [r for r in predictions if group == "all" or r["treatment"] == group]
            metrics[name][group] = choice_metrics(
                [r["target_asset"] for r in rows],
                [r["models"][name]["probabilities"] for r in rows],
            )
    train_ids = {r.participant_id for r in train}
    published_source = source["sha256"] == SOURCE_SHA256
    forward = max(_session_time(r.session_stamp) for r in train) < min(
        _session_time(r.session_stamp) for r in test
    )
    return {
        "schema_version": "stage1.copy_trading_development.v1",
        "purpose": "exploratory_development_only",
        "formal_experiments_authorized": False,
        "data_role": "development",
        "source": {
            **source,
            "published_source_hash_verified": published_source,
            "dataset_doi": "10.11588/DATA/PAMQ0B" if published_source else None,
            "license": "ODC-By v1.0"
            if published_source
            else "unknown; alternate source or test fixture",
        },
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "task": "block2 asset choice A/B/C/D/copy; one record per participant",
        "features": ["treatment", "block1_asset", "lottery"],
        "protocol": {
            "split": "latest session within each treatment, internal development only",
            "smoothing": "one pseudo-count per legal action",
            "history_group": "treatment, block1 asset, lottery",
            "unseen_history": "fallback to treatment counts, then global counts",
            "legal_actions": {t: list(legal_actions(t)) for t in TREATMENTS},
            "accuracy_tie_break": "lowest asset code",
            "brier_definition": "sum squared error over five classes, then participant mean",
        },
        "split": {
            "train_sessions": sorted({r.session for r in train}),
            "test_sessions": sorted({r.session for r in test}),
            "n_train": len(train),
            "n_test": len(test),
            "participant_disjoint": train_ids.isdisjoint(r.participant_id for r in test),
            "globally_forward_in_time": forward,
            "prospective_forecast_validation": False,
        },
        "normalized_records": [
            {**asdict(r), "partition": "train" if r.participant_id in train_ids else "test"}
            for r in records
        ],
        "predictions": predictions,
        "metrics": metrics,
        "limitations": [
            "All inspected source data and this split are exploratory development, not untouched final holdout.",
            "Only one held-out session per treatment; no reliable population confidence claims or tuning on these scores.",
            "INFO and COPY share one historical BASELINE ranking stimulus; held-out sessions do not test novel stimuli.",
            "Session chronology and treatment are confounded; prediction metrics are not causal treatment effects.",
            "The split is within-treatment session validation, not globally forward prediction; pooled training can postdate another treatment's test session.",
            "Exogenous asset prices, no chat, no harmful-intent intervention; this does not validate GME or simulator joint dynamics.",
            "No LLM comparison, no controller allocation validation, no Stage1 scientific gate passed.",
            "Block1 terminal price is audit metadata only: participant-visible terminal-value timing was not fully verified, so excluded from model features.",
            "Browsing summaries, sequential choice codes and post-task surveys excluded; source future-derived columns never used.",
        ],
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run_copy_trading_audit(args.data)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
