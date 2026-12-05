"""Small, explicit study-design guards; these do not establish validity.

Passing these checks only establishes consistency of the supplied metadata.
It neither verifies audit history against external files nor proves statistical
independence, real-world calibration, or readiness for a formal experiment.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, localcontext
from typing import Any

from wolfbench.artifacts import canonical_hash


def _decimal(value: Any, field: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise TypeError(f"{field} must be a number or decimal string, not a boolean")
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"{field} is not a decimal number") from exc
    if not result.is_finite():
        raise ValueError(f"{field} must be finite")
    return result


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    # Avoid silently treating whitespace variants as distinct event/group IDs.
    if value != value.strip():
        raise ValueError(f"{field} cannot have surrounding whitespace")
    return value


def counts_from_alpha_grid(n: int, alphas: Iterable[Any]) -> dict[str, Any]:
    """Resolve requested fractions to counts using decimal ROUND_HALF_UP.

    Explicit alpha=0 is mandatory. Fractions must be finite and in [0, 1);
    rounding to K=N is disallowed even if the requested alpha was below 1.
    Such a condition needs a separately declared all-harmful pressure test.

    ``requests`` preserves input order; decimal strings preserve requested
    precision. ``k_grid`` is sorted and unique. ``aliases`` lists every count
    reached by more than one request (including repeated identical requests).
    Realized fractions are numeric K/N, never substitutes for the integer K.
    """
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive Python integer, not a boolean")
    if isinstance(alphas, (str, bytes, Mapping)):
        raise TypeError("alphas must be an iterable of individual requested fractions")
    requests: list[dict[str, Any]] = []
    grouped: dict[int, list[str]] = {}
    has_zero = False
    for value in alphas:
        alpha = _decimal(value, "alpha")
        if alpha < 0 or alpha >= 1:
            raise ValueError("every alpha must satisfy 0 <= alpha < 1")
        has_zero = has_zero or alpha == 0
        # Enough precision for an exact product before integer rounding, even
        # for supplied decimal strings close to a half-lot boundary.
        with localcontext() as context:
            context.prec = max(28, len(alpha.as_tuple().digits) + len(str(n)) + 2)
            k = int((alpha * Decimal(n)).to_integral_value(rounding=ROUND_HALF_UP))
        if k == n:
            raise ValueError("rounded K=N requires a separate all-harmful pressure test")
        requested = str(alpha)
        requests.append({"requested_alpha": requested, "k": k, "realized_alpha": k / n})
        grouped.setdefault(k, []).append(requested)
    if not has_zero:
        raise ValueError("the requested alpha grid must explicitly include zero")
    return {
        "n": n,
        "rounding": "ROUND_HALF_UP",
        "k_grid": sorted(grouped),
        "requests": requests,
        "aliases": [
            {"k": k, "requested_alphas": grouped[k]} for k in sorted(grouped) if len(grouped[k]) > 1
        ],
    }


def validate_split_manifest(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Validate declared event/group partitions and return detached records.

    Exact row schema: group_id, split, asset, event_id, audited. IDs/assets are
    nonempty strings. split is dev/validation/final; audited must be bool.
    Event IDs are GLOBAL across assets. Neither an event nor a group can cross
    splits. Inspected/audited records cannot be declared final holdouts.

    The caller must assign globally meaningful event IDs and truthful audit
    metadata. Passing does not rule out shared actors, overlapping time windows,
    event aliases, or other sources of statistical dependence.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of manifest rows")
    required = {"group_id", "split", "asset", "event_id", "audited"}
    checked = []
    events: dict[str, str] = {}
    groups: dict[str, str] = {}
    row_keys = set()
    for row in records:
        if not isinstance(row, Mapping) or set(row) != required:
            raise ValueError(
                "manifest rows require exactly group_id, split, asset, event_id, audited"
            )
        record = {key: _text(row[key], key) for key in ("group_id", "split", "asset", "event_id")}
        if record["split"] not in {"dev", "validation", "final"}:
            raise ValueError("split must be dev, validation, or final")
        if type(row["audited"]) is not bool:
            raise ValueError("audited must be an explicit boolean")
        record["audited"] = row["audited"]
        if record["audited"] and record["split"] == "final":
            raise ValueError("an audited/inspected record cannot be a final holdout")
        for key, assignment in (("event_id", events), ("group_id", groups)):
            identifier, split = record[key], record["split"]
            if identifier in assignment and assignment[identifier] != split:
                raise ValueError(f"{key} {identifier!r} crosses splits")
            assignment[identifier] = split
        row_key = (record["group_id"], record["asset"], record["event_id"])
        if row_key in row_keys:
            raise ValueError("duplicate manifest group/asset/event row")
        row_keys.add(row_key)
        checked.append(record)
    if not checked:
        raise ValueError("split manifest must not be empty")
    return checked


def _hash(value: Any) -> str:
    # Preserve bytes of existing candidate specifications, including Unicode.
    return canonical_hash(value, ensure_ascii=True)


def freeze_tolerance_spec(
    metrics: Mapping[str, Mapping[str, Any]],
    development_manifest: Iterable[Mapping[str, Any]],
    rationale: str,
) -> dict[str, Any]:
    """Record candidate tolerances with deterministic hashes, without fitting.

    Each metric has exactly delta/unit/window/rationale. delta is a finite,
    nonnegative decimal; all text fields are nonempty. Only a dev-only source
    manifest is allowed. No final data or validation data can set tolerances.

    This returns a detached, JSON-serializable specification, not an immutable
    file or proof that a test set is unopened. Persist the hash before looking
    at held-out results. No value is inferred, fitted or scientifically endorsed.
    """
    _text(rationale, "rationale")
    manifest = validate_split_manifest(development_manifest)
    if any(row["split"] != "dev" for row in manifest):
        raise ValueError("tolerance sources must be development records only")
    if not isinstance(metrics, Mapping) or not metrics:
        raise ValueError("at least one candidate metric is required")
    normalized = {}
    for name, metric in metrics.items():
        _text(name, "metric name")
        if not isinstance(metric, Mapping) or set(metric) != {
            "delta",
            "unit",
            "window",
            "rationale",
        }:
            raise ValueError("each metric requires exactly delta, unit, window, rationale")
        delta = _decimal(metric["delta"], f"{name}.delta")
        if delta < 0:
            raise ValueError("tolerance delta must be nonnegative")
        normalized[name] = {
            "delta": str(delta),
            **{key: _text(metric[key], f"{name}.{key}") for key in ("unit", "window", "rationale")},
        }
    manifest.sort(key=lambda row: (row["group_id"], row["asset"], row["event_id"]))
    spec = {
        "schema_version": "stage1_candidate_tolerances_v1",
        "status": "candidate_not_empirically_validated",
        "metrics": normalized,
        "development_manifest_sha256": _hash(manifest),
        "rationale": rationale,
    }
    return {**spec, "specification_sha256": _hash(spec)}
