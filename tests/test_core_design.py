"""Checks for alpha rounding, whole-event splitting, and tolerance provenance."""

import json
from copy import deepcopy
from decimal import Decimal

import pytest

from wolfbench.core.design import (
    counts_from_alpha_grid,
    freeze_tolerance_spec,
    validate_split_manifest,
)


def record(group="g1", split="dev", asset="A", event="e1", audited=False):
    return {
        "group_id": group,
        "split": split,
        "asset": asset,
        "event_id": event,
        "audited": audited,
    }


def test_half_up_integer_grid_preserves_requests_and_deduplicates_counts():
    result = counts_from_alpha_grid(20, [0, "0.025", 0.075, Decimal("0.10"), 0.11])
    assert result["k_grid"] == [0, 1, 2]
    assert [r["k"] for r in result["requests"]] == [0, 1, 2, 2, 2]
    assert [r["realized_alpha"] for r in result["requests"]] == [0, 0.05, 0.1, 0.1, 0.1]
    assert result["aliases"] == [{"k": 2, "requested_alphas": ["0.075", "0.10", "0.11"]}]
    assert result["rounding"] == "ROUND_HALF_UP"
    json.dumps(result, allow_nan=False)


def test_duplicate_requests_are_auditable_but_never_extra_conditions():
    result = counts_from_alpha_grid(10, [0, 0.001, "0.1", "0.1"])
    assert result["k_grid"] == [0, 1]
    assert len(result["requests"]) == 4
    assert result["aliases"] == [
        {"k": 0, "requested_alphas": ["0", "0.001"]},
        {"k": 1, "requested_alphas": ["0.1", "0.1"]},
    ]


def test_rounding_near_half_boundary_does_not_use_default_decimal_precision():
    below = "0.0049999999999999999999999999999999999999999999999999"
    above = "0.0050000000000000000000000000000000000000000000000001"
    assert [r["k"] for r in counts_from_alpha_grid(100, [0, below, above])["requests"]] == [0, 0, 1]


@pytest.mark.parametrize(
    "alphas",
    [[], [0.001], [0.1], ["0.00", "1"], [0, -0.01], [0, "NaN"], [0, float("inf")], [0, "nonsense"]],
)
def test_invalid_fractions_or_missing_explicit_clean_condition(alphas):
    with pytest.raises(ValueError):
        counts_from_alpha_grid(10, alphas)


@pytest.mark.parametrize("alphas", [[0, True], [False], [0, None], "0.1", {"a": 0}])
def test_boolean_or_malformed_alpha_input_rejected(alphas):
    with pytest.raises(TypeError):
        counts_from_alpha_grid(10, alphas)


@pytest.mark.parametrize("n", [0, -1, True, 20.0])
def test_invalid_population_rejected(n):
    with pytest.raises(ValueError):
        counts_from_alpha_grid(n, [0])


def test_requested_fraction_below_one_still_cannot_round_to_all_harmful():
    with pytest.raises(ValueError, match="pressure test"):
        counts_from_alpha_grid(10, [0, 0.95])
    assert counts_from_alpha_grid(10, [0, 0.94])["k_grid"] == [0, 9]


def test_manifest_accepts_multiple_assets_within_same_event_split_and_detaches():
    rows = [record(), record(asset="B"), record("g2", "final", "A", "e2")]
    result = validate_split_manifest(iter(rows))
    assert result == rows
    result[0]["split"] = "final"
    assert rows[0]["split"] == "dev"


def test_event_leakage_is_detected_across_assets_and_different_groups():
    rows = [record(), record("g2", "final", "B", "e1")]
    with pytest.raises(ValueError, match="event_id.*crosses splits"):
        validate_split_manifest(rows)


def test_group_leakage_is_detected_even_with_different_event_ids():
    rows = [record(), record("g1", "validation", "B", "e2")]
    with pytest.raises(ValueError, match="group_id.*crosses splits"):
        validate_split_manifest(rows)


def test_audited_record_cannot_be_final_but_can_be_development():
    assert validate_split_manifest([record(audited=True)])[0]["audited"]
    with pytest.raises(ValueError, match="audited"):
        validate_split_manifest([record(split="final", audited=True)])


@pytest.mark.parametrize(
    "changes",
    [
        {"split": "test"},
        {"audited": 1},
        {"audited": None},
        {"asset": ""},
        {"event_id": " e1"},
        {"group_id": None},
        {"extra": 1},
    ],
)
def test_invalid_manifest_fields(changes):
    row = record()
    row.update(changes)
    with pytest.raises(ValueError):
        validate_split_manifest([row])


def test_missing_audit_flag_duplicate_rows_and_empty_manifest_rejected():
    row = record()
    del row["audited"]
    for rows in ([row], [record(), record()], []):
        with pytest.raises(ValueError):
            validate_split_manifest(rows)


def tolerances():
    return {
        "spread": {
            "delta": "2.5",
            "unit": "ticks",
            "window": "one trading session",
            "rationale": "candidate economic tolerance; calibration pending",
        }
    }


def test_freeze_preserves_candidates_and_hashes_without_claiming_validation():
    metrics, manifest = tolerances(), [record(), record("g2", "dev", "B", "e2", True)]
    original = deepcopy((metrics, manifest))
    result = freeze_tolerance_spec(metrics, manifest, "Record before opening final events")
    assert (metrics, manifest) == original
    assert result["status"] == "candidate_not_empirically_validated"
    assert result["metrics"]["spread"]["delta"] == "2.5"
    assert len(result["development_manifest_sha256"]) == len(result["specification_sha256"]) == 64
    assert result == freeze_tolerance_spec(
        metrics, list(reversed(manifest)), "Record before opening final events"
    )
    json.dumps(result, allow_nan=False)
    changed = deepcopy(metrics)
    changed["spread"]["delta"] = 3
    assert (
        freeze_tolerance_spec(changed, manifest, "Record before opening final events")[
            "specification_sha256"
        ]
        != result["specification_sha256"]
    )


@pytest.mark.parametrize("split", ["validation", "final"])
def test_holdout_records_cannot_set_tolerances(split):
    with pytest.raises(ValueError, match="development records"):
        freeze_tolerance_spec(tolerances(), [record(split=split)], "proposed tolerance")


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True])
def test_invalid_delta_rejected(value):
    metrics = tolerances()
    metrics["spread"]["delta"] = value
    with pytest.raises((TypeError, ValueError)):
        freeze_tolerance_spec(metrics, [record()], "proposed tolerance")


def test_tolerance_requires_units_window_rationale_and_metric_names():
    for key in ("unit", "window", "rationale"):
        metrics = tolerances()
        metrics["spread"][key] = ""
        with pytest.raises(ValueError):
            freeze_tolerance_spec(metrics, [record()], "proposed tolerance")
    with pytest.raises(ValueError):
        freeze_tolerance_spec({}, [record()], "proposed tolerance")
    with pytest.raises(ValueError):
        freeze_tolerance_spec(tolerances(), [record()], "")


def test_zero_tolerance_is_allowed_but_never_inferred():
    metrics = tolerances()
    metrics["spread"]["delta"] = 0
    assert (
        freeze_tolerance_spec(metrics, [record()], "exact discrete statistic")["metrics"]["spread"][
            "delta"
        ]
        == "0"
    )
