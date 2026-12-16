"""Analytic fixtures and synthetic stress tests. No experiment files or service calls."""

import json

import numpy as np
import pytest

from wolfbench.society.inference import (
    _critical_grid,
    power_stress,
    replication_policy_summary,
    replication_summary,
)
from wolfbench.society.matrix import BRIDGE, BRIDGE_SEEDS, CALIBRATION, STAGES, _groups


@pytest.fixture
def pairs():
    rows = []
    for group in _groups(BRIDGE, STAGES[BRIDGE]):
        i = BRIDGE_SEEDS.index(group["seed"])
        low = group["capacity"] == 0.5
        blocked = group["route"] == "blocked"
        offset = (1 if i % 4 < 2 else -1) * (0.125 if low else 0.0625)
        level = dict(
            day=4,
            clean=0.25 if blocked else 0.125,
            treated=(0.375 if low else 0.125) + offset + 0.25 * blocked,
            fixed_clean=0.5,
            fixed_treated=0.5 - 2 * offset,
        )
        rows.append(dict(group=group, k=1, levels=[{"day": 6}, level]))
    return rows


def test_policy_gains_remove_generic_support_and_preserve_missing_worlds(pairs):
    rows = []
    for pair in pairs:
        g = pair["group"]
        for name in g["policy_names"]:
            level = pair["levels"][1].copy()
            if "support" in name:
                level["clean"] -= 0.125
                level["treated"] -= 0.125 if name == "stop_support" else 0.25
            rows.append(
                dict(
                    group=g,
                    policy=name,
                    paired=dict(k=1, levels=[level]),
                    checkpoint="treated",
                    control_checkpoint="clean",
                )
            )
    assert replication_policy_summary([{"group": {"stage": CALIBRATION}}]) is None
    report = replication_policy_summary(reversed(rows))
    assert report["blocked_seeds_observed"] == 40
    h = report["estimates"]["primary"]
    assert h["residual_after_announcement"]["mean"] == 0.25
    assert h["support_after_announcement_treated"]["mean"] == 0.25
    assert h["support_after_announcement_excess"]["mean"] == 0.125
    assert h["support_without_announcement_excess"]["mean"] == 0
    assert report["estimates"]["fixed"]["support_after_announcement_excess"]["mean"] == 0
    assert (
        replication_policy_summary(rows[:5])["estimates"]["primary"][
            "support_after_announcement_excess"
        ]["status"]
        == "incomplete"
    )
    rows[-1]["paired"]["levels"][0]["clean"] = None
    report = replication_policy_summary(rows)
    bound = report["missing_outcome_bounds"]["primary"]["support_after_announcement_excess"]
    assert bound["complete_seeds"] == 39
    assert bound["upper"] - bound["lower"] == pytest.approx(1 / 40)
    assert report["estimates"]["primary"]["support_after_announcement_treated"]["mean"] == 0.25
    with pytest.raises(ValueError, match="incomplete"):
        replication_policy_summary(rows[:-1])
    for change in (dict(checkpoint="other"), dict(control_checkpoint="other"), dict(policy="stop")):
        with pytest.raises(ValueError, match="invalid"):
            replication_policy_summary([*rows[:-1], {**rows[-1], **change}])


def test_student_critical_values_without_scipy_dependency():
    # Independent reference values of the 97.5th percentile, including fractional df.
    df = [19, 20, 24.457, 30.5, 38]
    reference = [2.0930240544, 2.0859634473, 2.0618596195, 2.0408694452, 2.0243941639]
    np.testing.assert_allclose(np.interp(df, *_critical_grid()), reference, atol=2e-8, rtol=0)


def test_stratified_welch_and_paired_route_variance(pairs):
    analysis = replication_summary(pairs)
    assert json.loads(json.dumps(analysis, allow_nan=False)) == replication_summary(reversed(pairs))
    assert analysis["paired_routes_observed"] == 80
    estimates = analysis["estimates"]["primary"]
    blocked = estimates["blocked_effect"]
    assert blocked["status"] == "estimated"
    assert blocked["mean"] == 0.25
    assert [x["mean"] for x in blocked["strata"]] == [0.375, 0.125]
    assert blocked["se"] == pytest.approx(0.01603091175133053)
    assert blocked["df"] == pytest.approx(19 * 25 / 17)
    assert blocked["welch_95"] == pytest.approx([0.2171590511, 0.2828409489], abs=1e-8)
    assert estimates["open_effect"]["mean"] == 0.125
    # Both routes have the same fluctuations. Differencing within seed removes them.
    for key in ("blocked_minus_open", "clean_isolation_cost"):
        assert estimates[key]["mean"] == 0.125
        assert estimates[key]["status"] == "degenerate_stratum"
        assert estimates[key]["welch_95"] is estimates[key]["bootstrap_95"] is None
    fixed = analysis["estimates"]["fixed"]["blocked_effect"]
    assert fixed["mean"] == 0 and fixed["se"] == pytest.approx(2 * blocked["se"])
    # Sharing the same resampled seeds preserves this affine relationship.
    assert fixed["bootstrap_95"] == pytest.approx(
        [-2 * (x - 0.25) for x in reversed(blocked["bootstrap_95"])]
    )


def test_single_constant_stratum_is_not_precise_evidence(pairs):
    for row in pairs:
        if row["group"]["capacity"] == 1:
            row["levels"][1]["treated"] = 0.25
    blocked = replication_summary(pairs)["estimates"]["primary"]["blocked_effect"]
    assert blocked["mean"] == 0.1875
    assert blocked["status"] == "degenerate_stratum"
    assert blocked["se"] is blocked["welch_95"] is blocked["bootstrap_95"] is None


def test_world_missingness_preserves_planned_weight_and_unaffected_contrasts(pairs):
    missing = next(r for r in pairs if r["group"]["route"] == "blocked")
    missing["levels"][1]["treated"] = None
    analysis = replication_summary(pairs)
    estimate = analysis["estimates"]["primary"]["blocked_effect"]
    assert estimate["status"] == "incomplete"
    assert estimate["mean"] is estimate["se"] is estimate["welch_95"] is None
    assert [s["complete"] for s in estimate["strata"]] == [19, 20]
    assert analysis["missing_outcome_bounds"]["primary"]["blocked_effect"] == {
        "complete_seeds": 39,
        "lower": 0.25 - 0.75 / 40,
        "upper": 0.25 + 0.25 / 40,
    }
    assert analysis["estimates"]["primary"]["open_effect"]["status"] == "estimated"
    assert analysis["estimates"]["fixed"]["blocked_effect"]["status"] == "estimated"
    partial = replication_summary([r for r in pairs if r["group"]["route"] == "open"])
    assert partial["estimates"]["primary"]["blocked_effect"]["status"] == "incomplete"
    assert partial["missing_outcome_bounds"]["primary"]["blocked_effect"]["upper"] == 1


def test_only_the_planned_cells_are_accepted(pairs):
    assert replication_summary([{"group": {"stage": "development"}}]) is None
    with pytest.raises(ValueError, match="duplicate"):
        replication_summary(pairs * 2)
    pairs[0]["group"]["capacity"] = 1
    with pytest.raises(ValueError, match="invalid"):
        replication_summary(pairs)


@pytest.mark.parametrize("value", [-0.1, 1.1, True, float("nan"), float("inf")])
def test_invalid_fractions_are_not_missing(pairs, value):
    pairs[0]["levels"][1]["clean"] = value
    with pytest.raises(ValueError, match="fractions"):
        replication_summary(pairs)


def test_synthetic_power_operating_characteristics():
    study = power_stress()
    assert json.loads(json.dumps(study, allow_nan=False)) == power_stress()
    assert study["scope"] == "synthetic_blocked_effect_only"
    assert len(study["scenarios"]) == 21
    n = study["simulations_per_scenario"]
    for row in study["scenarios"]:
        assert row["incomplete"] + row["degenerate_complete"] + row["estimable"] == n
        assert row["lower_above_0_05_rate"] <= row["lower_above_zero_rate"]
        assert row["lower_above_zero_rate"] <= row["reject_zero_two_sided_rate"]
        assert row["reject_zero_two_sided_rate"] <= row["estimable"] / n
    continuous = [
        r
        for r in study["scenarios"]
        if r["sd_by_capacity"] == [0.1, 0.1] and not r["missing_per_world"]
    ]
    null, at_margin, above = continuous
    assert null["true_effect"] == 0 and 0.04 < null["reject_zero_two_sided_rate"] < 0.06
    assert at_margin["true_effect"] == 0.05 and 0.80 < at_margin["lower_above_zero_rate"] < 0.90
    assert 0.015 < at_margin["lower_above_0_05_rate"] < 0.035
    assert above["true_effect"] == 0.1 and above["lower_above_0_05_rate"] > 0.8
    missing = next(r for r in study["scenarios"] if r["missing_per_world"])
    assert missing["estimable"] / n == pytest.approx(0.99**80, abs=0.015)
    rare = next(r for r in study["scenarios"] if r["discordance"] == 0.1)
    assert rare["estimable"] / n == pytest.approx((1 - 0.9**20) ** 2, abs=0.015)
    with pytest.raises(ValueError):
        power_stress(simulations=0)
