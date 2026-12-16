"""A policy sees one pool, never a post-treatment result or a group label."""

import json
from copy import deepcopy

import pytest

from wolfbench.artifacts import canonical_hash
from wolfbench.society.geometry_policy import score_support, select_support
from wolfbench.society.policy_allocation import _budget


def _row(key, cost, depth, risk, gain):
    return {
        "candidate_id": key,
        "support_cap": cost,
        "schedule_upper_bound": cost,
        "features": {"exchange_bid_quantity": depth},
        "predictions": {
            "mean": dict(risk=0.5, gain=0.125),
            "depth": dict(risk=risk, gain=0),
            "simple": dict(risk=risk, gain=risk / 2),
            "curvature": dict(risk=risk, gain=gain),
            "flow": dict(risk=risk, gain=-gain),
        },
    }


@pytest.fixture
def pool():
    # At 25% the budget is 2. The four options are a, b, c and (b,c).
    rows = [
        _row("a", 2, 4, 1, 0.5),
        _row("b", 1, 2, 0.125, 0.25),
        _row("c", 1, 1, 0.25, 0.375),
        _row("d", 4, 0, 1, 1),
    ]
    outcomes = {
        "a": dict(before=0.75, after=1, spent=0),
        "b": dict(before=0.5, after=0, spent=1),
        "c": dict(before=0.25, after=0.25, spent=0),
        "d": dict(before=0.5, after=0, spent=0),
    }
    return rows, outcomes


def test_exact_knapsack_and_strictly_blind_decisions(pool):
    rows, outcomes = pool
    selection = select_support(rows)
    for i, r in enumerate(rows):
        r.update(k=0, capacity=0.5, other_arm=outcomes, seed=123 + i)
        r["features"]["latent"] = i
    assert select_support(reversed(rows)) == selection
    assert "latent" not in json.dumps(selection)
    budget = selection["budgets"]["25"]
    assert budget["ranking_available"] and budget["feasible_nonempty_sets"] == 4
    actions = budget["methods"]
    assert "oracle" not in actions
    assert actions["random"]["inclusion"] == {"a": 0.25, "b": 0.5, "c": 0.5}
    assert actions["simple"]["selected_ids"] == actions["highest_risk"]["selected_ids"] == ["a"]
    assert actions["lowest_depth"]["selected_ids"] == ["b", "c"]
    assert actions["curvature"]["selected_ids"] == ["b", "c"]
    assert actions["flow"]["selected_ids"] == actions["depth"]["selected_ids"] == []
    fixed = budget["fixed_slots"]["methods"]
    assert fixed["mean"]["selected_ids"] == ["a"]  # stable ID tie-break
    assert fixed["curvature"]["selected_ids"] == ["a"]
    assert fixed["flow"]["selected_ids"] == ["b"]
    assert fixed["lowest_depth"]["selected_ids"] == ["c"]
    rows[2]["predictions"]["curvature"]["gain"] = 0.25
    assert select_support(rows)["budgets"]["25"]["methods"]["curvature"]["selected_ids"] == [
        "a"
    ]  # exact tie, fewer commitments


def test_paired_scoring_random_expectation_and_budget_oracle(pool):
    rows, outcomes = pool
    selection = select_support(rows)
    original = deepcopy(selection)
    score = score_support(selection, outcomes)
    assert selection == original
    assert json.loads(json.dumps(score, allow_nan=False)) == score
    assert score["selection_sha256"] == selection["selection_sha256"]
    m = score["budgets"]["25"]["methods"]
    assert m["none"]["mean_h"] == 0.5
    assert m["simple"]["gain"] == -0.0625
    assert m["curvature"]["mean_h"] == 0.375
    assert m["oracle"]["selected_ids"] == ["b"]
    assert m["oracle"]["mean_h"] == 0.375
    assert m["simple"]["regret"] == 0.1875
    assert m["random"]["mean_h"] == (0.5625 + 0.375 + 0.5 + 0.375) / 4
    assert m["random"]["spent"] == 0.5
    assert m["random"]["allocated"] == 1.5
    assert m["random"]["supported"] == 1.25
    assert m["curvature"]["spent"] == 1
    assert m["curvature"]["allocated"] == 2
    outcomes["a"]["after"] = 0
    changed = score_support(selection, outcomes)["budgets"]["25"]["methods"]
    assert changed["oracle"]["selected_ids"] == ["a"]
    assert changed["curvature"]["selected_ids"] == ["b", "c"]


def test_missing_h_and_spending_do_not_delete_or_reassign_markets(pool):
    rows, outcomes = pool
    outcomes["b"].update(after=None, spent=None)
    m = score_support(select_support(rows), outcomes)["budgets"]["25"]["methods"]
    assert m["simple"]["mean_h"] == 0.5625
    assert m["curvature"]["mean_h"] is m["curvature"]["spent"] is None
    assert m["curvature"]["h_bounds"] == [0.375, 0.625]
    assert m["random"]["mean_h"] is None
    assert m["random"]["h_bounds"] == [0.453125, 0.578125]
    assert m["oracle"]["mean_h"] is m["simple"]["regret"] is None


def test_unaffordable_or_no_bid_opportunity_does_not_count_as_a_ranking(pool):
    rows, outcomes = pool
    rows[1]["schedule_upper_bound"] = rows[2]["schedule_upper_bound"] = 0
    outcomes["b"]["spent"] = 0
    scores = score_support(select_support(rows), outcomes)["budgets"]
    assert not scores["10"]["ranking_available"]
    assert scores["10"]["feasible_nonempty_sets"] == 0
    assert scores["10"]["fixed_slots"]["methods"] == {}
    assert all(m["mean_h"] == 0.5 and m["allocated"] == 0 for m in scores["10"]["methods"].values())
    assert not scores["25"]["ranking_available"]
    assert scores["25"]["feasible_nonempty_sets"] == 1
    assert scores["25"]["methods"]["random"]["inclusion"] == {"a": 1}
    assert scores["25"]["methods"]["oracle"]["selected_ids"] == []


def test_replication_counts_match_independent_inventory_and_every_choice_is_feasible():
    rows = [_row(str(i), 300 if i % 2 else 600, i, i / 8, 0.5) for i in range(8)]
    for key, b in select_support(rows)["budgets"].items():
        audit = _budget(rows, int(key))
        assert b["budget"] == audit["budget"]
        assert b["feasible_nonempty_sets"] == audit["feasible_nonempty_sets"]
        slots = b["fixed_slots"]["slots"]
        assert slots == audit["equal_slots"]
        for block in (b, b["fixed_slots"]):
            for name, method in block["methods"].items():
                weights = method["inclusion"]
                assert (
                    sum(r["support_cap"] * weights.get(r["candidate_id"], 0) for r in rows)
                    <= b["budget"]
                )
                if block is not b and name != "none":
                    assert sum(weights.values()) == pytest.approx(slots)


def test_failed_validation_never_falls_back_to_a_different_decision(pool):
    rows, outcomes = pool
    for invalid in ([], rows * 2, [_row(str(i), 4, 1, 0.5, 0.1) for i in range(17)]):
        with pytest.raises(ValueError, match="distinct"):
            select_support(invalid)
    for field, value in (("support_cap", False), ("schedule_upper_bound", 99)):
        with pytest.raises(ValueError):
            select_support([{**rows[0], field: value}])
    original = select_support(rows)
    bad = deepcopy(original)
    bad["budgets"]["25"]["methods"]["flow"]["selected_ids"] = ["d"]
    del bad["selection_sha256"]
    bad["selection_sha256"] = canonical_hash(bad)
    with pytest.raises(ValueError, match="selection"):
        score_support(bad, outcomes)
    with pytest.raises(ValueError, match="cover"):
        score_support(original, {**outcomes, "extra": outcomes["d"]})
    for key, bad_value in (("before", float("nan")), ("after", -1), ("spent", 3)):
        with pytest.raises(ValueError):
            score_support(original, {**outcomes, "a": {**outcomes["a"], key: bad_value}})
    rows[3]["predictions"]["flow"]["risk"] = float("inf")
    with pytest.raises(ValueError, match="prediction"):
        select_support(rows)
