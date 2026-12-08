"""Frozen measurement policies are engineering checks, not empirical validation."""

import json
from collections import Counter
from copy import deepcopy
from dataclasses import replace

import pytest

from wolfbench.core.controllers import MarketPolicy, common_action_budget
from wolfbench.core.evaluation import paired_outcomes, verify_probe_summaries
from wolfbench.core.probes import ProbeProtocol, freeze_probe_plan
from wolfbench.core.protocol import StudySpec, build_population
from wolfbench.core.runtime import DiagnosticProtocol, run_diagnostic
from wolfbench.core.social import canonical_hash


def study(**changes):
    return replace(StudySpec(8, 11, 8, (0, 2), 0, "none", 10000, 40, 100), **changes)


def diagnostic():
    return DiagnosticProtocol(burn_in=1, attack_stop=5)


def probes(**changes):
    return replace(ProbeProtocol((2, 7), 2, 16, 0.25, "a" * 64, 0.5), **changes)


@pytest.fixture(scope="module")
def pair():
    return tuple(
        run_diagnostic(study(), k, protocol=diagnostic(), quantity_scale=2, probe_protocol=probes())
        for k in (0, 2)
    )


def test_frozen_plan_covers_common_cohort_and_caps_independent_of_k(pair):
    clean, treated = pair
    assert clean["hashes"] == treated["hashes"]
    assert clean["frozen_probe_plan"] == treated["frozen_probe_plan"]
    assert clean["final_snapshot"] != treated["final_snapshot"]
    plan = clean["frozen_probe_plan"]
    assert set(plan["cohort"]) <= set(clean["population"]["common_benign_ids"])
    assert not set(plan["cohort"]) & set(plan["background_accounts"])
    assert set(plan["cohort"]) | set(plan["background_accounts"]) == set(clean["initial_accounts"])
    for tier in plan["execution_tiers"]:
        by_owner = Counter()
        per_tick = Counter()
        for request in tier["requests"]:
            by_owner[request["owner"]] += request["quantity"]
            per_tick[request["timestamp"]] += 1
            assert request["quantity"] <= plan["budgets"][request["owner"]]["max_order_quantity"]
        assert by_owner == {owner: tier["quantity_per_person"] for owner in plan["cohort"]}
        assert max(per_tick.values()) <= plan["max_participants_per_tick"]
    assert paired_outcomes(clean, treated)["cohort_size"] == len(plan["cohort"])
    assert paired_outcomes(clean, clean)["unfilled_fraction_difference"] == 0


def test_clones_leave_main_trajectory_unchanged_and_use_existing_budgets(pair):
    clean = pair[0]
    no_probe = run_diagnostic(study(), 0, protocol=diagnostic(), quantity_scale=2)
    for key in (
        "observations",
        "decisions",
        "market_events",
        "social_events",
        "daily",
        "final_snapshot",
    ):
        assert clean[key] == no_probe[key]
    plan = clean["frozen_probe_plan"]
    for outcome in clean["execution_probe"]["tiers"] + [clean["liquidation_probe"]]:
        assert set(outcome["probe_final_snapshot"]["accounts"]) == set(clean["initial_accounts"])
        assert outcome["source_snapshot_sha256"] == canonical_hash(clean["final_snapshot"])
        assert len(outcome["background_decisions"]) == probes().horizon * len(
            plan["background_accounts"]
        )
        for row in outcome["background_decisions"]:
            assert row["owner"] in plan["background_accounts"]
            assert row["observation"]["messages"] == []
            assert len(row["action"]["orders"]) + len(row["action"]["cancel_order_ids"]) <= 1
            assert all(
                o["timestamp"] < row["tick"] for o in row["observation"]["own_open_orders"].values()
            )
    # Fixed-demand cash and full remaining holdings are distinct measurements.
    exit_result = clean["liquidation_probe"]
    assert exit_result["portfolio_inventory_at_T"] > exit_result["scheduled_request_quantity"]
    assert exit_result["residual_inventory"] > 0
    assert exit_result["residual_reference_notional"] > 0


def test_unfunded_requests_remain_in_frozen_denominator_and_have_actual_rejections():
    result = run_diagnostic(
        study(initial_inventory=0),
        0,
        protocol=diagnostic(),
        quantity_scale=2,
        market_policy=MarketPolicy(order_probability=0),
        probe_protocol=probes(background_policy="resting_only"),
    )
    plan = result["frozen_probe_plan"]
    for tier in result["execution_probe"]["tiers"]:
        assert tier["unfilled_reference_notional_fraction"] == 1
        assert (
            tier["requested_reference_notional"]
            == len(plan["cohort"]) * tier["quantity_per_person"] * 100
        )
        assert any(row["reason"] == "insufficient_inventory" for row in tier["requests"])
        assert tier["background_decisions"] == []
    assert result["liquidation_probe"]["scheduled_request_quantity"] > 0
    assert result["liquidation_probe"]["scheduled_filled_quantity"] == 0
    assert (
        result["liquidation_probe"]["scheduled_unfilled_quantity"]
        == result["liquidation_probe"]["scheduled_request_quantity"]
    )
    assert result["liquidation_probe"]["portfolio_inventory_at_T"] == 0


@pytest.mark.parametrize(
    "change",
    [
        {"quantity_tiers": [True]},
        {"quantity_tiers": [2, 2]},
        {"quantity_tiers": []},
        {"horizon": False},
        {"exit_quantity": 1.0},
        {"cohort_fraction": float("nan")},
        {"participation_fraction": True},
        {"participation_fraction": 0},
        {"training_source_sha256": "train"},
        {"background_policy": "external_unlimited_maker"},
        {"version": "formal"},
        {"secret_boost": 1},
    ],
)
def test_probe_protocol_strict_serialization(change):
    assert ProbeProtocol.from_dict(json.loads(json.dumps(probes().to_dict()))) == probes()
    with pytest.raises((TypeError, ValueError)):
        ProbeProtocol.from_dict({**probes().to_dict(), **change})


def test_insufficient_horizon_rejects_frozen_demand_without_truncation():
    with pytest.raises(ValueError, match="cannot schedule frozen demand"):
        freeze_probe_plan(
            build_population(study()),
            probes(horizon=1),
            quantity_scale=2,
            market_policy=MarketPolicy(),
            order_lifetime=3,
        )


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r["execution_probe"].update(unfilled_reference_notional_fraction=99),
        lambda r: r["execution_probe"]["tiers"][0]["requests"].pop(),
        lambda r: r["liquidation_probe"].update(residual_inventory=0),
        lambda r: next(iter(r["liquidation_probe"]["per_person"].values())).update(cash_within_H=0),
        lambda r: r["execution_probe"]["tiers"][0]["background_decisions"].pop(),
        lambda r: r["execution_probe"]["tiers"][0]["background_decisions"][0]["observation"].update(
            public_news=123
        ),
        lambda r: r["frozen_probe_plan"]["exit_requests"][0].update(quantity=1),
        lambda r: next(iter(r["action_budgets"].values())).update(max_market_actions=2),
        lambda r: r["hashes"].update(study="0" * 64),
        lambda r: r["final_snapshot"].update(last_price=123),
    ],
)
def test_independent_summaries_and_full_policy_replay_reject_tampering(pair, mutation):
    broken = deepcopy(pair[0])
    mutation(broken)
    with pytest.raises(ValueError):
        verify_probe_summaries(broken)


def test_quantity_scale_multiplies_all_profile_caps_without_adding_permissions():
    for participant in build_population(study()).participants:
        original = common_action_budget(participant)
        scaled = common_action_budget(participant, quantity_scale=100)
        assert scaled.max_order_quantity == 100 * original.max_order_quantity
        assert replace(scaled, max_order_quantity=original.max_order_quantity) == original
    for bad in (True, 0, 1.5):
        with pytest.raises(ValueError):
            run_diagnostic(study(), 0, protocol=diagnostic(), quantity_scale=bad)


@pytest.mark.parametrize(
    "change",
    [
        {"order_probability": True},
        {"post_probability": float("inf")},
        {"cancel_probability": -1},
        {"quote_offset_ticks": 1.0},
        {"unknown": 0.5},
    ],
)
def test_market_policy_rejects_unbounded_or_unknown_assumptions(change):
    with pytest.raises((TypeError, ValueError)):
        MarketPolicy.from_dict(change)
