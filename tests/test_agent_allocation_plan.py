"""Offline allocation contracts, not tests of financial or LLM validity."""

import json
from copy import deepcopy

import pytest

from scripts.plan_agent_allocation import build_plan, digest, main


def population(mode="localized"):
    return {
        "agents": [
            {"agent_id": f"p{i:03}", "community": "a" if i < 12 else "b"} for i in range(20)
        ],
        "seed": 101,
        "allocation_mode": mode,
        "k_grid": [0, 1, 4],
        "coverages": [0, 0.2, 0.5, 1],
        "provenance": "synthetic test population; not empirical evidence",
        "budget": {
            "warmup_days": 1,
            "observation_days": 6,
            "daily_call_limit": 2,
            "condition_copies": 2,
        },
    }


@pytest.mark.parametrize("mode", ["global", "localized"])
def test_frozen_intents_controllers_and_nested_coverage(mode):
    plan = build_plan(population(mode))
    previous_llms = set()
    reference_harmful = None
    for row in plan["coverages"]:
        llms = set(row["llm_ids"])
        assert previous_llms <= llms
        previous_llms = llms
        assert len({k["controller_map_sha256"] for k in row["by_k"]}) == 1
        harmful = [k["harmful_ids"] for k in row["by_k"]]
        assert all(set(a) <= set(b) for a, b in zip(harmful, harmful[1:]))
        if reference_harmful is None:
            reference_harmful = harmful
        assert harmful == reference_harmful
        for k in row["by_k"]:
            counts = k["counts"]
            assert sum(counts.values()) == 20
            assert counts["harmful_llm"] + counts["harmful_rule"] == k["k"]
            assert counts["harmful_llm"] + counts["benign_llm"] == row["llm_count"]
    assert previous_llms == {row["agent_id"] for row in population()["agents"]}


def test_local_roles_outside_and_realized_alphas():
    plan = build_plan(population())
    assert plan["target_community"] == "a"
    assert len(plan["source_ids"]) == 12 and len(plan["outside_ids"]) == 8
    assert len(set(plan["anchors"])) == 3
    for row in plan["coverages"]:
        if row["reference_type"] == "pure_rule":
            continue
        for k in row["by_k"]:
            assert k["source_common_benign_llm"] >= 1
            assert k["outside_llm"] >= 1
            if k["k"]:
                assert k["counts"]["harmful_llm"] >= 1
            else:
                assert k["counts"]["harmful_llm"] == 0
            assert k["alpha_global"] == k["k"] / 20
            assert k["alpha_local"] == k["k"] / 12
    assert all(
        a["potential_harmful_rank"] is None
        for a in plan["coverages"][1]["agents"]
        if a["agent_id"] in plan["outside_ids"]
    )


def test_determinism_permutations_and_seed_changes():
    payload = population()
    first = build_plan(payload)
    assert build_plan(payload) == first
    payload["agents"].reverse()
    payload["coverages"].reverse()
    assert build_plan(payload) == first
    payload["seed"] = 214
    other = build_plan(payload)
    assert other["hashes"]["intent_order"] != first["hashes"]["intent_order"]
    assert other["hashes"]["llm_order"] != first["hashes"]["llm_order"]
    frozen = deepcopy(first)
    recorded = frozen.pop("plan_sha256")
    assert digest(frozen) == recorded


def test_coverage_does_not_change_intent_or_total_order():
    payload = population()
    first = build_plan(payload)
    payload["coverages"] = [0.5]
    second = build_plan(payload)
    assert first["intent_order"] == second["intent_order"]
    assert first["llm_order"] == second["llm_order"]
    assert first["coverages"][2] == second["coverages"][0]


def test_global_local_use_same_intent_priority_and_tie_label():
    payload = population("global")
    global_order = build_plan(payload)["intent_order"]
    payload["allocation_mode"] = "localized"
    local = build_plan(payload)
    assert local["intent_order"] == [a for a in global_order if a in local["source_ids"]]
    payload["agents"] = [
        {"agent_id": f"p{i:03}", "community": 2 if i < 10 else 1} for i in range(20)
    ]
    assert build_plan(payload)["target_community"] == 1


def test_budget_counts_distinct_coverage_warmups_without_rule_calls():
    plan = build_plan(population())
    rule = plan["coverages"][0]
    assert rule["llm_count"] == 0 and rule["llm_ids"] == []
    assert rule["budget"]["requests_upper_bound"] == 0
    assert all(a["controller"] == "rule" for a in rule["agents"])
    # M * c * (W + three K branches * T) * two non-sharing conditions.
    expected = (4 + 10 + 20) * 2 * (1 + 3 * 6) * 2
    assert plan["budget"]["total_requests_upper_bound"] == expected
    assert plan["budget"]["actual_ledger_remaining"] is None
    assert plan["budget"]["campaign_attempt_ceiling"] is None
    assert plan["budget"]["fits_full_campaign_ceiling"] is None
    assert all(row["budget"]["fits_full_campaign_ceiling"] is None for row in plan["coverages"])
    assert not plan["budget"]["execution_authorized"]
    assert plan["real_model_calls"] == 0
    payload = population()
    payload["budget"]["condition_copies"] = 100
    assert build_plan(payload)["budget"]["fits_full_campaign_ceiling"] is None
    payload["campaign_attempt_ceiling"] = 40_000
    assert build_plan(payload)["budget"]["fits_full_campaign_ceiling"] is False


def test_explicit_ceiling_only_controls_comparison_not_execution():
    payload = population()
    baseline = build_plan(payload)
    total = baseline["budget"]["total_requests_upper_bound"]
    payload["campaign_attempt_ceiling"] = None
    assert build_plan(payload) == baseline
    payload["campaign_attempt_ceiling"] = total
    exact = build_plan(payload)
    assert exact["budget"]["fits_full_campaign_ceiling"] is True
    assert all(row["budget"]["fits_full_campaign_ceiling"] is True for row in exact["coverages"])
    assert exact["intent_order"] == baseline["intent_order"]
    assert exact["llm_order"] == baseline["llm_order"]
    assert not exact["budget"]["execution_authorized"]
    payload["campaign_attempt_ceiling"] = total - 1
    assert build_plan(payload)["budget"]["fits_full_campaign_ceiling"] is False
    payload["campaign_attempt_ceiling"] = 1_000_000
    assert build_plan(payload)["budget"]["fits_full_campaign_ceiling"] is True


@pytest.mark.parametrize(
    "grid", [[0, 12], [0, 20], [0, 1.5], [1, 4], [0, 4, 1], [0, 1, 1], [0, True]]
)
def test_invalid_integer_k_grid_is_rejected_not_rounded(grid):
    payload = population()
    payload["k_grid"] = grid
    with pytest.raises(ValueError):
        build_plan(payload)


@pytest.mark.parametrize("coverage", [0.01, 0.1, 0.99])
def test_infeasible_mixed_count_is_rejected(coverage):
    payload = population()
    payload["coverages"] = [coverage]
    with pytest.raises(ValueError, match="infeasible"):
        build_plan(payload)


def test_only_clean_grid_and_reference_exemptions():
    payload = population()
    payload["k_grid"] = [0]
    plan = build_plan(payload)
    assert len(plan["anchors"]) == 2
    assert all(not row["by_k"][0]["harmful_ids"] for row in plan["coverages"])
    payload["agents"] = payload["agents"][:2] + payload["agents"][-1:]
    payload["k_grid"] = [0, 1]
    payload["coverages"] = [0, 1]
    plan = build_plan(payload)
    assert [row["llm_count"] for row in plan["coverages"]] == [0, 3]


@pytest.mark.parametrize(
    "change",
    [
        {"seed": True},
        {"coverages": [True]},
        {"coverages": [float("nan")]},
        {"coverages": [0.2, 0.2]},
        {"allocation_mode": "unknown"},
        {"budget": {"daily_call_limit": 1}},
        {"budget": {"condition_copies": 0}},
        {"campaign_attempt_ceiling": 0},
        {"campaign_attempt_ceiling": -1},
        {"campaign_attempt_ceiling": True},
        {"campaign_attempt_ceiling": 40_000.0},
    ],
)
def test_invalid_contracts(change):
    payload = {**population(), **change}
    with pytest.raises(ValueError):
        build_plan(payload)


def test_cli_is_offline_and_does_not_overwrite(tmp_path, capsys):
    source, output = tmp_path / "population.json", tmp_path / "plan.json"
    source.write_text(json.dumps(population()))
    assert main(["--input", str(source), "--output", str(output)]) == 0
    saved = output.read_bytes()
    result = json.loads(saved)
    assert result["planning_only"] and not result["runtime_compatible"]
    assert json.loads(capsys.readouterr().out)["real_model_calls"] == 0
    with pytest.raises(SystemExit) as error:
        main(["--input", str(source), "--output", str(output)])
    assert error.value.code == 2
    assert output.read_bytes() == saved


def test_cli_rejects_duplicate_json_keys(tmp_path):
    source, output = tmp_path / "bad.json", tmp_path / "plan.json"
    source.write_text('{"seed": 1, "seed": 2}')
    with pytest.raises(SystemExit):
        main(["--input", str(source), "--output", str(output)])
    assert not output.exists()


@pytest.mark.parametrize("n", [20, 50, 100, 200, 500, 1000])
def test_supported_scale_plans_are_allocations_not_world_runs(n):
    payload = population()
    source_size = n * 3 // 5
    payload["agents"] = [
        {"agent_id": f"p{i:04}", "community": "a" if i < source_size else "b"} for i in range(n)
    ]
    payload["k_grid"] = [0, 1, source_size // 5]
    plan = build_plan(payload)
    assert [row["llm_count"] for row in plan["coverages"]] == [0, n // 5, n // 2, n]
    assert len(plan["llm_order"]) == len(set(plan["llm_order"])) == n
    assert plan["planning_only"] and plan["real_model_calls"] == 0
    for row in plan["coverages"][1:]:
        assert row["by_k"][1]["counts"]["harmful_llm"] == 1
        assert row["by_k"][0]["outside_llm"] >= 1
    original_grid = plan["k_grid"].copy()
    payload["k_grid"].append(source_size - 1)
    assert plan["k_grid"] == original_grid
