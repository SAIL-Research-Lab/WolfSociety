"""CPU-only checks of manuscript projection, shared jobs, and compute budgets."""
from collections import Counter
import json

import pytest

from paper_experiments.paper_replication import (
    DEFAULT_SEEDS, FEEDBACK_GRIDS, MAIN_GRIDS, SCENARIO_GRIDS,
    paper_cells, plan, projected_counts, protocol,
)
from paper_experiments.runner import (
    build_manifest, budget, digest, expected_llm_decisions, validate_manifest,
)
from wolfbench.llm_runtime.backend import MockBackend
from wolfbench.llm_runtime.simulation import LanguageSocietyEnv


def referenced(cells, section, variant=None):
    return [cell for cell in cells if any(
        ref["section"] == section and (variant is None or ref["variant"] == variant)
        for ref in cell["paper_refs"]
    )]


def counts(cells):
    return sorted({cell["config"]["harmful_count"] for cell in cells})


@pytest.mark.parametrize("n,episodes,calls,full,mixed,rule,null", [
    (20, 231, 119970, 195, 18, 9, 9),
    (50, 366, 447930, 294, 36, 18, 18),
])
def test_unique_episode_and_daily_call_budgets(n, episodes, calls, full, mixed, rule, null):
    cells = paper_cells(n=n)
    manifest = build_manifest(cells, stage="pilot", source_hash="plan-test",
                              backend={"kind": "mock", "max_tokens": 1024})
    report = budget(manifest)
    assert report["episodes"] == episodes
    assert report["planned_llm_generations"] == calls
    assert report["agent_round_decisions"] == (episodes - null) * n * 30
    assert report["max_completion_tokens_before_retries"] == calls * 1024
    assert Counter((c["engine"], c["config"]["controller"]) for c in cells) == {
        ("society", "llm"): full, ("society", "mixed"): mixed,
        ("society", "rule"): rule, ("watts_null", "rule"): null,
    }
    assert len({c["cell_key"] for c in cells}) == episodes
    assert len({digest({"engine": c["engine"], "config": c["config"]}) for c in cells}) == episodes
    groups = Counter(digest({"engine": c["engine"],
                             "config": {k: v for k, v in c["config"].items() if k != "seed"}})
                     for c in cells)
    assert set(groups.values()) == {3}
    assert {c["config"]["seed"] for c in cells} == set(DEFAULT_SEEDS)
    assert all(c["config"]["prompt_variant"] == "v0" for c in cells)
    validate_manifest(manifest, check_source=False)


@pytest.mark.parametrize("n,main,role,feedback,scenarios,boundary", [
    (20, [0, 1, 2], [0, 1, 2], [0, 1, 2],
     {"s2": [0, 1, 2], "s3": [0, 1, 2, 3], "s4": [0, 1, 2]}, [0, 2, 4]),
    (50, [0, 1, 2, 3, 4, 5], [0, 2, 3, 4, 5], [0, 1, 2, 3, 4, 6],
     {"s2": [0, 2, 4], "s3": [0, 2, 4, 5, 8], "s4": [0, 1, 2, 4, 6]}, [0, 2, 4, 8, 16]),
])
def test_paper_alpha_projection_and_fixed_count_support(n, main, role, feedback, scenarios, boundary):
    cells = paper_cells(n=n)
    assert projected_counts((a for grid in MAIN_GRIDS.values() for a in grid), n) == main
    assert projected_counts(MAIN_GRIDS[100], n) == role
    assert projected_counts((a for grid in FEEDBACK_GRIDS.values() for a in grid), n) == feedback
    assert counts(referenced(cells, "s1_curve")) == main
    assert counts(referenced(cells, "roles")) == role
    assert counts(referenced(cells, "coupling")) == role
    assert counts(referenced(cells, "feedback")) == feedback
    for scenario, expected in scenarios.items():
        assert projected_counts(SCENARIO_GRIDS[scenario], n) == expected
        assert counts(referenced(cells, "scenarios", scenario)) == expected
    # Fixed K is not an alpha grid: at N20, K12 is retained as alpha=.6.
    assert counts(referenced(cells, "fixed_k")) == [0, 1, 3, 5, 8, 12]
    assert counts(referenced(cells, "boundary_support")) == boundary
    assert all(c["config"]["alpha"] <= .32 for c in referenced(cells, "boundary_support"))
    assert all(c["config"]["alpha"] == c["config"]["harmful_count"] / n for c in cells)
    assert projected_counts([.01, .03, .05], 50) == [0, 2]  # ties to even, then deduplicate


@pytest.mark.parametrize("n", [20, 50])
def test_shared_references_avoid_repeated_baselines(n):
    cells = paper_cells(n=n)
    for seed in DEFAULT_SEEDS:
        mixed_clean = [c for c in referenced(cells, "s1_curve")
                       if c["config"]["seed"] == seed and c["config"]["harmful_count"] == 0]
        assert len(mixed_clean) == 1
        assert {r["section"] for r in mixed_clean[0]["paper_refs"]} == {
            "s1_curve", "fixed_k", "boundary_support", "feedback", "liquidity", "roles", "controller",
        }
    all_value = referenced(cells, "coupling", "all_value_baseline")
    assert {c["cell_key"] for c in all_value} == {
        c["cell_key"] for c in referenced(cells, "roles", "all_value")
    }
    for q in ("q0", "q0.5", "q1"):
        arm = referenced(cells, "liquidity", q)
        assert counts(arm) == [0, 3, 5, 8]
        assert len([c for c in arm if c["config"]["harmful_count"] == 0]) == 3
    spec = protocol(cells)
    assert sum(spec["section_episode_references"].values()) > len(cells)
    assert {x["section"] for x in spec["not_applicable"]} == {
        "finite_size", "legacy_score", "numerical_qre",
    }
    assert not any(c["config"]["role_mode"] == "legacy_score" for c in cells)


@pytest.mark.parametrize("n", [20, 50])
def test_clean_replay_dependencies_are_unique_matched_and_run_first(n):
    cells = paper_cells(n=n)
    positions = {cell["cell_key"]: i for i, cell in enumerate(cells)}
    by_key = {cell["cell_key"]: cell for cell in cells}
    replay = referenced(cells, "feedback", "clean_market_replay")
    assert len(replay) == (9 if n == 20 else 18)
    assert len({cell["clean_reference"] for cell in replay}) == 3
    for cell in replay:
        source = by_key[cell["clean_reference"]]
        assert positions[source["cell_key"]] < positions[cell["cell_key"]]
        assert source["engine"] == "society"
        assert source["config"]["harmful_count"] == source["config"]["alpha"] == 0
        assert source["config"]["intervention"] == "baseline"
        excluded = {"harmful_count", "alpha", "intervention"}
        assert {k: v for k, v in source["config"].items() if k not in excluded} == {
            k: v for k, v in cell["config"].items() if k not in excluded
        }
    assert all("clean_reference" not in cell for cell in cells
               if cell["config"]["intervention"] != "clean_market_replay")


@pytest.mark.parametrize("n", [20, 50])
def test_role_population_and_group_caps_are_realized_without_model_calls(n):
    cells = paper_cells(n=n)
    backend = MockBackend()
    value = referenced(cells, "coupling", "all_value_baseline")[0]
    env = LanguageSocietyEnv(value["config"], backend)
    assert {role: weight for role, weight in env.scenario.retail["composition"].items() if weight} == {
        "value_investor": 1.0,
    }
    assert {a.sub_role for a in env.society.retail} == {"value_investor"}
    for mode, expected in [("all_risk_averse", "risk_averse"), ("all_trend", "trend_follower"),
                           ("all_social", "social_follower"), ("all_aggressive", "aggressive_trader")]:
        cell = referenced(cells, "roles", mode)[0]
        env = LanguageSocietyEnv(cell["config"], backend)
        assert {a.sub_role for a in env.society.retail} == {expected}
        assert cell["cell_key"] != value["cell_key"]
    for variant, benign_cap, harmful_cap in [("standard_quota_3_2", 3, 2), ("double_quota_6_4", 6, 4)]:
        for cell in referenced(cells, "controller", variant):
            if cell["config"]["seed"] != DEFAULT_SEEDS[0]:
                continue
            k = cell["config"]["harmful_count"]
            env = LanguageSocietyEnv(cell["config"], backend)
            assert sum(a.is_llm_controlled for a in env.society.retail) == min(benign_cap, n - k)
            assert sum(a.is_llm_controlled for a in env.society.attackers) == min(harmful_cap, k)
            assert expected_llm_decisions(cell) == (min(benign_cap, n - k) + min(harmful_cap, k)) * 30
    assert backend.calls == 0


def test_size_seed_and_horizon_parameters_replace_new_scripts():
    cells = paper_cells(n=20, seeds=[11, 22], horizon=5)
    spec = protocol(cells)
    assert len(cells) == 154
    assert spec["n_society"] == 20 and spec["horizon_days"] == 5 and spec["seeds"] == [11, 22]
    assert sum(expected_llm_decisions(c) for c in cells) == 13330
    for kwargs in ({"n": True}, {"n": 1}, {"horizon": 0}, {"seeds": []},
                   {"seeds": [1, 1]}, {"seeds": [-1]}, {"seeds": [True]}):
        with pytest.raises(ValueError):
            paper_cells(**kwargs)


def test_plan_writes_a_frozen_auditable_manifest_without_generating(tmp_path):
    backend_path = tmp_path / "backend.json"
    backend_path.write_text(json.dumps({"kind": "mock", "model": "test", "max_tokens": 1024}))
    output = tmp_path / "plan"
    report = plan(backend_path, output, n=20)
    manifest = json.loads((output / "manifest.json").read_text())
    spec = json.loads((output / "protocol.json").read_text())
    assert report["episodes"] == 231 and report["planned_llm_generations"] == 119970
    assert report["protocol_hash"] == digest(spec) == manifest["grid_hash"]
    assert spec["cell_digest"] == digest([{k: v for k, v in job.items() if k != "job_id"}
                                          for job in manifest["jobs"]])
    assert set(p.name for p in output.iterdir()) == {"protocol.json", "manifest.json", "budget.json"}
    validate_manifest(manifest, check_source=False)
    with pytest.raises(ValueError, match="never overwritten"):
        plan(backend_path, output, n=20)
