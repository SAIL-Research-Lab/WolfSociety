"""Cross-module study invariants and subprocess-backed Mock acceptance."""

import json
from pathlib import Path

import pytest

from wolfbench.artifacts import canonical_hash, read_json
from wolfbench.society.design import validate_bundle
from wolfbench.society.llm import RESEARCH_REQUEST_LIMIT, RequestBudget
from wolfbench.society.matrix import (
    GRID,
    MAIN,
    TAILS,
    campaign_plan,
    research_bundle,
    select_groups,
)
from wolfbench.society.runner import _bind_model, analyze_checks, run_campaign

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def study():
    source = read_json(ROOT / "examples/stock_society_inputs.json")
    return source, campaign_plan(source)


def test_frozen_jobs_and_rosters(study):
    source, plan = study
    assert read_json(ROOT / "research/experiment-budget.json") == plan["budget"]
    assert RESEARCH_REQUEST_LIMIT == plan["budget"]["proposed_envelope"]
    main = select_groups(plan, MAIN)
    assert len(main) == 96
    assert sum(len(g["k_grid"]) for g in main) == 352
    assert sum(g["policy_k"] is not None for g in main) == 48
    assert sum(g["tail_request_upper_bound"] for g in main) == 65280
    assert len(plan["groups"]) == len({canonical_hash(g) for g in plan["groups"]}) == 353
    for g in plan["groups"]:
        b = research_bundle(source, g)
        spec = validate_bundle(b)
        n = spec.n_retail
        assert n == g["retail"] and spec.n_background * 10 == n
        assert spec.background_order_quantity == 30 * g["capacity"]
        assert spec.k_grid == GRID[n]
        assert b["topology_protocol"]["equal_communities"]
        roster = plan["rosters"][g["roster_hash"]]
        assert len(roster["source_ids"]) == n // 5
        llms = set(roster["controller_allocation"]["llm_ids"])
        assert len(llms) == g["llm_count"]
        if g["stage"] == MAIN or n == 100:
            assert len(llms) == n
            assert set(roster["intent_order"]).issubset(llms)
        if n == 100 and g["stage"] == MAIN:
            assert g["split"] in ("scale_test", "scale_and_seed_test")
        amount = (
            len(llms)
            * g["llm_daily_limit"]
            * (
                spec.warmup_days
                + spec.observation_days * len(g["k_grid"])
                + (3 * len(TAILS) if g["policy_k"] else 0)
            )
        )
        assert g["request_upper_bound"] == amount


def test_unknown_subset_and_rehashed_edit_are_rejected(study, tmp_path):
    source, plan = study
    for filters in (dict(retail=200), dict(llm_count=6), dict(seed=101)):
        with pytest.raises(ValueError, match="no frozen"):
            select_groups(plan, MAIN, **filters)
    modified = {k: v for k, v in plan.items() if k != "plan_sha256"}
    modified["groups"] = plan["groups"][1:]
    modified["plan_sha256"] = canonical_hash(modified)
    with pytest.raises(ValueError, match="frozen"):
        run_campaign(source, modified, tmp_path / "altered", stage=MAIN)
    assert not (tmp_path / "altered").exists()


def test_model_pinning_and_secondary_slots(tmp_path):
    path = tmp_path / "slots.db"
    primary = dict(model="test", revision="abc")
    _bind_model(path, "primary", primary)
    _bind_model(path, "primary", primary)
    with pytest.raises(ValueError, match="slot"):
        _bind_model(path, "primary", dict(model="test", revision="changed"))
    with pytest.raises(ValueError, match="duplicates"):
        _bind_model(path, "secondary", primary)
    _bind_model(path, "secondary", dict(model="other", revision="xyz"))


def test_parallel_end_to_end_policy_and_transport(study, tmp_path):
    source, plan = study
    batch = tmp_path / "paired"
    report = run_campaign(
        source, plan, batch, stage=MAIN, retail=20, seed=5001, capacity=1.0, workers=2
    )
    assert report["engineering_passed"], report
    assert len(report["groups"]) == 2
    assert report["backend_kind"] == "mock"
    assert report["requests_per_second"] > 0
    with RequestBudget(batch / "mock.db", kind="mock", limit=RESEARCH_REQUEST_LIMIT) as ledger:
        assert 0 < ledger.used == report["logical_requests"] <= 760 * 2 + 480
    analysis = analyze_checks(batch, tmp_path / "analysis")
    assert len(analysis["artifacts_verified_once"]) == 10
    assert len(analysis["paired"]) == 6
    assert len(analysis["mechanism_comparisons"]["contrasts"]) == 3
    assert not analysis["mechanism_comparisons"]["unmatched"]
    forks = analysis["policy_branches"]
    assert tuple(r["policy"] for r in forks) == ("continue", *TAILS)
    assert len({r["checkpoint"] for r in forks}) == 1
    total = report["groups"][0]["total_cost"]
    total["input_tokens"] += 1
    (batch / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="total cost"):
        analyze_checks(batch, tmp_path / "wrong-cost")
    total["input_tokens"] -= 1
    report["groups"][1]["policy_worlds"].pop()
    (batch / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="omits"):
        analyze_checks(batch, tmp_path / "invalid")
