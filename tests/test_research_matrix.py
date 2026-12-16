"""Cross-module study invariants and subprocess-backed Mock acceptance."""

import json
from pathlib import Path

import pytest

from wolfbench.artifacts import canonical_hash, read_json
from wolfbench.society.design import validate_bundle
from wolfbench.society.llm import RESEARCH_REQUEST_LIMIT, RequestBudget
from wolfbench.society.matrix import (
    BRIDGE,
    CALIBRATION,
    CHANNELS,
    GRID,
    MAIN,
    NOTICE,
    campaign_plan,
    research_bundle,
    select_groups,
)
from wolfbench.society.policy import NOTICE_NAMES, POLICY_NAMES
from wolfbench.society.runner import _bind_model, analyze_checks, run_campaign

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def study():
    source = read_json(ROOT / "examples/stock_society_inputs.json")
    return source, campaign_plan(source)


def test_frozen_jobs_and_rosters(study):
    source, plan = study
    assert read_json(ROOT / "research/experiment-budget.json") == plan["budget"]
    assert RESEARCH_REQUEST_LIMIT >= plan["budget"]["proposed_envelope"]
    main = select_groups(plan, MAIN)
    assert len(main) == 96
    assert sum(len(g["k_grid"]) for g in main) == 352
    assert sum(bool(g["policy_doses"]) for g in main) == 48
    assert sum(g["tail_request_upper_bound"] for g in main) == 130560
    assert len(plan["groups"]) == len({canonical_hash(g) for g in plan["groups"]}) == 445
    assert any(g["isolated_senders_before"] for g in main)
    assert all(g["isolated_senders_before"] == g["isolated_senders_after"] for g in main)
    channels = select_groups(plan, CHANNELS, retail=20, seed=6340, capacity=1)
    channels += select_groups(plan, NOTICE, retail=20, seed=6340, capacity=1)
    assert all(g["isolated_senders_before"] and not g["isolated_senders_after"] for g in channels)
    assert len({g["routing_network_hash"] for g in channels}) == 1
    assert len(channels) == 4
    for g in plan["groups"]:
        if g["stage"] in (CHANNELS, NOTICE):
            assert not g["isolated_senders_after"]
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
                + (3 * len(g["policy_names"][1:]) * len(g["policy_doses"]))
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
        assert 0 < ledger.used == report["logical_requests"] <= 760 * 2 + 960
    analysis = analyze_checks(batch, tmp_path / "analysis")
    assert len(analysis["artifacts_verified_once"]) == 14
    assert len(analysis["paired"]) == 4
    assert len(analysis["mechanism_comparisons"]["contrasts"]) == 2
    assert len(analysis["mechanism_comparisons"]["isolation_cost"]) == 1
    assert all(row["k"] > 0 for row in analysis["paired"])
    assert not analysis["mechanism_comparisons"]["unmatched"]
    forks = analysis["policy_branches"]
    assert tuple(r["policy"] for r in forks) == POLICY_NAMES
    assert len({r["checkpoint"] for r in forks}) == 1
    assert len({r["control_checkpoint"] for r in forks}) == 1
    assert all(row["checkpoint"] != row["control_checkpoint"] for row in forks)
    assert len(analysis["policy_comparisons"]) == 10
    assert all(len(row["paired"]["levels"]) == 2 for row in forks)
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


def test_same_policy_design_in_calibration_and_replication_without_seed_overlap(study):
    _, plan = study
    diagnostic = select_groups(plan, CALIBRATION)
    confirm = select_groups(plan, BRIDGE)
    assert len(diagnostic) == 8 and len(confirm) == 80
    assert {g["split"] for g in diagnostic} == {"diagnostic"}
    assert {g["split"] for g in confirm} == {"replication"}
    assert not {g["seed"] for g in confirm}.intersection(g["seed"] for g in diagnostic)
    for g in confirm + diagnostic:
        assert g["llm_count"] == g["retail"] == 20
        assert g["mechanism"]["bridge_access"]
        assert g["mechanism"]["source_channel"] == "messages_only"
        blocked = g["route"] == "blocked"
        assert g["policy_doses"] == ([0, 1] if blocked else [])
        assert g["policy_names"] == (list(POLICY_NAMES) if blocked else [])
        assert g["request_upper_bound"] == (1480 if blocked else 520)


@pytest.mark.parametrize("stage, count", [(CHANNELS, 6), (NOTICE, 8)])
def test_channel_and_visibility_audits(study, tmp_path, stage, count):
    source, plan = study
    batch = tmp_path / "batch"
    report = run_campaign(
        source, plan, batch, stage=stage, retail=20, seed=6340, capacity=0.5, workers=1
    )
    assert report["engineering_passed"], report
    analysis = analyze_checks(batch, tmp_path / "verified")
    assert len(analysis["artifacts_verified_once"]) == count
    assert all(
        len(r["intraday_exit"]) == 2 and len(r["natural_sells"]) == 6 for r in analysis["paired"]
    )
    if stage == CHANNELS:
        assert len(analysis["source_comparisons"]["contrasts"]) == 2
        assert not analysis["source_comparisons"]["interactions"]
        assert [r["channel"] for r in analysis["source_comparisons"]["unmatched"]] == ["both"]
        notice = tmp_path / "notice"
        run_campaign(
            source, plan, notice, stage=NOTICE, retail=20, seed=6340, capacity=0.5, workers=1
        )
        analysis = analyze_checks(batch, tmp_path / "combined", reference_batches=[notice])
        assert len(analysis["paired"]) == 4
        assert len(analysis["artifacts_verified_once"]) == 14
        assert len({g["group"]["roster_hash"] for g in report["groups"]}) == 1
        assert all(set(p["source_diagnostics"]) == {"clean", "treated"} for p in analysis["paired"])
        assert all(
            p["source_diagnostics"]["clean"]["reachable_peers"] >= 1 for p in analysis["paired"]
        )
        assert len(analysis["source_comparisons"]["contrasts"]) == 3
        assert len(analysis["source_comparisons"]["interactions"]) == 1
        for pair in analysis["paired"]:
            audit = pair["path_audit"]
            assert audit["identical_non_sender_inputs"] > 0
            assert not audit["review"] and not audit["first_difference"]
            assert not audit["day_4"]["direct_in_either_peer_plan"]
        assert not analysis["source_comparisons"]["unmatched"]
        assert (
            len(
                select_groups(
                    plan,
                    CHANNELS,
                    retail=20,
                    seed=6340,
                    capacity=0.5,
                    source_channel="messages_only",
                )
            )
            == 1
        )
        assert tuple(r["policy"] for r in analysis["policy_branches"]) == NOTICE_NAMES
    else:
        assert tuple(r["policy"] for r in analysis["policy_branches"]) == NOTICE_NAMES
        assert len(analysis["policy_comparisons"]) == 8
        row = report["groups"][0]["policy_worlds"][0]
        assert row["k"] == 0
        row["k"] = 1
        (batch / "report.json").write_text(json.dumps(report))
        with pytest.raises(ValueError, match="omits"):
            analyze_checks(batch, tmp_path / "tampered")


def test_policy_contrast_direction_and_missing_demand():
    from wolfbench.society.runner import _policy_contrasts

    def level(name, c, t):
        return {
            "group": {"stage": NOTICE},
            "policy": name,
            "paired": {"levels": [{"day": 4, "clean": c, "treated": t}]},
        }

    result = _policy_contrasts(
        [
            level("continue", 0.3, 0.9),
            level("stop", None, 0.7),
            level("stop_private", 0.3, 0.7),
            level("stop_confirmed", 0.2, 0.4),
        ]
    )
    assert result[0]["excess_gain"] is None
    assert result[-1]["from"] == "stop_private" and result[-1]["to"] == "stop_confirmed"
    assert result[-1]["gain"] == pytest.approx({"clean": 0.1, "treated": 0.3})
    assert result[-1]["excess_gain"] == pytest.approx(0.2)
