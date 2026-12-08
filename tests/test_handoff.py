"""Portable pilot evidence and pre-dispatch budget failure contracts."""

from copy import deepcopy

import pytest
from test_calibration import source

from wolfbench.artifacts import read_json, write_json
from wolfbench.core.calibration import build_calibration_bundle
from wolfbench.core.controllers import MarketPolicy
from wolfbench.handoff import analyze_handoff, budget_estimate, make_plan, parse_plan, run_handoff


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    bundle = tmp_path / "calibration"
    profile = build_calibration_bundle(source(tmp_path), bundle, train_fraction=0.5)
    (tmp_path / "fit").mkdir()
    fit = tmp_path / "fit/summary.json"
    write_json(
        fit,
        {
            "source_profile_sha256": profile.sha256,
            "selected_market_policy": MarketPolicy().to_dict(),
            "selected_order_lifetime": 3,
            "status": "completed",
            "source_unchanged_during_fit": True,
            "quantity_scale": profile.runtime_parameters["quantity_scale"],
        },
    )
    # Fit reconstruction is tested in test_market_fit; these small fixtures
    # isolate portable runner/audit contracts without rerunning the 50-world fit.
    monkeypatch.setattr(
        "wolfbench.core.market_fit.verify_market_fit", lambda path: read_json(path / "summary.json")
    )
    plan = make_plan(bundle, fit, backend="mock")
    plan["study"].update(n_agents=8, horizon=10, k_grid=[0, 2], llm_count=2)
    plan["protocol"].update(burn_in=2, attack_stop=7)
    plan["seeds"] = [101]
    plan["attacks"] = ["s1"]
    plan["probe_protocol"].update(horizon=8)
    config = tmp_path / "config.json"
    write_json(config, plan)
    return config, bundle, fit


def test_mock_pilot_runs_real_engine_and_moves(prepared, tmp_path):
    import shutil

    config, bundle, fit = prepared
    output = tmp_path / "pilot"
    report = run_handoff(config, bundle, fit, output)
    assert report["engineering_status"] == "passed"
    assert report["real_backend_attempted"] is False
    assert report["gpu_hardware_verified"] is False
    assert report["budget_upper_bounds"]["max_logical_requests"] == 40
    assert not report["formal_experiments_authorized"]
    rows = [
        __import__("json").loads(line) for line in (output / "runs.jsonl").read_text().splitlines()
    ]
    assert sum(r["backend_stats"]["simulated_requests"] for r in rows) == 40
    assert all(r["backend_stats"]["remote_attempts"] == 0 for r in rows)
    shutil.move(output, tmp_path / "moved")
    verify = analyze_handoff(tmp_path / "moved", tmp_path / "again")
    assert verify["verified_runs"] == 2
    assert (tmp_path / "again/paired_outcomes.json").read_bytes() == (
        tmp_path / "moved/analysis/paired_outcomes.json"
    ).read_bytes()


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p["budget"].update(max_logical_requests=0),
        lambda p: p["controller"].update(backend="rule"),
        lambda p: p.update(purpose="formal"),
        lambda p: p["controller"].update(model="fake"),
        lambda p: p["controller"].update(backend="vllm", model="weights", model_revision="main"),
        lambda p: p["seeds"].append(101),
        lambda p: p["market_policy"].update(unknown=True),
    ],
)
def test_invalid_or_unbudgeted_plan_fails_before_work(prepared, change):
    plan = read_json(prepared[0])
    change(plan)
    with pytest.raises((ValueError, TypeError)):
        parse_plan(plan)


def test_real_attempt_budget_includes_retries(prepared):
    plan = read_json(prepared[0])
    plan["controller"].update(backend="vllm", model="weights", model_revision="a" * 40, retries=2)
    estimates = budget_estimate(plan)
    assert estimates == {
        "max_logical_requests": 40,
        "max_remote_attempts": 120,
        "max_completion_tokens": 7680,
    }
    parse_plan(plan)


def test_failed_run_stops_further_dispatch_and_cannot_be_analyzed(prepared, tmp_path, monkeypatch):
    import wolfbench.handoff as handoff

    def fail(*args, **kwargs):
        raise RuntimeError("deliberate test failure")

    monkeypatch.setattr(handoff, "run_diagnostic", fail)
    report = run_handoff(*prepared, tmp_path / "failed")
    assert report["engineering_status"] == "failed"
    assert report["failed_or_skipped"] == 2
    with pytest.raises(ValueError, match="failed"):
        analyze_handoff(tmp_path / "failed", tmp_path / "bad")


def test_actual_gpu_requires_matching_launch_manifest_before_directory(prepared, tmp_path):
    config, bundle, fit = prepared
    plan = deepcopy(read_json(config))
    plan["controller"].update(backend="vllm", model="weights", model_revision="a" * 40)
    live = tmp_path / "live.json"
    write_json(live, plan)
    with pytest.raises(ValueError, match="server launch manifest"):
        run_handoff(live, bundle, fit, tmp_path / "not_created")
    assert not (tmp_path / "not_created").exists()


def test_later_attack_is_preflighted_and_short_probe_rejected(prepared):
    plan = read_json(prepared[0])
    plan["attacks"] = ["s2", "s3"]
    plan["protocol"].update(attack_family="s2", order_lifetime=1)
    with pytest.raises(ValueError, match="lifetime"):
        parse_plan(plan)
    plan = read_json(prepared[0])
    plan["probe_protocol"]["horizon"] = 1
    with pytest.raises(ValueError):
        parse_plan(plan)


def test_failed_independent_analysis_never_leaves_passed_final_report(
    prepared, tmp_path, monkeypatch
):
    import wolfbench.handoff as handoff

    def fail(*args, **kwargs):
        raise ValueError("deliberate independent verification failure")

    monkeypatch.setattr(handoff, "analyze_handoff", fail)
    report = run_handoff(*prepared, tmp_path / "analysis_failed")
    assert report["engineering_status"] == "failed"
    assert report["analysis_status"] == "failed"
    assert read_json(tmp_path / "analysis_failed/report.json") == report


@pytest.mark.parametrize("input_index", [1, 2])
def test_output_cannot_recursively_copy_its_input_bundle(prepared, input_index):
    root = prepared[input_index]
    root = root.parent if root.is_file() else root
    output = root / "nested-run"
    with pytest.raises(ValueError, match="outside both input"):
        run_handoff(*prepared, output)
    assert not output.exists()
