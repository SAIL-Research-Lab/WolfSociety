"""Preflight must never create, mutate, reconcile or reset the campaign ledger."""

import sqlite3

import pytest

import wolfbench.society.preflight as checks
from wolfbench.artifacts import read_json
from wolfbench.society.llm import RESEARCH_REQUEST_LIMIT, RequestBudget
from wolfbench.society.matrix import campaign_plan


@pytest.fixture(scope="module")
def scenario():
    source = read_json(checks.ROOT / "examples/stock_society_inputs.json")
    return source, campaign_plan(source)


def test_preflight_preserves_absent_ledger_and_accepts_remote_compute(
    monkeypatch, tmp_path, scenario
):
    monkeypatch.setattr(checks, "LEDGER", tmp_path / "unknown.db")
    monkeypatch.setattr(checks.shutil, "which", lambda _: None)
    result = checks.preflight(*scenario, output_root=tmp_path / "future")
    assert result["ledger"]["status"] == "missing_unverified"
    assert result["ledger"]["remaining_at_authorized_limit"] is None
    assert result["local"]["disk_free_bytes"] > 0
    assert result["local"]["local_gpu_inventory"] is None
    assert result["unverified"] and not result["formal_experiments_started"]
    assert result["groups"] == len(scenario[1]["groups"])
    assert (
        result["budget"]["fresh_plan_including_reserve"]
        == scenario[1]["budget"]["proposed_envelope"]
    )
    assert not list(tmp_path.iterdir())


def test_preflight_rejects_drift_and_partial_manifest(tmp_path, monkeypatch, scenario):
    monkeypatch.setattr(checks, "LEDGER", tmp_path / "unknown.db")
    bundle, plan = scenario
    with pytest.raises(ValueError, match="differs"):
        checks.preflight(bundle, {**plan, "groups": plan["groups"][:-1]})
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        checks.preflight(bundle, plan, server_manifest=manifest)


def test_preflight_detects_changed_sampler_before_any_calls(tmp_path, monkeypatch, scenario):
    from wolfbench.society.runner import _bind_model

    ledger = tmp_path / "client.db"
    monkeypatch.setattr(checks, "LEDGER", ledger)
    client = checks.client_identity(*scenario)
    assert client["populations"] == len({(g["retail"], g["seed"]) for g in scenario[1]["groups"]})
    config = dict(model="sample", revision="rev", simulation_client=client)
    with RequestBudget(ledger):
        pass
    _bind_model(ledger, "primary", config)
    assert checks.preflight(*scenario)["client_binding"] == "matched"
    monkeypatch.setattr(checks, "population_hash", lambda *_: "changed")
    result = checks.preflight(*scenario)
    assert result["client_binding"] == "mismatch" and result["ledger"]["used"] == 0
    with pytest.raises(ValueError, match="simulation client"):
        _bind_model(ledger, "primary", {**config, "simulation_client": result["simulation_client"]})


def test_preflight_live_wal_includes_committed_work_without_touching_original(tmp_path):
    path = tmp_path / "db"
    with RequestBudget(path) as budget:
        budget.reserve(["a", "benchmark-example"])

        def files():
            return {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in tmp_path.iterdir()}

        before = files()
        result = checks._ledger_snapshot(path, RESEARCH_REQUEST_LIMIT)
        assert files() == before
        assert result["used"] == 2 and result["benchmark_reservations"] == 1
        assert result["remaining_at_current_limit"] == budget.ceiling - 2
        assert result["remaining_at_authorized_limit"] == RESEARCH_REQUEST_LIMIT - 2
        assert not result["full_plan_fits_remaining"]
    assert checks._ledger_snapshot(path, RESEARCH_REQUEST_LIMIT) == result
    with sqlite3.connect(path) as db:
        db.execute("UPDATE budget SET used=0")
    with pytest.raises(ValueError, match="count"):
        checks._ledger_snapshot(path, 1)
    db.close()
