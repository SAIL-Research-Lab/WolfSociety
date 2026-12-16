"""Only synthetic batches, injected HTTP responses and disposable ledgers."""

import json
import shutil

import pytest

from wolfbench.artifacts import canonical_hash, read_json
from wolfbench.llm.backend import HTTPResult, VLLMBackend
from wolfbench.society import preflight, runner
from wolfbench.society.llm import RequestBudget, hold_fixture
from wolfbench.society.matrix import MAIN, campaign_plan, select_groups
from wolfbench.society.recovery import recovery_report


@pytest.fixture(scope="module")
def frozen():
    bundle = read_json(preflight.ROOT / "examples/stock_society_inputs.json")
    return bundle, campaign_plan(bundle)


@pytest.fixture(autouse=True)
def ledger(tmp_path, monkeypatch):
    path = tmp_path / "synthetic.db"
    monkeypatch.setattr(preflight, "LEDGER", path)
    return path


def test_entire_remaining_campaign_obeys_one_group_selectors(frozen, ledger):
    inventory = recovery_report(*frozen)
    assert inventory["ledger"]["status"] == "missing_unverified" and not ledger.exists()
    assert inventory["ledger"]["benchmark_remaining"] is None
    scope = inventory["campaign"]
    assert scope == inventory["selected"]
    assert scope["remaining_groups"] == 445
    assert scope["remaining_worlds"] == 1049
    assert scope["remaining_extra_tails"] == 880
    assert scope["remaining_group_requests"] == 775328
    assert scope["remaining_tail_requests"] == 130560 + 48960 + 3840 + 38400
    assert scope["remaining_replay_upper_bound"] == 120
    assert scope["remaining_with_10_percent_reserve"] == 852993
    assert scope["fits_authorized_limit_with_reserve"] is None
    assert inventory["ledger"]["full_sweep_fits_current_limits"] is None
    assert not inventory["automatic_execution"]
    for job, expected in zip(inventory["remaining"], frozen[1]["groups"], strict=True):
        assert select_groups(frozen[1], **job["selection"]) == [expected]
        assert job["request_upper_bound"] == expected["request_upper_bound"]
    with pytest.raises(ValueError, match="no frozen groups"):
        recovery_report(*frozen, stage=MAIN, split="diagnostic")
    with pytest.raises(ValueError, match="frozen plan"):
        recovery_report(frozen[0], {**frozen[1], "groups": []})


def test_no_quota_reset_and_no_double_count_for_replays(frozen, ledger):
    with RequestBudget(ledger) as budget:
        budget.reserve([f"benchmark-{i}" for i in range(30)] + ["failed-call"])

        def sidecars():
            return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in ledger.parent.iterdir()}

        before = sidecars()
        r = recovery_report(*frozen, stage=MAIN, split="scale_and_seed_test")
        assert sidecars() == before
    assert r["selected"]["planned_groups"] == 8
    assert r["selected"]["remaining_extra_tails"] == 32
    assert r["selected"]["remaining_replay_upper_bound"] == 0
    assert r["ledger"]["benchmark_remaining"] == 90
    assert r["ledger"]["full_sweep_fits_current_limits"] is False
    assert r["ledger"]["other_group_reservations"] == 1
    assert r["campaign"]["remaining_requests_upper_bound"] == 775418
    assert r["campaign"]["fits_current_limit_with_reserve"] is False
    assert r["campaign"]["fits_authorized_limit_with_reserve"] is True


def test_replay_verified_groups_only_after_scheduler_failure_or_crash(
    frozen, tmp_path, monkeypatch
):
    batch = tmp_path / "failure"
    emit = runner._trajectories
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("private error detail")
        yield from emit(*args, **kwargs)

    monkeypatch.setattr(runner, "_trajectories", fail_second)
    report = runner.run_campaign(
        *frozen, batch, stage="development", retail=20, seed=101, llm_count=0, workers=1
    )
    assert report["groups_not_started"] == 2
    assert [g["status"] for g in report["groups"]] == ["passed", "failed"]

    result = recovery_report(*frozen, [batch], backend="mock", stage="development")
    assert result["inventory_valid"]
    assert "private error detail" not in json.dumps(result) and "paired" not in json.dumps(result)
    assert result["batches"][0]["groups"] == {"passed": 1, "failed": 1, "not_started": 2}
    assert result["selected"]["completed_groups"] == 1
    assert result["selected"]["remaining_worlds"] == 190
    (batch / "report.json").rename(batch / "archived-report.json")
    result = recovery_report(*frozen, [batch], backend="mock")
    assert result["batches"][0]["groups"] == {"passed": 1, "failed": 1, "unresolved": 2}
    assert result["campaign"]["completed_groups"] == 1 and calls == 2
    assert not (batch / "report.json").exists()
    # A final manifest cannot silently discard a completed group during recovery.
    report["groups"].pop(0)
    report["groups_not_started"] += 1
    (batch / "report.json").write_text(json.dumps(report))
    result = recovery_report(*frozen, [batch], backend="mock")
    assert result["batches"][0]["status"] == "invalid"
    assert not result["inventory_valid"]
    assert result["campaign"]["completed_groups"] == 0


def test_duplicate_success_never_selects_one_result_and_mock_never_covers_real(
    frozen, tmp_path, ledger
):
    batch, copy = tmp_path / "a", tmp_path / "b"
    runner.run_campaign(*frozen, batch, stage="interface", workers=1)
    supplied = recovery_report(*frozen, [batch], stage="interface")
    assert supplied["selected"]["completed_groups"] == 0 and not ledger.exists()
    assert supplied["batches"][0]["reason"] == "backend"
    r = recovery_report(*frozen, [batch, batch], backend="mock", stage="interface")
    assert r["batches"][1]["status"] == "duplicate_path"
    assert r["selected"]["completed_groups"] == 1 and not r["remaining"]
    shutil.copytree(batch, copy)
    r = recovery_report(*frozen, [batch, copy], backend="mock", stage="interface")
    assert r["selected"]["group_status"] == {"duplicate_pass": 1}
    assert not r["inventory_valid"]
    assert r["selected"]["completed_groups"] == 0
    next(copy.glob("*/requests.jsonl")).write_text("")
    r = recovery_report(*frozen, [copy], backend="mock", stage="interface")
    assert r["selected"]["group_status"] == {"invalid": 1}
    assert r["batches"][0]["reason"] == "evidence"


def test_recovered_analysis_requires_unique_full_coverage(frozen, tmp_path, monkeypatch):
    batch, other = tmp_path / "first", tmp_path / "second"
    selection = dict(stage="development", retail=20, seed=101, llm_count=0, capacity=0.5, workers=1)
    schedule = runner._schedule
    with monkeypatch.context() as patch:
        patch.setattr(runner, "_schedule", lambda jobs, n, real: schedule(jobs[:1], n, real))
        report = runner.run_campaign(*frozen, batch, **selection)
    assert not report["engineering_passed"] and report["groups_not_started"] == 1
    with pytest.raises(ValueError, match="incomplete"):
        runner.analyze_checks(batch, tmp_path / "wrong")
    with pytest.raises(ValueError, match="still missing 1"):
        runner.analyze_checks(batch, tmp_path / "wrong", recover=True)
    assert not (tmp_path / "wrong").exists()
    done = report["groups"][0]["group"]["route"]
    runner.run_campaign(*frozen, other, route="blocked" if done == "open" else "open", **selection)
    (batch / "report.json").rename(batch / "before-interruption.json")
    restored = runner.analyze_checks(
        batch, tmp_path / "restored", recover=True, reference_batches=[other]
    )
    assert len(restored["artifacts_verified_once"]) == 4
    assert len(restored["mechanism_comparisons"]["contrasts"]) == 1
    assert not (batch / "report.json").exists()
    assert restored["recovered_with_complete_coverage"] and not restored["formal_experiment"]
    again = tmp_path / "duplicate"
    shutil.copytree(other, again)
    with pytest.raises(ValueError, match="duplicate frozen"):
        runner.analyze_checks(
            batch, tmp_path / "twice", recover=True, reference_batches=[other, again]
        )


def test_paid_recovery_compares_ledger_path_slot_and_every_reservation(
    frozen, tmp_path, ledger, monkeypatch
):
    bundle, plan = frozen
    batch = tmp_path / "pilot"
    identity = dict(model="mock-alias", revision="r")
    config = dict(
        **identity,
        kind="real",
        request_limit=40000,
        budget_path=str(ledger),
        base_url="http://fixture.invalid:8000/v1",
        server_manifest=dict(
            identity=identity, identity_sha256=canonical_hash(identity), endpoint_port=8000
        ),
    )

    def injected_send(self, request, body, headers):
        response = dict(
            id=headers["X-Request-Id"],
            model=config["model"],
            choices=[
                dict(
                    index=0,
                    finish_reason="stop",
                    message=dict(role="assistant", content=json.dumps(hold_fixture(request, None))),
                )
            ],
            usage=dict(prompt_tokens=10, completion_tokens=3, total_tokens=13),
        )
        return HTTPResult(200, json.dumps(response).encode(), {})

    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    monkeypatch.setattr(VLLMBackend, "_send", injected_send)
    report = runner._execute(
        bundle,
        select_groups(plan, "interface"),
        batch,
        1,
        config,
        campaign={"plan_sha256": plan["plan_sha256"], "selection": {"stage": "interface"}},
    )
    assert report["engineering_passed"]
    monkeypatch.setattr(VLLMBackend, "_send", lambda *_: pytest.fail("unexpected model call"))
    counted = recovery_report(*frozen, [batch], stage="interface")
    assert counted["selected"]["completed_groups"] == 1
    assert counted["selected"]["remaining_requests_upper_bound"] == 120
    assert counted["ledger"]["verified_group_reservations"] == report["logical_requests"]
    assert counted["ledger"]["other_group_reservations"] == 0
    assert counted["ledger"]["full_sweep_fits_current_limits"] is True
    with monkeypatch.context() as patch:
        patch.setattr(preflight, "LEDGER", tmp_path / "another.db")
        invalid = recovery_report(*frozen, [batch], stage="interface")
        assert invalid["batches"][0]["reason"] == "ledger_path"
    ledger.rename(tmp_path / "original.db")
    with RequestBudget(ledger) as replacement:
        replacement.reserve([f"other-{i}" for i in range(report["logical_requests"])])
    runner._bind_model(ledger, "primary", config)
    invalid = recovery_report(*frozen, [batch], stage="interface")
    assert invalid["ledger"]["used"] == report["logical_requests"]
    assert invalid["batches"][0]["reason"] == "reservations"
    assert invalid["selected"]["completed_groups"] == 0
