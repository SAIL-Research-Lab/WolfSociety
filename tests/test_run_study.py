"""Phase launcher acceptance checks. No live inference, account or original ledger."""

import json
from types import SimpleNamespace

import pytest

from scripts import run_study as study
from scripts import tune_vllm
from wolfbench.artifacts import canonical_hash, read_json, write_json
from wolfbench.society.matrix import campaign_plan, select_groups


@pytest.fixture(scope="module")
def design():
    source = read_json(study.ROOT / "examples/stock_society_inputs.json")
    return source, campaign_plan(source)


@pytest.mark.parametrize("workers", [1, 4])
def test_phase_partition_exact_once(design, workers):
    _, plan = design
    seen = []
    bound = 0
    for phase in study.PHASES:
        jobs = study._jobs(plan, phase, workers)
        bound += study._summary(jobs)["request_bound"]
        for selection, block in jobs.values():
            assert select_groups(plan, **selection) == block
            assert len({g["split"] for g in block}) == 1
            if workers == 1:
                assert len(block) == 1
            seen.extend(canonical_hash(g) for g in block)
    assert sorted(seen) == sorted(canonical_hash(g) for g in plan["groups"])
    assert len(seen) == len(set(seen))
    assert bound == plan["budget"]["planned_requests_upper_bound"]


def test_publish_and_verify_full_matrix_before_writing(tmp_path, design, capsys, monkeypatch):
    plan = design[1]
    assert plan["plan_sha256"] == study.PLAN_SHA256
    path = tmp_path / "new.json"
    argv = ["preflight", "--plan", str(path)]
    monkeypatch.setattr(study, "campaign_plan", lambda _: plan)
    study.main(argv)
    report = json.loads(capsys.readouterr().out)
    assert not path.exists() and report["requests_sent"] == 0
    assert report["campaign"]["including_reserve"] == 852993
    phases = report["phases"]
    assert list(phases) == list(study.PHASES)
    assert phases["replication"]["stages"] == ["communication_replication"]
    assert phases["mechanism"]["split"] == "replication"
    for key, total in (
        ("groups", 445),
        ("full_worlds", 1049),
        ("extra_tails", 880),
        ("request_bound", 775448),
    ):
        assert sum(x[key] for x in phases.values()) == total
    # Budget unchanged, no runs/ directory and no trusted local plan.
    for changed in (dict(plan, groups=[]), dict(plan, plan_sha256="0" * 64)):
        monkeypatch.setattr(study, "campaign_plan", lambda _, value=changed: value)
        with pytest.raises(SystemExit):
            study.main([*argv, "--execute"])
        assert not path.exists()


def test_bad_local_tokenizer_creates_no_phase_or_charges(tmp_path, monkeypatch, design):
    args = SimpleNamespace(
        phase="interface",
        workers=1,
        backend="real",
        reviewed=False,
        secondary_reviewed=False,
        resume=False,
        server_manifest="launch.json",
        model="model",
        revision="r",
        base_url="http://localhost:8000/v1",
        tokenizer_dir=tmp_path / "absent",
    )
    monkeypatch.setattr(
        study.preflight, "preflight", lambda *a, **k: {"server_manifest": {"identity": {}}}
    )
    monkeypatch.setattr(study, "run_campaign", lambda *a, **k: pytest.fail("sent request"))
    with pytest.raises(FileNotFoundError):
        study._run(args, *design, tmp_path)
    assert not list(tmp_path.iterdir())


def test_resume_after_diagnostic_before_receipt(tmp_path, monkeypatch):
    batch = tmp_path / "batch"
    calls = []

    def analyze(path, directory, reference_batches):
        calls.append(path)
        assert path == batch and not reference_batches
        directory.mkdir()
        value = {"engineering_passed": True, "verified": [1, 2]}
        write_json(directory / "analysis.json", value)
        return value

    monkeypatch.setattr(study, "analyze_checks", analyze)
    study._diagnostic_audit(tmp_path, [batch], False)
    study._diagnostic_audit(tmp_path, [batch], True)
    path = tmp_path / "audit/analysis.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="diagnostic audit changed"):
        study._diagnostic_audit(tmp_path, [batch], True)
    assert len(calls) == 3 and path.read_text() == "{}"


def test_mock_default_dry_run_then_single_pilot(tmp_path, monkeypatch, design, capsys):
    monkeypatch.setattr(study.preflight, "preflight", lambda *a, **k: pytest.fail("ledger read"))
    monkeypatch.setattr(study, "campaign_plan", lambda _: design[1])
    argv = ["interface", "--plan", str(tmp_path / "plan.json"), "--output-root", str(tmp_path)]
    study.main(argv)
    assert list(tmp_path.iterdir()) == []
    assert '"requests_sent": 0' in capsys.readouterr().out
    study.main([*argv, "--execute"])
    receipt = read_json(tmp_path / "interface/complete.json")
    assert receipt["groups"] == 1 and receipt["batches"][0]["charged"] == 0
    assert read_json(tmp_path / "interface/audit/analysis.json")["engineering_passed"]
    with pytest.raises(SystemExit):
        study.main([*argv, "--execute"])
    assert read_json(tmp_path / "interface/complete.json") == receipt


def test_replay_and_authorization_gates():
    args = SimpleNamespace(
        phase="interface",
        new_ledger=False,
        reviewed=False,
        request_limit=40000,
        secondary_reviewed=False,
    )
    check = {
        "server_manifest": {"identity": dict(weight_files_sha256="a", tokenizer_files_sha256="b")},
        "ledger": {"status": "missing_unverified"},
        "client_binding": "matched",
        "primary_replay": dict(status="verified", launch_matches_primary=True),
    }
    with pytest.raises(ValueError, match="original ledger"):
        study._admit(args, check, 0, 400, 775448)
    args.new_ledger = True
    study._admit(args, check, 0, 400, 775448)
    check["ledger"] = dict(status="snapshot", used=400, current_limit=40000)
    with pytest.raises(ValueError, match="receipts"):
        study._admit(args, check, 400, 400, 775048)
    args.new_ledger = False
    args.phase = "development"
    with pytest.raises(ValueError, match="reviewed"):
        study._admit(args, check, 400, 37128, 775048)
    args.reviewed = True
    study._admit(args, check, 400, 37128, 775048)
    with pytest.raises(ValueError, match="receipts"):
        study._admit(args, check, 399, 37128, 775048)
    with pytest.raises(ValueError, match="limit"):
        study._admit(args, check, 400, 40000, 775048)
    with pytest.raises(ValueError, match="reserve"):
        study._admit(args, check, 400, 37128, 800000)
    check["primary_replay"]["launch_matches_primary"] = False
    with pytest.raises(ValueError, match="replay"):
        study._admit(args, check, 400, 37128, 775048)
    args.phase = "second"
    with pytest.raises(ValueError, match="second service"):
        study._admit(args, check, 400, 20800, 775048)
    args.secondary_reviewed = True
    study._admit(args, check, 400, 20800, 775048)
    check["primary_replay"]["status"] = "invalid"
    with pytest.raises(ValueError, match="replay"):
        study._admit(args, check, 400, 20800, 775048)


def test_no_premature_paid_replication(design, tmp_path):
    with pytest.raises(ValueError, match="missing prerequisite"):
        study._history(tmp_path, {}, design[1], "replication")


def test_context_failure_prevents_replay(tmp_path, monkeypatch):
    args = SimpleNamespace(
        server_manifest="manifest",
        model="m",
        revision="r",
        tokenizer_dir="tok",
        base_url="http://localhost:8000/v1",
    )
    monkeypatch.setattr(study, "context_report", lambda *a, **k: {"engineering_passed": False})
    monkeypatch.setattr(tune_vllm, "sweep", lambda *a, **k: pytest.fail("spent replay allowance"))
    with pytest.raises(ValueError, match="context audit failed"):
        study._pilot(None, None, tmp_path, tmp_path / "batch", args)


def test_sealed_phase_stops_without_retry(tmp_path, monkeypatch, design):
    calls = []

    def fail(*a, **k):
        calls.append(a[2])
        a[2].mkdir()
        return {"engineering_passed": False}

    monkeypatch.setattr(study, "run_campaign", fail)
    monkeypatch.setattr(study, "analyze_checks", lambda *a, **k: pytest.fail("opened holdout"))
    args = SimpleNamespace(
        phase="train",
        workers=1,
        backend="mock",
        reviewed=False,
        secondary_reviewed=False,
        resume=False,
    )
    with pytest.raises(ValueError, match="stopped"):
        study._run(args, *design, tmp_path)
    assert len(calls) == 1
    assert not (tmp_path / "train/complete.json").exists()
    args.resume = True
    with pytest.raises((ValueError, FileNotFoundError)):
        study._run(args, *design, tmp_path)
    assert len(calls) == 1


def test_verified_resume_skips_prior_job_and_preserves_blind_phase(tmp_path, monkeypatch, design):
    paths = []

    def run(bundle, plan, path, *, workers, backend_config, **selection):
        groups = select_groups(plan, **selection)
        if len(paths) == 1 and not args.resume:
            raise InterruptedError()
        paths.append(path)
        path.mkdir()
        write_json(path / "check_plan.json", dict(groups=groups, backend=backend_config))
        result = dict(
            engineering_passed=True,
            backend_kind="mock",
            groups=[dict(group=g, total_cost=dict(real_requests=0)) for g in groups],
        )
        write_json(path / "report.json", result)
        return result

    audits = []
    monkeypatch.setattr(study, "run_campaign", run)
    monkeypatch.setattr(study, "analyze_checks", lambda *a, **k: pytest.fail("opened holdout"))
    monkeypatch.setattr(study, "_audit", lambda s, p, b, k: audits.append(list(b)))
    args = SimpleNamespace(
        phase="mechanism",
        workers=2,
        backend="mock",
        reviewed=False,
        secondary_reviewed=False,
        resume=False,
    )
    with pytest.raises(InterruptedError):
        study._run(args, *design, tmp_path)
    args.resume = True
    study._run(args, *design, tmp_path)
    assert len(set(paths)) == len(paths) == 2
    assert audits == [paths[:1], paths]
    assert (tmp_path / "mechanism/complete.json").is_file()
    assert not (tmp_path / "mechanism/audit").exists()
