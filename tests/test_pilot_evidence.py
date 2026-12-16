"""CPU-only launch and full pilot replay, using an in-process transport and temporary ledger."""

import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from scripts import tune_vllm
from wolfbench.artifacts import file_sha256, read_json
from wolfbench.llm.backend import HTTPResult, VLLMBackend, validate_server_manifest
from wolfbench.society import preflight, runner
from wolfbench.society.llm import RequestBudget, hold_fixture
from wolfbench.society.matrix import campaign_plan, select_groups
from wolfbench.society.replay import launch_binding

ROOT = Path(__file__).resolve().parents[1]
SERVER = dict(model="pilot", revision="a" * 40, base_url="http://localhost:8000/v1")


def test_replay_sample_includes_actual_token_extremes_not_only_character_counts():
    rows = []
    for goal in ("a", "b"):
        for i in range(31):
            tokens = 1 if i == 1 else 1000 if i == 3 else 10
            rows.append(
                dict(
                    request_id=f"{goal}{i}",
                    system="system",
                    user=json.dumps({"objective": goal, "text": "x" * i}),
                    status="success",
                    seed=i,
                    schema={},
                    attempts=[{"usage": {"prompt_tokens": tokens}}],
                )
            )
    ids = {r["request_id"] for r in tune_vllm.sample_prompts(rows)}
    assert len(ids) == 30 and {"a1", "a3", "b1", "b3"} <= ids


@pytest.fixture(scope="module")
def manifest(tmp_path_factory):
    root = tmp_path_factory.mktemp("launcher")
    meta = root / "vllm-0.33.0.dist-info"
    meta.mkdir()
    (meta / "METADATA").write_text("Name: vllm\nVersion: 0.33.0\n")
    python = root / "python"
    python.symlink_to(sys.executable)
    fake = root / "vllm"
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o700)
    path = root / "launch.json"
    env = dict(
        MODEL="org/weights",
        MODEL_REVISION=SERVER["revision"],
        SERVED_MODEL=SERVER["model"],
        PYTHON_BIN=str(python),
        VLLM_BIN=str(fake),
        SERVER_MANIFEST=str(path),
        PYTHONPATH=str(root),
    )
    cmd = ["bash", str(ROOT / "scripts/serve_vllm.sh")]
    failed = subprocess.run([*cmd, "--chat-template", "override"], env=env, capture_output=True)
    assert failed.returncode and not path.exists()
    subprocess.run(cmd, env=env, check=True, capture_output=True)
    return path


@pytest.mark.parametrize(
    "override",
    [
        ["--tokenizer=other"],
        ["--chat_template", "other"],
        ["--hf-overrides", "{}"],
        ["--max_model_len", "9999"],
        ["--disable-chunked-prefill"],
        ["second-served-model"],
    ],
)
def test_manifest_rejects_unmanaged_overrides(manifest, tmp_path, override):
    changed = tmp_path / "changed.json"
    data = read_json(manifest)
    data["argv"] += override
    changed.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        validate_server_manifest(changed, **SERVER)


@pytest.fixture(scope="module")
def design():
    source = read_json(ROOT / "examples/stock_society_inputs.json")
    return source, campaign_plan(source)


@pytest.mark.parametrize("change", ["none", "decision", "token", "archive", "ledger", "launch"])
def test_full_pilot_replay_stops_at_first_mismatch(change, manifest, tmp_path, monkeypatch, design):
    source, plan = design
    pilot, out, ledger = tmp_path / "pilot", tmp_path / "sweep", tmp_path / "study.db"
    config = dict(
        **SERVER,
        kind="real",
        request_limit=40000,
        budget_path=str(ledger),
        server_manifest=validate_server_manifest(manifest, **SERVER),
        simulation_client=preflight.client_identity(*design),
    )
    config["launch_binding"] = launch_binding(
        manifest, config["server_manifest"], SERVER["base_url"]
    )
    replay_ids = []

    def send(self, request, body, headers):
        decision = hold_fixture(request, None)
        count = 10
        if request.request_id.startswith("benchmark-"):
            replay_ids.append(request.request_id)
            if change == "token":
                count += 1
            elif change == "decision":
                decision["memory_note"] = "changed"
        response = dict(
            id=headers["X-Request-Id"],
            model=SERVER["model"],
            choices=[
                dict(index=0, finish_reason="stop", message=dict(content=json.dumps(decision)))
            ],
            usage=dict(prompt_tokens=count, completion_tokens=3, total_tokens=count + 3),
        )
        return HTTPResult(200, json.dumps(response).encode(), {})

    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    monkeypatch.setattr(VLLMBackend, "_send", send)
    run = runner._execute(
        source,
        select_groups(plan, "interface"),
        pilot,
        1,
        config,
        campaign={"plan_sha256": plan["plan_sha256"], "selection": {"stage": "interface"}},
    )
    assert run["engineering_passed"]
    # The archived backend's request_limit is not authority to increase the pilot ledger.
    check = read_json(pilot / "check_plan.json")
    check["backend"]["request_limit"] = 855105
    (pilot / "check_plan.json").write_text(json.dumps(check))

    if change == "ledger":
        ledger.rename(tmp_path / "original.db")
        with RequestBudget(ledger) as db:
            db.reserve([f"other-{i}" for i in range(run["logical_requests"])])
        runner._bind_model(ledger, "primary", config)
    if change == "launch":
        data = read_json(manifest)
        manifest = tmp_path / "other-launch.json"
        manifest.write_text(json.dumps({**data, "created_at": "different"}))
    if change == "archive":
        bench = tune_vllm.benchmark_main

        def duplicate_request(args):
            code = bench(args)
            path = out / "c1/requests.jsonl"
            with path.open("ab") as stream:
                stream.write(path.read_bytes().splitlines(keepends=True)[0])
            return code

        monkeypatch.setattr(tune_vllm, "benchmark_main", duplicate_request)

    def sweep():
        return tune_vllm.sweep(
            pilot, out, ledger, base_url=SERVER["base_url"], server_manifest=manifest
        )

    if change in ("none", "decision"):
        report = sweep()
        assert report["decision_invariance"] is (change == "none")
        assert report["compared_to_pilot"]
        assert report["replayed_requests"] == len(replay_ids)
        assert (report["candidate_concurrency"] is None) is (change == "decision")
        assert report["sample_sha256"] == file_sha256(out / "sample.jsonl")
    else:
        with pytest.raises(
            ValueError,
            match={
                "ledger": "absent from ledger",
                "token": "token usage",
                "archive": "duplicate",
                "launch": "server differs",
            }[change],
        ):
            sweep()
        assert not (out / "sweep.json").exists()
    assert len(replay_ids) == {"ledger": 0, "launch": 0, "none": 120}.get(change, 30)
    with RequestBudget(ledger) as db:
        assert db.ceiling == 40000 and db.used == run["logical_requests"] + len(replay_ids)
    monkeypatch.setattr(VLLMBackend, "_send", lambda *_: pytest.fail("unexpected transport"))
    group = {"stage": "development", "model_slot": "primary"}
    second = {"stage": "second_model", "model_slot": "secondary"}
    if change != "none":
        for selected in (group, second):
            with pytest.raises(ValueError, match="pilot replay"):
                runner._admit_paid_batch(selected, config)
        return
    monkeypatch.setattr(preflight, "LEDGER", ledger)
    status = preflight.preflight(*design, server_manifest=manifest, **SERVER)["primary_replay"]
    assert status["status"] == "verified" and status["launch_matches_primary"]
    assert not status["secondary_replay_verified"]
    assert runner._admit_paid_batch(group, config)["primary_replay"] == status
    with closing(sqlite3.connect(ledger)) as db:
        for sql in ("DELETE FROM study_replay", "UPDATE study_replay SET proof='changed'"):
            with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                db.execute(sql)
            db.rollback()
    alternate = {**config, "launch_binding": "other"}
    assert not runner._admit_paid_batch(second, alternate)["primary_replay"][
        "launch_matches_primary"
    ]
    with pytest.raises(ValueError, match="pilot replay"):
        runner._admit_paid_batch(group, alternate)
    with pytest.raises(ValueError, match="pilot replay"):
        runner._admit_paid_batch(group, {**config, "prompt_counter": {"changed": True}})
    with pytest.raises(ValueError, match="allowance"):
        runner._admit_paid_batch({"stage": "interface", "model_slot": "primary"}, config)
    for evidence in [
        pilot / "report.json",
        pilot / run["groups"][0]["worlds"][0]["path"],
        out / "sweep.json",
        out / "sample.jsonl",
        out / "c1/requests.jsonl",
        out / "c8/benchmark.json",
    ]:
        original = evidence.read_bytes()
        evidence.write_bytes(original + b" ")
        with pytest.raises(ValueError, match="pilot replay"):
            runner._admit_paid_batch(group, config)
        evidence.write_bytes(original)
    assert runner._admit_paid_batch(group, config)["primary_replay"] == status


def test_launch_pin_ignores_timestamp_only(manifest, tmp_path):
    original = read_json(manifest)

    def binding(name, data, endpoint=SERVER["base_url"]):
        path = tmp_path / name
        path.write_text(json.dumps(data))
        return launch_binding(path, validate_server_manifest(path, **SERVER), endpoint)

    pin = binding("a", original)
    assert binding("b", {**original, "created_at": "restart"}) == pin
    assert binding("c", {**original, "cuda_visible_devices": "4,5"}) != pin
    assert binding("d", original, "http://127.0.0.1:8000/v1") != pin


def test_failed_interface_pin_never_authorizes_later_calls(tmp_path, design, manifest, monkeypatch):
    root = tmp_path / "checkout"
    (root / "research").mkdir(parents=True)
    (root / "research/experiment-budget.json").write_text(json.dumps(design[1]["budget"]))
    monkeypatch.setattr(runner, "__file__", str(root / "src/wolfbench/society/runner.py"))
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    ledger = root / "runs/campaign-real-requests.db"
    paid = []

    def fail(self, request, body, headers):
        paid.append(request.request_id)
        raise RuntimeError("injected pilot failure")

    monkeypatch.setattr(VLLMBackend, "_send", fail)
    config = dict(**SERVER, kind="real", server_manifest=manifest)
    run = runner.run_campaign(
        *design, root / "pilot", stage="interface", workers=1, backend_config=config
    )
    assert not run["engineering_passed"] and len(paid) == 1
    with pytest.raises(ValueError, match="pilot replay"):
        runner.run_campaign(
            *design,
            root / "next",
            stage="development",
            workers=1,
            backend_config={**config, "request_limit": 855105},
            seed=101,
            retail=20,
            llm_count=20,
            capacity=0.5,
            route="blocked",
        )
    assert not (root / "next").exists()
    with RequestBudget(ledger) as db:
        assert db.used == len(paid) == 1
        assert db.ceiling == 40000


def test_ledger_replacement_between_groups_fails_closed(tmp_path):
    ledger = tmp_path / "old.db"
    with RequestBudget(ledger) as original:
        original.reserve(["paid"])
        file = original.file_identity
    ledger.rename(tmp_path / "retained.db")
    with pytest.raises(RuntimeError, match="between groups"):
        RequestBudget(ledger, expected_file=file)
    assert not ledger.exists()
    with RequestBudget(ledger) as replacement:
        with pytest.raises(RuntimeError, match="between groups"):
            RequestBudget(ledger, expected_file=file)
        assert replacement.used == 0
