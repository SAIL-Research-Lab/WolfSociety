"""CPU-only launch and full pilot replay, using an in-process transport and temporary ledger."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import tune_vllm
from wolfbench.artifacts import file_sha256, read_json
from wolfbench.llm.backend import HTTPResult, VLLMBackend, validate_server_manifest
from wolfbench.society import runner
from wolfbench.society.llm import RequestBudget, hold_fixture
from wolfbench.society.matrix import campaign_plan, select_groups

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
