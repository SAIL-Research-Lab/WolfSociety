"""Offline templating and budget boundaries. Never use a real model or study ledger."""

import json
import os
import site
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from wolfbench.artifacts import canonical_hash, read_json, write_json
from wolfbench.llm.backend import HTTPResult, VLLMBackend, validate_server_manifest
from wolfbench.society import context, runner
from wolfbench.society.cli import main
from wolfbench.society.llm import OUTPUT_TOKENS, RequestBudget, check_usage, hold_fixture
from wolfbench.society.matrix import campaign_plan

ROOT = Path(__file__).parents[1]
OPTIONS = dict(model="local-test", revision="b" * 40, base_url="http://localhost:8000/v1")
PACKAGES = dict.fromkeys(("tokenizers", "transformers", "jinja2"), "1.2.3")


@pytest.fixture(scope="module")
def design():
    bundle = read_json(ROOT / "examples/stock_society_inputs.json")
    return bundle, campaign_plan(bundle)


@pytest.fixture
def tokenizer(tmp_path, monkeypatch):
    directory = tmp_path / "local"
    directory.mkdir()
    (directory / "config.json").write_text("{}")
    (directory / "tokenizer.json").write_text("{}")
    (directory / "chat_template.jinja").write_text("test")

    class Tokenizer:
        length = 10
        drop_system = False

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            assert Path(path) == directory.resolve()
            assert kwargs == dict(local_files_only=True, trust_remote_code=False)
            return cls()

        def get_chat_template(self):
            return "test"

        def apply_chat_template(self, messages, **kwargs):
            assert [m["role"] for m in messages] == ["system", "user"]
            if not kwargs["tokenize"]:
                return " ".join(m["content"] for m in messages[int(self.drop_system) :])
            assert kwargs == dict(
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
                truncation=False,
                padding=False,
            )
            return [7] * self.length

    monkeypatch.setattr(context, "tokenizer_versions", lambda: PACKAGES)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=Tokenizer))
    return directory, Tokenizer


def launch(root, directory):
    for name, version in {**PACKAGES, "vllm": "0.33.0"}.items():
        info = root / f"{name}-{version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n")
    python, binary = root / "python", root / "vllm"
    python.symlink_to(sys.executable)
    binary.write_text('#!/bin/sh\n[ "$2" = "$MODEL" ]\n')
    binary.chmod(0o700)
    manifest = root / "server.json"
    env = dict(
        PYTHON_BIN=str(python),
        # The mock service uses a symlink outside the active virtualenv.
        # Preserve its installed client dependencies and prefer the fixture metadata.
        PYTHONPATH=os.pathsep.join([str(root), *site.getsitepackages()]),
        VLLM_BIN=str(binary),
        MODEL=str(directory.resolve()),
        SERVED_MODEL=OPTIONS["model"],
        MODEL_REVISION=OPTIONS["revision"],
        SERVER_MANIFEST=str(manifest),
        MAX_MODEL_LEN=str(OUTPUT_TOKENS + 10),
        PYTHONDONTWRITEBYTECODE="1",
    )
    (directory / "model.safetensors").write_bytes(b"inventory stub only")
    subprocess.run(["bash", ROOT / "scripts/serve_vllm.sh"], env=env, check=True)
    return manifest


def test_template_that_silently_omits_study_instructions_is_rejected(tokenizer):
    directory, stub = tokenizer
    stub.drop_system = True
    with pytest.raises(ValueError, match="drops"):
        context.PromptCounter(directory)


def test_local_launch_binds_files_and_client_can_omit_weights(tokenizer, tmp_path):
    directory, _ = tokenizer
    path = launch(tmp_path, directory)
    server = validate_server_manifest(path, **OPTIONS)
    (directory / "model.safetensors").unlink()
    assert context.PromptCounter(directory, server["identity"])
    with pytest.raises(ValueError, match="package versions"):
        context.PromptCounter(directory, {**server["identity"], "tokenizer_packages": {}})
    (directory / "chat_template.jinja").write_text("new")
    with pytest.raises(ValueError, match="differ"):
        context.PromptCounter(directory, server["identity"])
    edited = read_json(path)
    edited["local_snapshot"]["model"]["files"][0]["sha256"] = "0" * 64
    path.write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="inventory"):
        validate_server_manifest(path, **OPTIONS)


def test_identical_weights_cannot_be_a_second_model_under_an_alias(tokenizer, tmp_path):
    directory, _ = tokenizer
    server = validate_server_manifest(launch(tmp_path, directory), **OPTIONS)
    evidence = context.PromptCounter(directory, server["identity"]).evidence
    backend = dict(**OPTIONS, server_manifest=server, prompt_counter=evidence)
    db = tmp_path / "alias.db"
    runner._bind_model(db, "primary", backend)
    study = {}
    runner._check_model(study, "primary", backend)
    changed = {**server["identity"], "model": "alias", "revision": "f" * 40}
    alias = {
        **backend,
        "model": changed["model"],
        "revision": changed["revision"],
        "server_manifest": {
            **server,
            "identity": changed,
            "identity_sha256": canonical_hash(changed),
        },
    }
    with pytest.raises(ValueError, match="duplicate weight"):
        runner._bind_model(db, "secondary", alias)
    with pytest.raises(ValueError, match="duplicate weight"):
        runner._check_model(study, "secondary", alias)


@pytest.mark.parametrize("prompt,completion", [(0, 1), (1, 0), (11, 1)])
def test_zero_usage_or_overflow_is_not_accepted(prompt, completion):
    with pytest.raises(ValueError):
        check_usage(prompt, completion, 10, {"identity": {"max_model_len": 20}})


@pytest.mark.parametrize("measured,reported,expected", [(11, 10, 0), (10, 9, 1), (10, 10, 280)])
def test_precharge_guard_and_remote_drift(
    tokenizer, tmp_path, monkeypatch, design, measured, reported, expected
):
    directory, stub = tokenizer
    manifest = launch(tmp_path, directory)
    stub.length = measured
    root = tmp_path / "fixture"
    (root / "research").mkdir(parents=True)
    write_json(root / "research/experiment-budget.json", design[1]["budget"])
    monkeypatch.setattr(runner, "__file__", str(root / "src/wolfbench/society/runner.py"))
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    paid = []

    def send(self, request, body, headers):
        paid.append(request.request_id)
        response = dict(
            id=headers["X-Request-Id"],
            model=self.model,
            choices=[
                dict(
                    index=0,
                    finish_reason="stop",
                    message=dict(content=json.dumps(hold_fixture(request, None))),
                )
            ],
            usage=dict(prompt_tokens=reported, completion_tokens=3, total_tokens=reported + 3),
        )
        return HTTPResult(200, json.dumps(response).encode(), {})

    monkeypatch.setattr(VLLMBackend, "_send", send)
    batch = tmp_path / "pilot"
    config = dict(**OPTIONS, kind="real", server_manifest=manifest)
    run = runner.run_campaign(*design, batch, stage="interface", workers=1, backend_config=config)
    assert run["engineering_passed"] == (measured == reported)
    with RequestBudget(root / "runs/campaign-real-requests.db") as ledger:
        assert ledger.used == len(paid) == expected
    if expected == 0:
        assert "before reservation" in run["groups"][0]["error"]
    if expected == 1:
        assert "local chat template" in run["groups"][0]["error"]
    if expected == 280:
        stub.length = 9
        report = context.context_report(
            *design, [batch], directory, server_manifest=manifest, **OPTIONS
        )
        assert not report["engineering_passed"] and len(paid) == 280
        assert report["stages"]["interface"]["usage_disagreements"] == 280
        client = read_json(batch / "check_plan.json")["backend"]["simulation_client"]
        monkeypatch.setattr(
            runner, "client_identity", lambda *_: {**client, "population_sha256": "f" * 64}
        )
        with pytest.raises(ValueError, match="simulation client"):
            runner.run_campaign(
                *design,
                tmp_path / "changed",
                stage="development",
                retail=20,
                seed=101,
                llm_count=20,
                backend_config=config,
            )
        assert len(paid) == 280 and not (tmp_path / "changed").exists()
        with pytest.raises(ValueError, match="simulation client"):
            runner.analyze_checks(batch, tmp_path / "changed-audit")


def test_mock_context_audits_all_requests_and_original_plan(tokenizer, tmp_path, design):
    directory, stub = tokenizer
    batch = tmp_path / "mock"
    runner.run_campaign(*design, batch, stage="interface")
    plan = tmp_path / "plan.json"
    write_json(plan, design[1])
    out = tmp_path / "context.json"
    args = [
        "context",
        "--tokenizer-dir",
        str(directory),
        "--plan",
        str(plan),
        "--max-model-len",
        str(OUTPUT_TOKENS + 10),
        "--batches",
        str(batch),
        "--output",
        str(out),
    ]
    assert main(args) == 0
    r = read_json(out)
    assert r["stages"]["interface"]["minimum_headroom"] == 0
    assert r["verified_requests"] == 280 and not r["requests_sent"]
    assert r["stages"]["development"]["max_prompt_tokens"] is None
    assert "Transport hold fixture" not in out.read_text()
    stub.length = 11
    other = tmp_path / "overflow.json"
    assert main([*args[:-1], str(other)]) == 1
    assert read_json(other)["stages"]["interface"]["overflow"] == 280
    assert read_json(out) == r
    with pytest.raises(ValueError, match="duplicate frozen"):
        context.context_report(*design, [batch, batch], directory)
    next(batch.glob("*/requests.jsonl")).write_text("")
    with pytest.raises(ValueError, match="request log"):
        context.context_report(*design, [batch], directory)
