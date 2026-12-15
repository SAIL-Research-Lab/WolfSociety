"""Exercise the GPU request contract without loading weights or accessing a study ledger."""

import json
import subprocess
from pathlib import Path

import pytest

from wolfbench.llm.backend import (
    BatchGenerationError,
    DecisionRequest,
    HTTPResult,
    VLLMBackend,
    benchmark_main,
    validate_server_manifest,
)
from wolfbench.society.llm import RequestBudget


def _schema(seed):
    return {
        "anyOf": [
            {
                "type": "object",
                "required": ["seed", "cancel"],
                "properties": {
                    "seed": {"const": seed},
                    "cancel": {"type": "array", "items": {"type": "string"}, "uniqueItems": True},
                },
            }
        ]
    }


def _reply(body, *, duplicate=False, usage=True):
    payload = json.loads(body)
    seed = payload["seed"]
    fields = payload["structured_outputs"]["json"]["anyOf"][0]["properties"]
    assert fields["seed"]["const"] == seed
    assert "uniqueItems" not in fields["cancel"]
    content = {"seed": seed, "cancel": ["id", "id"] if duplicate else []}
    response = {
        "id": "fixture",
        "model": payload["model"],
        "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"content": json.dumps(content)}}
        ],
    }
    if usage:
        response["usage"] = {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}
    return HTTPResult(200, json.dumps(response).encode(), {})


def test_wire_schema_retains_local_uniqueness():
    schema = _schema(1)
    with VLLMBackend("fixture", transport=lambda u, b, h, t: _reply(b, duplicate=True)) as backend:
        with pytest.raises(BatchGenerationError, match="schema violation"):
            backend.generate_batch([DecisionRequest("one", "s", "u", 1)], schema)
        assert backend.audit_rows[0]["schema"] == schema == _schema(1)
        assert backend.stats["attempts"] == 1


@pytest.mark.parametrize("usage", [True, False])
def test_replay_preserves_each_schema_and_accounts_for_missing_usage(tmp_path, monkeypatch, usage):
    import wolfbench.llm.backend as module

    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    monkeypatch.setattr(
        module,
        "VLLMBackend",
        lambda **kw: VLLMBackend(**kw, transport=lambda u, b, h, t: _reply(b, usage=usage)),
    )
    source = tmp_path / "in.jsonl"
    source.write_text(
        "".join(
            json.dumps(
                dict(
                    request_id=str(i),
                    system="s",
                    user="u",
                    seed=i,
                    schema=_schema(i),
                    input_index=i,
                )
            )
            + "\n"
            for i in [3, 2, 1]
        )
    )
    out = tmp_path / "out"
    ledger = tmp_path / "fixture.db"
    code = benchmark_main(
        [
            "--model",
            "fixture",
            "--requests-jsonl",
            str(source),
            "--num-requests",
            "2",
            "--rounds",
            "1",
            "--retries",
            "0",
            "--output",
            str(out),
            "--budget-ledger",
            str(ledger),
        ]
    )
    assert code == int(not usage)
    rows = list(map(json.loads, (out / "requests.jsonl").read_text().splitlines()))
    assert {r["seed"] for r in rows} == {1, 2}
    assert all(r["schema"] == _schema(r["seed"]) for r in rows)
    assert json.loads((out / "benchmark.json").read_text())["rounds"][0]["status"] == (
        "success" if usage else "failure"
    )
    with RequestBudget(ledger) as budget:
        assert budget.used == 2


@pytest.fixture
def pilot_manifest(tmp_path):
    import sys

    script = Path(__file__).resolve().parents[1] / "scripts/serve_vllm.sh"
    # Fake install metadata and CLI in a temporary directory. Never import vLLM.
    metadata = tmp_path / "vllm-0.33.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: vllm\nVersion: 0.33.0\n")
    fake = tmp_path / "vllm"
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o700)
    python = tmp_path / "python"
    python.symlink_to(sys.executable)
    manifest = tmp_path / "launch.json"
    env = dict(
        MODEL="org/weights",
        MODEL_REVISION="a" * 40,
        PYTHON_BIN=str(python),
        VLLM_BIN=str(fake),
        SERVER_MANIFEST=str(manifest),
        PYTHONPATH=str(tmp_path),
        PREFIX_CACHING="0",
        CHUNKED_PREFILL="0",
        SERVED_MODEL="pilot",
    )
    for extra in [("--revision", "main"), ("--api-key", "private", "other")]:
        fail = subprocess.run(["bash", str(script), *extra], env=env, capture_output=True)
        assert fail.returncode and not manifest.exists() and b"private" not in fail.stderr
    subprocess.run(["bash", str(script)], env=env, check=True)
    return manifest


def test_server_manifest_and_flags(pilot_manifest):
    manifest = pilot_manifest
    argv = json.loads(manifest.read_text())["argv"]
    assert "--disable-prefix-caching" in argv and "--disable-chunked-prefill" in argv
    opts = dict(model="pilot", revision="a" * 40, base_url="http://localhost:8000/v1")
    checked = validate_server_manifest(manifest, **opts)
    assert checked["identity"]["vllm_version"] == "0.33.0"
    assert checked["identity"]["tokenizer_revision"] == "a" * 40
    for mismatch in [
        dict(model="other"),
        dict(revision="main"),
        dict(base_url="http://localhost:8080/v1"),
    ]:
        with pytest.raises(ValueError):
            validate_server_manifest(manifest, **{**opts, **mismatch})


def test_missing_original_ledger_cannot_silently_start_new_real_batch(
    pilot_manifest, tmp_path, monkeypatch
):
    from wolfbench.artifacts import read_json
    from wolfbench.society import runner
    from wolfbench.society.matrix import campaign_plan

    source = read_json(Path(__file__).parents[1] / "examples/stock_society_inputs.json")
    plan = campaign_plan(source)
    root = tmp_path / "checkout"
    (root / "research").mkdir(parents=True)
    budget = root / "research/experiment-budget.json"
    budget.write_text(json.dumps(plan["budget"]))
    monkeypatch.setattr(runner, "__file__", str(root / "src/wolfbench/society/runner.py"))
    config = dict(
        kind="real",
        model="pilot",
        revision="a" * 40,
        base_url="http://localhost:8000/v1",
        server_manifest=pilot_manifest,
    )
    for reason in ("original interface ledger", "published budget"):
        with pytest.raises(ValueError, match=reason):
            runner.run_campaign(
                source,
                plan,
                root / "out",
                stage="development",
                seed=101,
                llm_count=20,
                backend_config=config,
            )
        assert not (root / "out").exists() and not (root / "runs").exists()
        budget.write_text("{}")


def test_direct_cli_cannot_redirect_ledger(tmp_path, monkeypatch):
    import sys

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "backend",
            "--model",
            "fixture",
            "--requests-jsonl",
            str(tmp_path / "never-read"),
            "--budget-ledger",
            str(tmp_path / "other.db"),
        ],
    )
    with pytest.raises(SystemExit) as result:
        benchmark_main()
    assert result.value.code == 2
    assert not (tmp_path / "other.db").exists()


def test_cumulative_replay_budget_is_atomic(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "pilot.db"
    with RequestBudget(path) as first, RequestBudget(path) as second:
        first.reserve([f"benchmark-{i}" for i in range(119)])
        with pytest.raises(RuntimeError, match="120-request"):
            second.reserve(["benchmark-extra1", "benchmark-extra2"])
        assert second.used == 119
        first.check_benchmark_capacity(1)
        second.check_benchmark_capacity(1)

        def replay(client):
            try:
                client.reserve([f"benchmark-concurrent-{id(client)}"])
            except RuntimeError as exc:
                assert "120-request" in str(exc)
                return 0
            return 1

        with ThreadPoolExecutor(2) as pool:
            assert sum(pool.map(replay, (first, second))) == 1
        assert first.used == second.used == 120
    with RequestBudget(path, limit=855105) as budget:
        with pytest.raises(RuntimeError, match="120-request"):
            budget.check_benchmark_capacity(120)
        budget.reserve(["next-study-request"])
        assert budget.used == 121


def test_sweep_prechecks_all_four_rounds(tmp_path, monkeypatch):
    from scripts import tune_vllm
    from wolfbench.artifacts import file_sha256, write_json

    path = tmp_path / "campaign.db"
    with RequestBudget(path) as ledger:
        ledger.reserve(["benchmark-earlier"])
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    audit = pilot / "requests.jsonl"
    with audit.open("w") as stream:
        for i in range(30):
            prompt = dict(
                request_id=str(i),
                seed=i,
                schema=_schema(i),
                status="success",
                user=json.dumps({"objective": str(i % 2)}),
                system="pilot",
            )
            stream.write(json.dumps(prompt) + "\n")
    cfg = dict(kind="real", base_url="fixture", budget_path=str(path), request_limit=40000)
    write_json(pilot / "check_plan.json", {"backend": cfg})
    group = dict(
        group={"stage": "interface"},
        worlds=[{"path": "k1.json.zst"}],
        requests_sha256=file_sha256(audit),
    )
    write_json(pilot / "report.json", dict(engineering_passed=True, groups=[group]))
    monkeypatch.setattr(tune_vllm, "benchmark_main", lambda _: pytest.fail("partial replay"))
    with pytest.raises(RuntimeError, match="120-request"):
        tune_vllm.sweep(pilot, tmp_path / "sweep", path, base_url="fixture")
    assert not (tmp_path / "sweep").exists()
    with RequestBudget(path) as budget:
        assert budget.used == 1


def test_cli_verifies_existing_pin_before_spending(pilot_manifest, tmp_path, monkeypatch):
    import sys

    import wolfbench.llm.backend as module
    from wolfbench.society.runner import _bind_model

    # A separate checkout with an injected, in-process transport.
    monkeypatch.setattr(module, "__file__", str(tmp_path / "src/wolfbench/llm/backend.py"))
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    monkeypatch.setattr(
        module,
        "VLLMBackend",
        lambda **kw: VLLMBackend(**kw, transport=lambda u, b, h, t: _reply(b)),
    )
    (tmp_path / "research").mkdir()
    (tmp_path / "research/experiment-budget.json").write_text("{}")
    ledger = tmp_path / "runs/campaign-real-requests.db"
    source = tmp_path / "prompts.jsonl"
    source.write_text(
        json.dumps(dict(request_id="r", seed=1, schema=_schema(1), system="", user=""))
    )
    out = tmp_path / "replay"
    base = [
        "benchmark",
        "--model",
        "pilot",
        "--model-revision",
        "a" * 40,
        "--requests-jsonl",
        str(source),
        "--num-requests",
        "1",
        "--output",
        str(out),
    ]
    cli = [*base, "--server-manifest", str(pilot_manifest)]
    with RequestBudget(ledger) as budget:
        budget.reserve(["study"])

    def refused(args):
        monkeypatch.setattr(sys, "argv", args)
        with pytest.raises(SystemExit) as exc:
            benchmark_main()
        assert exc.value.code == 2
        assert not out.exists()
        with RequestBudget(ledger) as budget:
            assert budget.used == 1

    refused(cli)
    opts = dict(model="pilot", revision="a" * 40, base_url="http://127.0.0.1:8000/v1")
    server = validate_server_manifest(pilot_manifest, **opts)
    _bind_model(ledger, "primary", dict(**opts, server_manifest=server))
    refused(base)
    refused([*cli, "--request-limit", "50000"])
    changed = tmp_path / "other.json"
    changed.write_text(
        json.dumps({**json.loads(pilot_manifest.read_bytes()), "batch_invariant": "0"})
    )
    refused([*base, "--server-manifest", str(changed)])
    monkeypatch.setattr(sys, "argv", cli)
    assert benchmark_main() == 0
    assert json.loads((out / "benchmark.json").read_bytes())["server_manifest"] == server
    with RequestBudget(ledger) as budget:
        assert budget.used == 2
