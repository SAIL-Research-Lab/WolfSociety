"""CPU-only transport, ledger durability and process-contention regression tests."""

import http.client
import json
import multiprocessing
import os
import sqlite3
import threading
from concurrent.futures import ProcessPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from wolfbench.llm.backend import BatchGenerationError, DecisionRequest, VLLMBackend, benchmark_main
from wolfbench.society.llm import RESEARCH_REQUEST_LIMIT, RequestBudget

SCHEMA = {
    "type": "object",
    "properties": {"seed": {"type": "integer"}},
    "required": ["seed"],
    "additionalProperties": False,
}


def _reserve_worker(args):
    path, worker = args
    count = 0
    with RequestBudget(Path(path), ceiling=17, kind="mock") as budget:
        for index in range(15):
            try:
                budget.reserve([f"{worker}-{index}"])
                count += 1
            except RuntimeError:
                break
    return count


def _crash_after_reserve(path):
    budget = RequestBudget(Path(path), ceiling=17, kind="mock")
    budget.reserve(["committed-before-crash"])
    os._exit(7)


def test_budget_parallel_processes_and_crash_preserve_reservations(tmp_path):
    path = tmp_path / "campaign.db"
    context = multiprocessing.get_context("spawn")
    process = context.Process(target=_crash_after_reserve, args=(str(path),))
    process.start()
    process.join(20)
    assert process.exitcode == 7
    with ProcessPoolExecutor(max_workers=4, mp_context=context) as pool:
        assert sum(pool.map(_reserve_worker, [(str(path), i) for i in range(4)])) == 16
    with RequestBudget(path, ceiling=17, kind="mock") as budget:
        assert budget.used == 17
        assert budget._db.execute("PRAGMA synchronous").fetchone()[0] == 2
        assert budget._db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        with pytest.raises(RuntimeError, match="exhausted"):
            budget.reserve(["over-limit"])
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 17


def test_legacy_migration_upgrade_and_no_silent_reset(tmp_path):
    path = tmp_path / "real.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE budget (id INTEGER PRIMARY KEY, ceiling INTEGER, kind TEXT)")
        db.execute("CREATE TABLE requests (request_id TEXT PRIMARY KEY, reserved_at TEXT)")
        db.execute("INSERT INTO budget VALUES (1, 40000, 'real')")
        db.executemany("INSERT INTO requests (request_id) VALUES (?)", [("old-a",), ("old-b",)])
    with RequestBudget(path) as legacy:
        assert legacy.used == 2
        with RequestBudget(path, limit=RESEARCH_REQUEST_LIMIT) as research:
            assert research.used == 2
            research.reserve(["new-a"])
            assert research.used == 3
            with pytest.raises(ValueError, match="configuration changed"):
                legacy.reserve(["stale-client"])
            with pytest.raises(ValueError, match="configuration differs"):
                RequestBudget(path)
            with pytest.raises(ValueError):
                RequestBudget(path, limit=40000)
            with pytest.raises(ValueError):
                RequestBudget(path, kind="mock", limit=RESEARCH_REQUEST_LIMIT)
            assert research._db.execute(
                "SELECT old_ceiling,new_ceiling,used FROM budget_changes"
            ).fetchall() == [(40000, RESEARCH_REQUEST_LIMIT, 2)]
    with RequestBudget(path, limit=RESEARCH_REQUEST_LIMIT) as research:
        assert research.used == 3
    with pytest.raises(ValueError):
        RequestBudget(path, ceiling=RESEARCH_REQUEST_LIMIT)
    with pytest.raises(ValueError):
        RequestBudget(path, limit=RESEARCH_REQUEST_LIMIT + 1)


def test_budget_constant_time_counter_duplicate_rollback_and_legacy_writer(tmp_path):
    path = tmp_path / "requests.db"
    with RequestBudget(path, ceiling=5, kind="mock") as budget:
        trace = []
        budget._db.set_trace_callback(trace.append)
        for index in range(3):
            budget.reserve([str(index)])
        connection = budget._db
        with pytest.raises(sqlite3.IntegrityError):
            budget.reserve(["rollback-me", "0"])
        assert budget.used == 3
        assert budget._db is connection
        assert not any("COUNT(" in sql.upper() for sql in trace)
        with sqlite3.connect(path) as old_writer:
            old_writer.execute("INSERT INTO requests (request_id) VALUES ('old-writer')")
        assert budget.used == 4
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            budget._db.execute("DELETE FROM requests")
        assert budget.used == 4
        path.rename(tmp_path / "removed.db")
        with pytest.raises(RuntimeError, match="removed"):
            budget.reserve(["reset-attempt"])


@pytest.fixture
def http_endpoint():
    class Server(ThreadingHTTPServer):
        daemon_threads = True

        def get_request(self):
            sock, address = super().get_request()
            self.connections += 1
            return sock, address

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.calls += 1
            mode = self.server.mode
            body = json.dumps(
                {
                    "id": "completion",
                    "model": "fixture",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "length" if mode == "refusal" else "stop",
                            "message": {"content": json.dumps({"seed": payload["seed"]})},
                        }
                    ],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
                }
            ).encode()
            self.send_response(503 if mode == "error" else 200)
            self.send_header("Content-Length", str(len(body) + (10 if mode == "truncated" else 0)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            if mode == "truncated":
                self.close_connection = True

    server = Server(("127.0.0.1", 0), Handler)
    server.connections = server.calls = 0
    server.mode = "success"
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        worker.join(5)


def test_keepalive_finishes_response_even_when_read1_does_not(http_endpoint, monkeypatch):
    server, url = http_endpoint

    def read1(self, size):
        # CPython 3.12.0 leaves fp open after the last fixed-length block.
        data = self.fp.read1(min(self.length, size))
        self.length -= len(data)
        return data

    monkeypatch.setattr(http.client.HTTPResponse, "read1", read1)
    with VLLMBackend("fixture", base_url=url, retries=0) as backend:
        for i in range(2):
            request = DecisionRequest(str(i), "system", "user", i)
            assert backend.generate_batch([request], SCHEMA) == [{"seed": i}]
    assert (server.connections, server.calls) == (1, 2)


def test_http_keepalive_no_response_cache_and_bounded_memory(http_endpoint, tmp_path):
    server, url = http_endpoint
    with VLLMBackend(
        "fixture",
        base_url=url,
        retries=0,
        audit_path=tmp_path / "audit.jsonl",
        retain_audit_rows=False,
    ) as backend:
        for i in range(20):
            req = DecisionRequest(str(i), "system", "user", i)
            assert backend.generate_batch([req], SCHEMA) == [{"seed": i}]
        assert server.connections == 1
        assert server.calls == 20
        assert len(backend._http_transport._idle) == 1
        assert backend.audit_rows == []
    assert backend._http_transport._idle == []
    with pytest.raises(RuntimeError, match="closed"):
        backend.generate_batch([req], SCHEMA)
    assert len((tmp_path / "audit.jsonl").read_text().splitlines()) == 20


@pytest.mark.parametrize("mode", ["error", "truncated", "refusal"])
def test_http_failure_never_implicitly_replays(http_endpoint, mode):
    server, url = http_endpoint
    server.mode = mode
    with VLLMBackend("fixture", base_url=url, retries=0) as backend:
        with pytest.raises(BatchGenerationError):
            backend.generate_batch([DecisionRequest("failure", "s", "u", 1)], SCHEMA)
        assert server.calls == backend.stats["attempts"] == 1
        if mode != "refusal":
            assert backend._http_transport._idle == []
        server.mode = "success"
        assert backend.generate_batch([DecisionRequest("next", "s", "u", 2)], SCHEMA) == [
            {"seed": 2}
        ]
        assert server.calls == 2


def test_benchmark_charges_failures_to_same_campaign(http_endpoint, tmp_path):
    server, url = http_endpoint
    server.mode = "refusal"
    source = tmp_path / "source.jsonl"
    source.write_text(
        json.dumps({"request_id": "input", "system": "s", "user": "u", "seed": 1, "schema": SCHEMA})
        + "\n"
    )
    ledger = tmp_path / "campaign.db"
    with RequestBudget(ledger) as budget:
        budget.reserve(["previous-study-call"])
    result = benchmark_main(
        [
            "--requests-jsonl",
            str(source),
            "--model",
            "fixture",
            "--base-url",
            url,
            "--num-requests",
            "1",
            "--rounds",
            "1",
            "--retries",
            "0",
            "--budget-ledger",
            str(ledger),
            "--request-limit",
            str(RESEARCH_REQUEST_LIMIT),
            "--output",
            str(tmp_path / "bench"),
        ]
    )
    assert result == 1
    with RequestBudget(ledger, limit=RESEARCH_REQUEST_LIMIT) as budget:
        assert budget.used == 2
    report = json.loads((tmp_path / "bench/benchmark.json").read_text())
    assert report["budget"]["used_before"] == 1
    assert report["budget"]["used_after"] == 2
    assert report["cumulative_stats"]["attempts"] == 1


def test_http_pool_stays_bounded_across_parallel_batches(http_endpoint):
    server, url = http_endpoint
    with VLLMBackend("fixture", base_url=url, retries=0, concurrency=3) as backend:
        for batch in range(4):
            requests = [DecisionRequest(f"{batch}-{i}", "s", "u", i) for i in range(9)]
            assert backend.generate_batch(requests, SCHEMA) == [{"seed": i} for i in range(9)]
            assert len(backend._http_transport._idle) <= 3
        assert server.connections <= 3
        assert server.calls == 36


def test_research_benchmark_script_fixes_ledger_and_defaults(tmp_path):
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[1]
    capture = tmp_path / "capture"
    capture.write_text(f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n")
    capture.chmod(0o700)
    env = dict(
        os.environ, MODEL="fixture", REQUESTS_JSONL="never-read.jsonl", PYTHON_BIN=str(capture)
    )
    env.pop("BUDGET_LEDGER", None)
    result = subprocess.run(
        ["bash", str(repo / "scripts/benchmark_vllm.sh")],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    args = json.loads(result.stdout)
    assert args[args.index("--budget-ledger") + 1] == str(repo / "runs/campaign-real-requests.db")
    assert args[args.index("--retries") + 1] == "0"
    assert args[args.index("--request-limit") + 1] == "40000"
    for extra, override in [
        (["--budget-ledger", str(tmp_path / "other.db")], {}),
        ([], {"BUDGET_LEDGER": str(tmp_path / "other.db")}),
    ]:
        blocked = subprocess.run(
            ["bash", str(repo / "scripts/benchmark_vllm.sh"), *extra],
            env={**env, **override},
            text=True,
            capture_output=True,
        )
        assert blocked.returncode == 2
        assert blocked.stdout == ""


def test_fixed_sweep_uses_one_ledger_and_matches_outputs(http_endpoint, tmp_path, monkeypatch):
    from scripts.tune_vllm import sweep
    from wolfbench.artifacts import file_sha256, write_json

    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    server, url = http_endpoint
    ledger = tmp_path / "total.db"
    with RequestBudget(ledger) as budget:
        budget.reserve(["prior"])
    config = dict(
        kind="real",
        base_url=url,
        budget_path=str(ledger),
        request_limit=40000,
        model="fixture",
        revision="fixed",
    )
    batch = tmp_path / "pilot"
    batch.mkdir()
    audit = batch / "requests.jsonl"
    with audit.open("w") as stream:
        for i in range(64):
            prompt = {"objective": "ordinary" if i > 5 else "adverse", "text": "a" * i}
            stream.write(
                json.dumps(
                    dict(
                        status="success",
                        request_id=f"r/{i}",
                        seed=i,
                        schema=SCHEMA,
                        user=json.dumps(prompt),
                        system="fixture",
                    )
                )
                + "\n"
            )
    group = {
        "group": {"stage": "interface"},
        "worlds": [{"path": "k1.json.zst"}],
        "requests_sha256": file_sha256(audit),
    }
    write_json(batch / "report.json", {"engineering_passed": True, "groups": [group]})
    write_json(batch / "check_plan.json", {"backend": config})
    output = tmp_path / "sweep"
    with pytest.raises(ValueError, match="real interface"):
        sweep(batch, output, ledger, base_url="http://wrong.invalid")
    report = sweep(batch, output, ledger, base_url=url)
    assert report["decision_invariance"]
    assert report["candidate_concurrency"] in (1, 2, 4, 8)
    assert server.calls == report["replayed_requests"] == 120
    with RequestBudget(ledger) as budget:
        assert budget.used == 121
