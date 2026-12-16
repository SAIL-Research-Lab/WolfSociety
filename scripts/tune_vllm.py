"""Replay a fixed pilot sample up to four times. Main sends up to 120 paid requests."""

import argparse
import hashlib
import json
import shutil
import sqlite3
import subprocess
from contextlib import closing, contextmanager
from pathlib import Path

from wolfbench.artifacts import canonical_hash, file_sha256, loads_json, read_json, write_json
from wolfbench.llm.backend import (
    DecisionRequest,
    _canonical,
    _compiled_validator,
    benchmark_main,
    validate_server_manifest,
)
from wolfbench.society.llm import (
    LEGACY_REQUEST_LIMIT,
    OUTPUT_TOKENS,
    RESEARCH_REQUEST_LIMIT,
    RequestBudget,
    ledger_identity,
    verify_primary_binding,
)
from wolfbench.society.recovery import _verify_charges
from wolfbench.society.replay import LEVELS, SAMPLE, launch_binding, register_replay
from wolfbench.society.runner import _analyze_batch, _backend

ROOT = Path(__file__).resolve().parents[1]


def sample_prompts(audit):
    """Include both objectives and short/long requests, without selecting on answers."""
    records = (
        [loads_json(line) for line in audit.read_bytes().splitlines()]
        if isinstance(audit, Path)
        else audit
    )
    buckets = {}
    lengths = {}
    for row in records:
        if row["status"] != "success":
            raise ValueError("cannot tune on an incomplete interface batch")
        objective = loads_json(row["user"])["objective"]
        prompt = {k: row[k] for k in ("request_id", "system", "user", "seed", "schema")}
        attempts = row.get("attempts") or [{}]
        usage = attempts[0].get("usage") or {}
        lengths[row["request_id"]] = usage.get("prompt_tokens", len(row["user"]))
        buckets.setdefault(objective, []).append(prompt)
    if len(buckets) != 2:
        raise ValueError("pilot must include both assigned objectives")
    minority, majority = sorted(buckets.values(), key=len)
    count = min(len(minority), SAMPLE // 2)
    chosen = []
    for items, size in ((minority, count), (majority, SAMPLE - count)):
        if len(items) < size:
            raise ValueError("need at least 30 usable pilot requests")
        items.sort(key=lambda r: (lengths[r["request_id"]], r["request_id"]))
        chosen.extend(items[i * (len(items) - 1) // max(1, size - 1)] for i in range(size))
    return sorted(chosen, key=lambda r: canonical_hash(r["request_id"]))


@contextmanager
def gpu_samples(out):
    """Optional local GPU telemetry. Remote servers need their own collector."""
    executable = shutil.which("nvidia-smi")
    if not executable:
        yield
        return
    with (out / "gpu.csv").open("x") as stream:
        process = subprocess.Popen(
            [
                executable,
                "--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw",
                "--format=csv,nounits",
                "-l",
                "1",
            ],
            stdout=stream,
        )
        try:
            yield
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait()


def _read_ledger(ledger):
    return closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True))


def _verify_round(out, ledger, config, source, sample_hash, current, concurrency, request_ids):
    """Compare the actual paid requests and responses, not only a summary pass bit."""
    report = read_json(out / "benchmark.json")
    (stats,) = report["rounds"]
    if (
        report["server_manifest"] != current
        or report["source_sha256"] != sample_hash
        or report["provenance"]["concurrency"] != concurrency
        or stats["status"] != "success"
        or any(stats[k] != SAMPLE for k in ("requests", "successes", "attempts"))
        or stats["failures"]
        or stats["usage_missing_attempts"]
        or stats["usage_invalid_attempts"]
    ):
        raise ValueError("replay configuration, completion or usage differs")
    audit = out / "requests.jsonl"
    expected = source.copy()
    decisions = {}
    output_id = hashlib.sha256(str(out.resolve()).encode()).hexdigest()[:24]
    prompt_tokens = completion_tokens = 0
    with audit.open("rb") as stream, _read_ledger(ledger) as db, _backend(config) as client:
        for line in stream:
            row = loads_json(line)
            request_id = row["request_id"]
            namespace, _, original = request_id.partition("/")
            pilot = expected.pop(original, None)
            if (
                pilot is None
                or namespace != f"benchmark-{output_id}-0"
                or not db.execute(
                    "SELECT 1 FROM requests WHERE request_id=?", (request_id,)
                ).fetchone()
                or row["status"] != "success"
                or row["simulated"] is not False
                or row["provenance"] != report["provenance"]
                or any(row[k] != pilot[k] for k in ("system", "user", "seed", "schema"))
            ):
                raise ValueError("missing, duplicate or changed replay request")
            (attempt,) = row["attempts"]
            request = DecisionRequest(request_id, row["system"], row["user"], row["seed"])
            payload = canonical_hash(client._payload(request, row["schema"]))
            wire_id = "wolfbench-" + hashlib.sha256(request_id.encode()).hexdigest()
            raw = loads_json(attempt["raw_response"])
            decision = client._decode(raw, _compiled_validator(_canonical(row["schema"])))
            usage = raw.get("usage")
            if (
                row["payload_sha256"] != payload
                or attempt["payload_sha256"] != payload
                or row["wire_request_id"] != wire_id
                or any(
                    v != wire_id
                    for k, v in attempt["response_headers"].items()
                    if k.lower() == "x-request-id"
                )
                or attempt["http_status"] != 200
                or attempt["finish_reason"] != "stop"
                or attempt["error"] is not None
                or raw.get("simulated")
                or raw["id"] != row["response_id"]
                or raw["id"] != attempt["response_id"]
                or canonical_hash(decision) != canonical_hash(row["decision"])
                or usage is None
                or usage != attempt["usage"]
                or not usage["prompt_tokens"]
                or not usage["completion_tokens"]
                or (
                    current is not None
                    and (
                        pilot["payload_sha256"] != payload
                        or pilot["attempts"][0]["usage"]["prompt_tokens"] != usage["prompt_tokens"]
                    )
                )
            ):
                raise ValueError("replay payload, response or token usage differs")
            decisions[original] = decision
            request_ids.add(request_id)
            prompt_tokens += usage["prompt_tokens"]
            completion_tokens += usage["completion_tokens"]
    if (
        expected
        or completion_tokens != stats["reported_completion_tokens"]
        or completion_tokens + prompt_tokens != stats["reported_total_tokens"]
    ):
        raise ValueError("incomplete replay or inconsistent token totals")
    return {
        **stats,
        "concurrency": concurrency,
        "decision_hash": canonical_hash(decisions),
        "requests_sha256": file_sha256(audit),
    }


def sweep(
    batch,
    output,
    ledger,
    *,
    base_url,
    server_manifest=None,
    monitor=False,
    request_limit=LEGACY_REQUEST_LIMIT,
):
    if request_limit not in (LEGACY_REQUEST_LIMIT, RESEARCH_REQUEST_LIMIT):
        raise ValueError("select the legacy or research request limit explicitly")
    plan = read_json(batch / "check_plan.json")
    run = read_json(batch / "report.json")
    config = plan["backend"]
    if (
        config["base_url"] != base_url
        or not run["engineering_passed"]
        or config["kind"] != "real"
        or len(run["groups"]) != 1
        or run["groups"][0]["group"]["stage"] != "interface"
        or Path(config["budget_path"]).resolve() != ledger.resolve()
    ):
        raise ValueError("supply a passed real interface batch using this study ledger")
    group = run["groups"][0]
    path = (batch / group["worlds"][0]["path"]).resolve().parent / "requests.jsonl"
    if (
        not path.resolve().is_relative_to(batch.resolve())
        or file_sha256(path) != group["requests_sha256"]
    ):
        raise ValueError("pilot request archive differs")
    if not ledger.is_file():
        raise ValueError("original ledger missing")
    ledger_file = ledger_identity(ledger)
    files = {}
    current = None
    campaign = (
        ledger.resolve() == (ROOT / "runs/campaign-real-requests.db").resolve()
        or "campaign" in plan
    )
    if campaign:
        # Check the complete pilot against the current source, not just a
        # potentially stale pass bit, before spending the replay allowance.
        if not server_manifest or not config.get("server_manifest") or "campaign" not in plan:
            raise ValueError("replay requires a verified pilot and launch manifest")
        if not config.get("simulation_client") or not config.get("launch_binding"):
            raise ValueError("pilot requires a bound simulation client and launch")
        # Fingerprint evidence before independent verification and check it
        # again when publishing the receipt, including the earliest round.
        paths = [
            batch / name
            for name in (
                "check_plan.json",
                "report.json",
                "inputs.json",
                "source_manifest.json",
                "environment.json",
            )
        ]
        paths += [
            path.parent / name
            for name in ("group_report.json", "warmup.json", "topology_family.json")
        ]
        paths += [path, batch / group["worlds"][0]["path"], Path(__file__).resolve()]
        files.update({p: file_sha256(p) for p in paths})
        _analyze_batch(batch, {}, set())
        with _read_ledger(ledger) as db:
            _verify_charges(db, batch, config, [group])
        if run.get("ledger_file") != list(ledger_file):
            raise ValueError("original ledger replaced after the pilot")
    if server_manifest:
        current = validate_server_manifest(
            server_manifest, model=config["model"], revision=config["revision"], base_url=base_url
        )
        if current != config["server_manifest"]:
            raise ValueError("replay server differs from the pilot")
        if (
            campaign
            and launch_binding(server_manifest, current, base_url) != config["launch_binding"]
        ):
            raise ValueError("launch binding differs from the pilot")
        verify_primary_binding(ledger, current)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != group["requests_sha256"]:
        raise ValueError("pilot request archive changed during verification")
    records = [loads_json(line) for line in raw.splitlines()]
    if current:
        for record in records:
            usage = record["attempts"][0]["usage"]
            if (
                not usage["prompt_tokens"]
                or not usage["completion_tokens"]
                or usage["prompt_tokens"] + record["provenance"]["max_tokens"]
                > current["identity"]["max_model_len"]
            ):
                raise ValueError("pilot token usage inconsistent with server context")
    rows = sample_prompts(records)
    ids = {r["request_id"] for r in rows}
    source = {r["request_id"]: r for r in records if r["request_id"] in ids}
    if len(source) != SAMPLE:
        raise ValueError("duplicate pilot requests")
    original = {rid: r.get("decision") for rid, r in source.items()}
    compare = all(v is not None for v in original.values())
    if not compare and campaign:
        raise ValueError("missing pilot decisions")
    if output.exists():
        raise FileExistsError(output)
    with RequestBudget(ledger, limit=request_limit, expected_file=ledger_file) as budget:
        budget.check_benchmark_capacity(len(LEVELS) * SAMPLE)
    output.mkdir(parents=True, exist_ok=False)
    sample = output / "sample.jsonl"
    with sample.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    sample_hash = file_sha256(sample)
    files[sample] = sample_hash
    request_ids = {r["request_id"] for r in records}
    baseline = canonical_hash(original) if compare else None
    results = []
    for concurrency in LEVELS:
        if ledger_identity(ledger) != ledger_file:
            raise ValueError("original ledger changed during sweep")
        if file_sha256(sample) != sample_hash or (
            current and file_sha256(server_manifest) != current["manifest_sha256"]
        ):
            raise ValueError("sample or server launch changed during sweep")
        out = output / f"c{concurrency}"
        out.mkdir()
        args = [
            "--model",
            config["model"],
            "--model-revision",
            config["revision"],
            "--requests-jsonl",
            str(sample),
            "--base-url",
            config["base_url"],
            "--budget-ledger",
            str(ledger),
            "--request-limit",
            str(request_limit),
            "--retries",
            "0",
            "--rounds",
            "1",
            "--num-requests",
            str(SAMPLE),
            "--concurrency",
            str(concurrency),
            "--temperature",
            "0",
            "--max-tokens",
            str(OUTPUT_TOKENS),
            "--output",
            str(out),
        ]
        if server_manifest:
            args.extend(["--server-manifest", str(server_manifest)])
        if monitor:
            with gpu_samples(out):
                status = benchmark_main(args)
        else:
            status = benchmark_main(args)
        if status:
            raise RuntimeError(f"failed at concurrency {concurrency}; stopping sweep")
        for name in ("benchmark.json", "requests.jsonl"):
            files[out / name] = file_sha256(out / name)
        result = _verify_round(
            out, ledger, config, source, sample_hash, current, concurrency, request_ids
        )
        results.append(result)
        if baseline is None:
            baseline = result["decision_hash"]
        if result["decision_hash"] != baseline:
            break  # Stop spending at the first observed failure of invariance.
    stable = len(results) == len(LEVELS) and all(r["decision_hash"] == baseline for r in results)
    fastest = max(results, key=lambda r: r["requests_per_second"])
    report = {
        "replayed_requests": SAMPLE * len(results),
        "decision_invariance": stable,
        "compared_to_pilot": compare,
        "pilot_requests_sha256": group["requests_sha256"],
        "sample_sha256": sample_hash,
        "server_manifest": current,
        "baseline_decision_hash": baseline,
        "candidate_concurrency": fastest["concurrency"] if stable else None,
        "scope": "pilot replay only; verify on independent simulation groups",
        "results": results,
    }
    write_json(output / "sweep.json", report)
    if stable and compare and campaign:
        summary = output / "sweep.json"
        files[summary] = file_sha256(summary)
        if (
            read_json(summary) != report
            or file_sha256(server_manifest) != current["manifest_sha256"]
        ):
            raise ValueError("replay report or launch changed before registration")
        register_replay(ledger, ledger_file, config, report, files, request_ids)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server-manifest", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--monitor-local-gpu", action="store_true")
    parser.add_argument(
        "--request-limit",
        type=int,
        choices=(LEGACY_REQUEST_LIMIT, RESEARCH_REQUEST_LIMIT),
        default=LEGACY_REQUEST_LIMIT,
    )
    args = parser.parse_args()
    summary = sweep(
        args.batch,
        args.output,
        ROOT / "runs/campaign-real-requests.db",
        base_url=args.base_url,
        server_manifest=args.server_manifest,
        monitor=args.monitor_local_gpu,
        request_limit=args.request_limit,
    )
    print(json.dumps(summary, indent=2))
    if not summary["decision_invariance"] or not summary["compared_to_pilot"]:
        raise SystemExit("Replay failed to reproduce pilot decisions")
