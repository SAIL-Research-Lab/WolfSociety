"""Replay a fixed pilot sample four times. Running main sends 120 paid requests."""

import argparse
import json
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path

from wolfbench.artifacts import canonical_hash, file_sha256, loads_json, read_json, write_json
from wolfbench.llm.backend import benchmark_main, validate_server_manifest
from wolfbench.society.llm import RequestBudget, verify_primary_binding
from wolfbench.society.runner import _analyze_batch

ROOT = Path(__file__).resolve().parents[1]
LEVELS = (1, 2, 4, 8)
SAMPLE = 30


def sample_prompts(audit):
    """Include both objectives and short/long requests, without selecting on answers."""
    buckets = {}
    for line in audit.read_bytes().splitlines():
        row = loads_json(line)
        if row["status"] != "success":
            raise ValueError("cannot tune on an incomplete interface batch")
        objective = loads_json(row["user"])["objective"]
        prompt = {k: row[k] for k in ("request_id", "system", "user", "seed", "schema")}
        buckets.setdefault(objective, []).append(prompt)
    if len(buckets) != 2:
        raise ValueError("pilot must include both assigned objectives")
    minority, majority = sorted(buckets.values(), key=len)
    count = min(len(minority), SAMPLE // 2)
    chosen = []
    for items, size in ((minority, count), (majority, SAMPLE - count)):
        if len(items) < size:
            raise ValueError("need at least 30 usable pilot requests")
        items.sort(key=lambda r: (len(r["user"]), r["request_id"]))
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


def sweep(batch, output, ledger, *, base_url, server_manifest=None, monitor=False):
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
    if not path.is_relative_to(batch.resolve()) or file_sha256(path) != group["requests_sha256"]:
        raise ValueError("pilot request archive differs")
    if not ledger.is_file():
        raise ValueError("original ledger missing")
    if ledger.resolve() == (ROOT / "runs/campaign-real-requests.db").resolve():
        # Check the complete pilot against the current source, not just a
        # potentially stale pass bit, before spending the replay allowance.
        if not server_manifest or not config.get("server_manifest") or "campaign" not in plan:
            raise ValueError("replay requires a verified pilot and launch manifest")
        _analyze_batch(batch, {}, set())
    if server_manifest:
        current = validate_server_manifest(
            server_manifest, model=config["model"], revision=config["revision"], base_url=base_url
        )
        if current["identity_sha256"] != config["server_manifest"]["identity_sha256"]:
            raise ValueError("replay server differs from the pilot")
        verify_primary_binding(ledger, current)
    rows = sample_prompts(path)
    source = {
        r["request_id"]: r.get("decision")
        for r in (loads_json(line) for line in path.read_bytes().splitlines())
    }
    original = {r["request_id"]: source[r["request_id"]] for r in rows}
    if any(v is None for v in original.values()) and "campaign" in plan:
        raise ValueError("missing pilot decisions")
    with RequestBudget(ledger, limit=config["request_limit"]) as budget:
        budget.check_benchmark_capacity(len(LEVELS) * SAMPLE)
    output.mkdir(parents=True, exist_ok=False)
    sample = output / "sample.jsonl"
    with sample.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    results = []
    for concurrency in LEVELS:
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
            str(config["request_limit"]),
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
            "1536",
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
        stats = read_json(out / "benchmark.json")["rounds"][0]
        decisions = {}
        with (out / "requests.jsonl").open("rb") as stream:
            for line in stream:
                row = loads_json(line)
                decisions[row["request_id"].split("/", 1)[1]] = row["decision"]
        if (
            set(decisions) != {r["request_id"] for r in rows}
            or stats["usage_missing_attempts"]
            or stats["usage_invalid_attempts"]
        ):
            raise ValueError("incomplete replay or token usage")
        results.append(
            {"concurrency": concurrency, "decision_hash": canonical_hash(decisions), **stats}
        )
    baseline = (
        canonical_hash(original)
        if all(v is not None for v in original.values())
        else results[0]["decision_hash"]
    )
    stable = all(r["decision_hash"] == baseline for r in results)
    fastest = max(results, key=lambda r: r["requests_per_second"])
    report = {
        "replayed_requests": SAMPLE * len(LEVELS),
        "decision_invariance": stable,
        "compared_to_pilot": all(v is not None for v in original.values()),
        "baseline_decision_hash": baseline,
        "candidate_concurrency": fastest["concurrency"] if stable else None,
        "scope": "pilot replay only; verify on independent simulation groups",
        "results": results,
    }
    write_json(output / "sweep.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server-manifest", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--monitor-local-gpu", action="store_true")
    args = parser.parse_args()
    summary = sweep(
        args.batch,
        args.output,
        ROOT / "runs/campaign-real-requests.db",
        base_url=args.base_url,
        server_manifest=args.server_manifest,
        monitor=args.monitor_local_gpu,
    )
    print(json.dumps(summary, indent=2))
    if not summary["decision_invariance"] or not summary["compared_to_pilot"]:
        raise SystemExit("Replay failed to reproduce pilot decisions")
