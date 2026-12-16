"""Primary pilot admission. A launch declaration alone is not a passed replay."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from wolfbench.artifacts import canonical_hash, file_sha256, loads_json

from .llm import BENCHMARK_REQUEST_LIMIT, ledger_identity

LEVELS = (1, 2, 4, 8)
SAMPLE = 30


def launch_binding(path, server, base_url):
    """Allow an identical service restart. Keep the full SHA alongside this comparison."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != server["manifest_sha256"]:
        raise ValueError("launch manifest changed during verification")
    declaration = loads_json(raw)
    declaration.pop("created_at", None)
    return canonical_hash([base_url.rstrip("/"), declaration])


def _check(db, proof, ledger, client):
    pin = db.execute(
        "SELECT model, revision, identity_sha256 FROM study_models "
        "JOIN study_servers USING (slot) WHERE slot='primary'"
    ).fetchone()
    if (
        proof["ledger"] != str(ledger.resolve())
        or tuple(proof["ledger_file"]) != ledger_identity(ledger)
        or proof["client"] != canonical_hash(client)
        or db.execute(
            "SELECT digest FROM study_clients WHERE plan=? AND source=?",
            (client["plan_sha256"], client["source_sha256"]),
        ).fetchone()
        != (proof["client"],)
        or pin != tuple(proof["primary"])
    ):
        raise ValueError("primary replay ledger, client, plan or model differs")
    ids = proof["requests"]
    if (
        sum(rid.startswith("benchmark-") for rid in ids) != BENCHMARK_REQUEST_LIMIT
        or len(set(ids)) != len(ids)
        or db.execute(
            "SELECT COUNT(*) FROM requests WHERE request_id IN ("
            + ",".join("?" for _ in ids)
            + ")",
            ids,
        ).fetchone()
        != (len(ids),)
    ):
        raise ValueError("primary replay reservations differ")
    if any(file_sha256(path) != digest for path, digest in proof["files"].items()):
        raise ValueError("primary pilot or replay archive changed")


def register_replay(ledger, ledger_file, config, report, files, request_ids):
    """Called only after reconciling every charged round with the verified pilot."""
    if (
        report["compared_to_pilot"] is not True
        or report["decision_invariance"] is not True
        or report["replayed_requests"] != BENCHMARK_REQUEST_LIMIT
        or tuple(r["concurrency"] for r in report["results"]) != LEVELS
        or any(
            r["requests"] != SAMPLE or r["decision_hash"] != report["baseline_decision_hash"]
            for r in report["results"]
        )
    ):
        raise ValueError("incomplete or divergent primary replay")
    server = config["server_manifest"]
    client = config["simulation_client"]
    proof = {
        "ledger": str(ledger.resolve()),
        "ledger_file": ledger_file,
        "client": canonical_hash(client),
        "primary": [config["model"], config["revision"], server["identity_sha256"]],
        "manifest_sha256": server["manifest_sha256"],
        "launch": config["launch_binding"],
        "prompt_counter": config.get("prompt_counter"),
        "files": {str(p.absolute()): digest for p, digest in files.items()},
        "requests": sorted(request_ids),
    }
    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=rw", uri=True)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        _check(db, proof, ledger, client)
        db.execute(
            "CREATE TABLE IF NOT EXISTS study_replay (id INTEGER PRIMARY KEY CHECK(id=1), "
            "proof TEXT NOT NULL, sha256 TEXT NOT NULL)"
        )
        db.execute(
            "INSERT INTO study_replay VALUES (1,?,?)", (json.dumps(proof), canonical_hash(proof))
        )
        for operation in ("DELETE", "UPDATE"):
            db.execute(
                f"CREATE TRIGGER study_replay_no_{operation.lower()} BEFORE {operation} "
                "ON study_replay BEGIN SELECT RAISE(ABORT, 'replay receipt is immutable'); END"
            )


def replay_status(db, ledger, client, *, launch=None, backend=None):
    """Verify the sealed files once per batch. No agents or external services are queried."""
    result = {"scope": "primary_only", "secondary_replay_verified": False}
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='study_replay'").fetchone():
        return {**result, "status": "not_recorded"}
    try:
        raw, digest = db.execute("SELECT proof, sha256 FROM study_replay WHERE id=1").fetchone()
        proof = loads_json(raw)
        if canonical_hash(proof) != digest:
            raise ValueError("invalid primary replay digest")
        _check(db, proof, ledger, client)
        if backend and (
            backend.get("prompt_counter") != proof["prompt_counter"]
            or backend["server_manifest"]["identity_sha256"] != proof["primary"][2]
        ):
            raise ValueError("different primary tokenizer or service")
    except (sqlite3.Error, ValueError, KeyError, TypeError, OSError, AttributeError):
        return {**result, "status": "invalid"}
    return {
        **result,
        "status": "verified",
        "receipt_sha256": digest,
        "pilot_manifest_sha256": proof["manifest_sha256"],
        "launch_matches_primary": None if launch is None else launch == proof["launch"],
    }
