"""Read-only recovery inventory. Never reissue requests or expose outcome values."""

import hashlib
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from zstandard import ZstdError

from wolfbench.artifacts import canonical_hash, loads_json, read_json

from . import preflight
from .llm import BENCHMARK_REQUEST_LIMIT
from .matrix import campaign_plan, select_groups
from .runner import _analyze_batch, _batch_manifest


def _verify_charges(db, root, backend, passed):
    """Match paid calls to the original ledger, not simply to an aggregate count."""
    if (client := backend.get("simulation_client")) and any(
        r["group"]["llm_count"] for r in passed
    ):
        if db is None or preflight.client_binding(db, client) != "matched":
            raise ValueError("simulation client does not match the original ledger")
    for row in passed:
        g = row["group"]
        if not g["llm_count"]:
            continue
        if db is None:
            raise ValueError("original ledger unavailable")
        pin = db.execute(
            "SELECT model, revision, identity_sha256 FROM study_models "
            "JOIN study_servers USING (slot) WHERE slot=?",
            (g["model_slot"],),
        ).fetchone()
        if pin != (
            backend["model"],
            backend["revision"],
            backend["server_manifest"]["identity_sha256"],
        ):
            raise ValueError("incorrect model slot")
        # The runner gives each distinct group a disjoint request namespace.
        # _analyze_batch already verified uniqueness and replayed each request.
        suffix = "-" + canonical_hash(g)[:10]
        path = (root / row["worlds"][0]["path"]).parent / "requests.jsonl"
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for line in stream:
                digest.update(line)
                rid = loads_json(line)["request_id"]
                if (
                    not rid.partition("/")[0].endswith(suffix)
                    or not db.execute(
                        "SELECT 1 FROM requests WHERE request_id=?", (rid,)
                    ).fetchone()
                ):
                    raise ValueError("request absent from ledger or wrong group")
        if digest.hexdigest() != row["requests_sha256"]:
            raise ValueError("request audit changed during reconciliation")


def _audit_batches(batches, plan, backend, db):
    history = defaultdict(Counter)
    charges, study, records = {}, {}, []
    seen_paths = set()
    for batch in batches:
        root = Path(batch).resolve()
        record = {"batch": str(root)}
        records.append(record)
        if root in seen_paths:
            record["status"] = "duplicate_path"
            continue
        seen_paths.add(root)
        keys = []
        try:
            reason = "plan"
            check = read_json(root / "check_plan.json")
            campaign = check["campaign"]
            groups = select_groups(plan, **campaign["selection"])
            if campaign["plan_sha256"] != plan["plan_sha256"] or groups != check["groups"]:
                raise ValueError("selection differs from frozen plan")
            keys = [canonical_hash(g) for g in groups]
            config = check["backend"]
            reason = "backend"
            if config["kind"] != backend:
                raise ValueError("wrong backend")
            reason = "ledger_path"
            if (
                backend == "real"
                and Path(config["budget_path"]).resolve() != preflight.LEDGER.resolve()
            ):
                raise ValueError("foreign ledger")
            reason = "evidence"
            manifest = _batch_manifest(root, check, recover=True)
            passed = [row for row in manifest["groups"] if row["status"] == "passed"]
            # A corrupt batch must not establish a model pin for subsequent batches.
            candidate, verified = study.copy(), set()
            _analyze_batch(root, candidate, verified, recover=True)
            if (
                verified != {canonical_hash(row["group"]) for row in passed}
                or read_json(root / "check_plan.json") != check
                or _batch_manifest(root, check, recover=True) != manifest
            ):
                raise ValueError("batch changed during verification")
            if backend == "real":
                reason = "reservations"
                _verify_charges(db, root, config, passed)
            study = candidate
            missing = "unresolved" if manifest.get("interrupted") else "not_started"
            status = dict.fromkeys(keys, missing)
            for row in manifest["groups"]:
                key = canonical_hash(row["group"])
                status[key] = row["status"]
                if row["status"] == "passed":
                    charges[key] = row["total_cost"]["real_requests"]
            record["status"] = "verified" if manifest["engineering_passed"] else "incomplete"
            record["groups"] = dict(Counter(status.values()))
        except (
            OSError,
            ValueError,
            TypeError,
            AttributeError,
            IndexError,
            KeyError,
            AssertionError,
            RuntimeError,
            sqlite3.OperationalError,
            ZstdError,
        ):
            # No exception text, outcomes, agent messages or response bodies in a blind inventory.
            record.update(status="invalid", reason=reason)
            status = dict.fromkeys(keys, "invalid")
        for key, state in status.items():
            history[key][state] += 1

    states = {}
    for group in plan["groups"]:
        key = canonical_hash(group)
        counts = history[key]
        if counts["passed"] > 1:
            states[key] = "duplicate_pass"
        else:
            states[key] = next(
                (
                    k
                    for k in ("passed", "invalid", "unresolved", "failed", "not_started")
                    if counts[k]
                ),
                "not_supplied",
            )
    verified_calls = sum(v for k, v in charges.items() if states[k] == "passed")
    return records, states, verified_calls


def _job(g, status):
    selection = {
        name: g[name]
        for name in ("stage", "split", "seed", "retail", "route", "capacity", "llm_count")
    }
    selection["source_channel"] = g["mechanism"]["source_channel"]
    return {
        "status": status,
        "selection": selection,
        "model_slot": g["model_slot"],
        "k_grid": g["k_grid"],
        "extra_tails": len(g["policy_doses"]) * max(0, len(g["policy_names"]) - 1),
        "request_upper_bound": g["request_upper_bound"],
        "tail_request_upper_bound": g["tail_request_upper_bound"],
    }


def _scope(jobs, ledger, replay_limit):
    pending = [item for item in jobs if item["status"] != "passed"]
    world_calls = sum(item["request_upper_bound"] for item in pending)
    replays = replay_limit if any(j["selection"]["stage"] == "interface" for j in jobs) else 0
    calls = world_calls + replays
    envelope = calls + (calls + 9) // 10

    def fits(key):
        available = ledger.get(key)
        return None if available is None else envelope <= available

    return {
        "planned_groups": len(jobs),
        "group_status": dict(Counter(j["status"] for j in jobs)),
        "completed_groups": len(jobs) - len(pending),
        "remaining_groups": len(pending),
        "remaining_worlds": sum(len(j["k_grid"]) for j in pending),
        "remaining_extra_tails": sum(j["extra_tails"] for j in pending),
        "remaining_tail_requests": sum(j["tail_request_upper_bound"] for j in pending),
        "remaining_group_requests": world_calls,
        "remaining_replay_upper_bound": replays,
        "remaining_requests_upper_bound": calls,
        "remaining_with_10_percent_reserve": envelope,
        "fits_current_limit_with_reserve": fits("remaining_at_current_limit"),
        "fits_authorized_limit_with_reserve": fits("remaining_at_authorized_limit"),
    }


def recovery_report(bundle, plan, batches=(), *, backend="real", stage=None, split=None):
    """Reconcile all supplied roots first, then restrict only the requested work list.

    A missing report may mean an active worker. Even duplicate successes are left
    unresolved to avoid choosing a result from two trials of the same condition.
    The cost bound assumes redoing every unverified group from warmup, including
    all K siblings and policy tails. No budget is reserved by this function.
    """
    if backend not in ("mock", "real"):
        raise ValueError("choose mock or real inventory")
    if canonical_hash(plan) != canonical_hash(campaign_plan(bundle)):
        raise ValueError("recovery requires the original frozen plan")
    if canonical_hash(plan["budget"]) != canonical_hash(
        read_json(preflight.ROOT / "research/experiment-budget.json")
    ):
        raise ValueError("published budget differs from the plan")
    groups = {canonical_hash(g): g for g in plan["groups"]}
    scope = [
        key
        for key, g in groups.items()
        if (stage is None or g["stage"] == stage) and (split is None or g["split"] == split)
    ]
    if not scope:
        raise ValueError("no frozen groups match this stage and split")
    audit = None

    def inspect(db):
        nonlocal audit
        audit = _audit_batches(batches, plan, backend, db)

    ledger = {"status": "mock_no_spending"}
    replays = 0
    if backend == "real":
        ledger = preflight._ledger_snapshot(
            preflight.LEDGER, plan["budget"]["proposed_envelope"], inspect=inspect
        )
        used = ledger.get("benchmark_reservations")
        replays = BENCHMARK_REQUEST_LIMIT - (used or 0)
        if replays < 0:
            raise ValueError("benchmark reservations exceed the replay allowance")
        ledger["benchmark_remaining"] = replays if used is not None else None
        # A charged replay may have failed. No success or invariance can be
        # inferred from reservations, and a partial sweep cannot be restarted.
        ledger["full_sweep_fits_current_limits"] = (
            used == 0 and ledger["remaining_at_current_limit"] >= BENCHMARK_REQUEST_LIMIT
            if used is not None
            else None
        )
    if audit is None:
        inspect(None)
    records, states, verified_calls = audit
    if ledger["status"] == "snapshot":
        ledger["verified_group_reservations"] = verified_calls
        ledger["other_group_reservations"] = (
            ledger["used"] - ledger["benchmark_reservations"] - verified_calls
        )
        if ledger["other_group_reservations"] < 0:
            raise ValueError("verified requests exceed ledger reservations")
    jobs = {key: _job(g, states[key]) for key, g in groups.items()}
    selected = [jobs[key] for key in scope]
    return {
        "plan_sha256": plan["plan_sha256"],
        "inventory_valid": not any(r["status"] == "invalid" for r in records)
        and "duplicate_pass" not in states.values(),
        "backend_kind": backend,
        "ledger": ledger,
        "campaign": _scope(jobs.values(), ledger, replays),
        "selected": _scope(selected, ledger, replays),
        "batches": records,
        "remaining": [j for j in selected if j["status"] != "passed"],
        "automatic_execution": False,
    }
