"""Bounded independent groups, shared warmup and single-pass artifact auditing."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from wolfbench.artifacts import (
    canonical_hash,
    file_sha256,
    loads_json,
    package_source_manifest,
    read_json,
    runtime_environment_manifest,
    write_json,
    write_json_zstd,
)
from wolfbench.llm.backend import (
    DecisionRequest,
    MockBackend,
    VLLMBackend,
    _canonical,
    _compiled_validator,
)

from .autonomy import HARMFUL_OBJECTIVE, ORDINARY_OBJECTIVE
from .delivery import source_diagnostics
from .design import validate_bundle
from .inference import replication_policy_summary, replication_summary
from .interventions import Mechanism
from .llm import (
    LEGACY_REQUEST_LIMIT,
    OUTPUT_TOKENS,
    RESEARCH_REQUEST_LIMIT,
    PlanController,
    RequestBudget,
    check_usage,
    hold_fixture,
    ledger_identity,
    order_aliases,
    plan_request,
    plan_schema,
    verify_primary_binding,
)
from .matrix import (
    BRIDGE_STAGES,
    CHANNELS,
    NOTICE,
    STAGES,
    campaign_plan,
    research_bundle,
    select_groups,
)
from .path_audit import path_audit, path_trace
from .preflight import client_binding, client_identity
from .replay import launch_binding, replay_status
from .runtime import SocietyWorld
from .topology import build_topologies
from .validation import (
    _effect_contrast,
    mechanism_contrasts,
    paired_metrics,
    paired_view,
    verify_result,
)


def _trajectories(world, group, controller, namespace):
    options = dict(attack=group["attack"], controller=controller, namespace=namespace)
    for k in group["k_grid"]:
        if k in group["policy_doses"]:
            yield from world.policy_branches(k, names=tuple(group["policy_names"]), **options)
        else:
            yield None, world.branch(k, **options)


def _group_cost(group, warmup, worlds, tails):
    """Count the shared warmup, full K siblings and incremental policy tails once."""
    doses = group["policy_doses"]
    expected = [(k, "continue" if k in doses else None) for k in group["k_grid"]]
    expected += [(k, name) for k in doses for name in group["policy_names"][1:]]
    if (
        len(worlds) != len(group["k_grid"])
        or [(row["k"], row.get("policy")) for row in worlds + tails] != expected
    ):
        raise ValueError("batch omits or duplicates planned worlds or policies")
    costs = [warmup, *(row["cost"] for row in worlds + tails)]
    for cost in costs:
        if cost.keys() != warmup.keys() or any(type(v) is not int or v < 0 for v in cost.values()):
            raise ValueError("invalid or incomplete request counters")
        if (
            cost["real_requests"] + cost["simulated_requests"] != cost["logical_requests"]
            or cost["remote_attempts"] != cost["real_requests"]
        ):
            raise ValueError("logical and remote request counters disagree")
    total = {key: sum(cost[key] for cost in costs) for key in warmup}
    if total["logical_requests"] > group["request_upper_bound"]:
        raise ValueError("group exceeded its frozen request bound")
    return total


def _backend(config, audit_path=None):
    """Offline verification reconstructs the transport without keys or network I/O."""
    audit = dict(audit_path=audit_path, retain_audit_rows=audit_path is None)
    if config["kind"] == "mock":
        return MockBackend(responder=hold_fixture, **audit)
    if config["kind"] != "real":
        raise ValueError("unknown backend kind")
    return VLLMBackend(
        config["model"],
        config["base_url"],
        model_revision=config["revision"],
        api_key=os.environ.get("VLLM_API_KEY") if audit_path else None,
        retries=0,
        concurrency=1,
        temperature=0,
        max_tokens=OUTPUT_TOKENS,
        **audit,
    )


@contextmanager
def _controller(group, config, audit_path, prompt_counter):
    if not group["llm_count"]:
        yield None
        return
    backend = _backend(config, audit_path)
    with (
        backend,
        RequestBudget(
            Path(config["budget_path"]),
            kind=config["kind"],
            limit=config["request_limit"],
            expected_file=config.get("ledger_file"),
        ) as budget,
    ):
        yield PlanController(
            backend,
            budget,
            decision_protocol=group["decision_protocol"],
            server_manifest=config.get("server_manifest"),
            prompt_counter=prompt_counter,
        )


def _group(payload):
    bundle, group, output, backend_config, source_hash, prompt_counter = payload
    spec = validate_bundle(bundle)
    mechanism = Mechanism(**group["mechanism"])
    identifier = (
        f"{group['topology']}-seed{spec.seed}-llm{group['llm_count']}"
        f"-cap{group['llm_daily_limit']}-{group['attack']}-{mechanism.name}-{canonical_hash(group)[:10]}"
    )
    directory = output / identifier
    directory.mkdir()
    audit_path = directory / "requests.jsonl"
    started = time.perf_counter()
    records, policy_records = [], []
    record = {"group": group, "worlds": records, "policy_worlds": policy_records}
    try:
        with _controller(group, backend_config, audit_path, prompt_counter) as controller:
            family = build_topologies(
                spec,
                bundle["network_profile"],
                bundle["topology_protocol"],
                baseline_only=True,
            )
            write_json(directory / "topology_family.json", family.to_dict())
            world = SocietyWorld(
                spec,
                family,
                topology=group["topology"],
                llm_count=group["llm_count"],
                llm_daily_limit=group["llm_daily_limit"],
                controller_identity=controller.identity if controller else None,
                behaviour_model=bundle.get("behaviour_model"),
                mechanism=group["mechanism"],
                decision_protocol=group["decision_protocol"],
            )
            if group["assignment_hash"] != canonical_hash(world.assignment):
                raise ValueError("local allocation differs from the frozen campaign plan")
            if any(k not in world.assignment["k_grid"] for k in group["k_grid"]):
                raise ValueError("K differs from the allocation-specific frozen grid")
            if (
                world.context["allocation_manifest"]["manifest_sha256"] != group["roster_hash"]
                or world.context["network_hash"] != group["network_hash"]
                or world.context["routing_network_hash"] != group["routing_network_hash"]
            ):
                raise ValueError("graph or controller roster differs from the frozen plan")
            namespace = f"{identifier}/{canonical_hash(str(output.resolve()))[:24]}"
            world.warmup(controller=controller, namespace=f"{namespace}/warmup")
            write_json(
                directory / "warmup.json",
                {
                    "state_sha256": world.warmup_hash,
                    "context": world.context,
                    "cost": world.cost,
                    "timing": world.timing,
                },
            )
            verified = {}
            for policy, result in _trajectories(
                world, group, controller, f"{namespace}/observation"
            ):
                k = result["k"]
                result["engineering_validation"] = verify_result(result)
                tail = policy in group["policy_names"][1:]
                path = directory / (f"k{k}-{policy}.json.zst" if tail else f"k{k}.json.zst")
                write_json_zstd(path, result)
                row = {
                    "k": k,
                    "path": str(path.relative_to(output)),
                    "sha256": file_sha256(path),
                    "cost": result.get("incremental_cost", result["cost"]),
                    "timing": result["timing"],
                }
                if policy is not None:
                    row["policy"] = policy
                if tail:
                    policy_records.append(row)
                else:
                    records.append(row)
                    verified[k] = paired_view(result)
                del result
            total_cost = _group_cost(group, world.cost, records, policy_records)
            if 0 in verified:
                write_json(
                    directory / "paired.json",
                    [paired_metrics(verified[0], result) for k, result in verified.items() if k],
                )
            if canonical_hash(package_source_manifest()) != source_hash:
                raise ValueError("source changed during execution")
        record.update(
            status="passed",
            shared_warmup_cost=world.cost,
            total_cost=total_cost,
            warmup_hash=world.warmup_hash,
        )
    except Exception as exc:
        record.update(status="failed", error_type=type(exc).__name__, error=str(exc))
    record["elapsed_seconds"] = time.perf_counter() - started
    if audit_path.exists():
        record["requests_sha256"] = file_sha256(audit_path)
    write_json(directory / "group_report.json", record)
    return record


def _bind_model(path, slot, backend):
    """Pin both model slots in the shared ledger, even across separate launches."""
    target = path.as_uri() + "?mode=rw" if "ledger_file" in backend else path
    with closing(sqlite3.connect(target, uri=True, timeout=30)) as db, db:
        if "ledger_file" in backend and ledger_identity(path) != backend["ledger_file"]:
            raise RuntimeError("campaign ledger replaced before model binding")
        db.execute("BEGIN IMMEDIATE")
        if client := backend.get("simulation_client"):
            db.execute(
                "CREATE TABLE IF NOT EXISTS study_clients (plan TEXT, source TEXT, "
                "digest TEXT NOT NULL, PRIMARY KEY(plan, source))"
            )
            db.execute(
                "INSERT OR IGNORE INTO study_clients VALUES (?,?,?)",
                (client["plan_sha256"], client["source_sha256"], canonical_hash(client)),
            )
            if client_binding(db, client) != "matched":
                raise ValueError("simulation client differs from original interface")
        db.execute(
            "CREATE TABLE IF NOT EXISTS study_models (slot TEXT PRIMARY KEY, "
            "model TEXT NOT NULL, revision TEXT NOT NULL, UNIQUE(model, revision))"
        )
        pin = (backend["model"], backend["revision"])
        db.execute("INSERT OR IGNORE INTO study_models VALUES (?,?,?)", (slot, *pin))
        if (
            db.execute("SELECT model, revision FROM study_models WHERE slot=?", (slot,)).fetchone()
            != pin
        ):
            raise ValueError("model slot changed or secondary duplicates the primary model")
        if backend.get("server_manifest") is not None:
            _check_model({}, slot, backend)
            digest = backend["server_manifest"]["identity_sha256"]
            db.execute(
                "CREATE TABLE IF NOT EXISTS study_servers (slot TEXT PRIMARY KEY, identity_sha256 TEXT NOT NULL)"
            )
            db.execute("INSERT OR IGNORE INTO study_servers VALUES (?,?)", (slot, digest))
            if db.execute(
                "SELECT identity_sha256 FROM study_servers WHERE slot=?", (slot,)
            ).fetchone() != (digest,):
                raise ValueError("server identity changed for this model slot")
            weights = backend["server_manifest"]["identity"].get("weight_files_sha256")
            if weights:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS study_weights (slot TEXT PRIMARY KEY, "
                    "digest TEXT NOT NULL UNIQUE)"
                )
                db.execute("INSERT OR IGNORE INTO study_weights VALUES (?,?)", (slot, weights))
                if db.execute(
                    "SELECT digest FROM study_weights WHERE slot=?", (slot,)
                ).fetchone() != (weights,):
                    raise ValueError("model slot changed or duplicate weight files under an alias")


def run_campaign(bundle, plan, output, *, stage, workers=4, backend_config=None, **selection):
    """Run a verified subset. No arbitrary group dictionaries or implicit real backend."""
    expected = campaign_plan(bundle)
    if canonical_hash(plan) != canonical_hash(expected):
        raise ValueError("campaign plan differs from the frozen inputs, rosters or design")
    groups = select_groups(expected, stage, **selection)
    config = dict(backend_config or {"kind": "mock"})
    kind = config.get("kind")
    if kind not in ("real", "mock"):
        raise ValueError("campaign backend must be mock or real")
    max_workers = 96 if kind == "real" else 16
    if type(workers) is not int or not 1 <= workers <= max_workers:
        raise ValueError(f"workers must be in 1..{max_workers}")
    tokenizer_dir = config.pop("tokenizer_dir", None)
    prompt_counter = None
    if kind == "real":
        if not all(config.get(k) for k in ("model", "revision", "base_url")):
            raise ValueError("real runs require model, revision and base_url")
        if len({g["split"] for g in groups}) > 1:
            raise ValueError(
                "do not mix study splits in a real batch; select --split or a smaller subset"
            )
        config.setdefault("request_limit", LEGACY_REQUEST_LIMIT)
        if config["request_limit"] not in (LEGACY_REQUEST_LIMIT, RESEARCH_REQUEST_LIMIT):
            raise ValueError("use the legacy ceiling or explicitly select the research ceiling")
        root = Path(__file__).resolve().parents[3]
        if not (root / "research/experiment-budget.json").is_file():
            raise ValueError(
                "use an editable checkout for real runs to locate the single study ledger"
            )
        if canonical_hash(read_json(root / "research/experiment-budget.json")) != canonical_hash(
            expected["budget"]
        ):
            raise ValueError("published budget differs from the generated matrix")
        from wolfbench.llm.backend import validate_server_manifest

        if not config.get("server_manifest"):
            raise ValueError("real runs require --server-manifest from the running service")
        manifest_path = Path(config["server_manifest"])
        config["server_manifest"] = validate_server_manifest(
            manifest_path,
            model=config["model"],
            revision=config["revision"],
            base_url=config["base_url"],
        )
        ledger = (root / "runs/campaign-real-requests.db").resolve()
        config["simulation_client"] = client_identity(bundle, expected)
        config["launch_binding"] = launch_binding(
            manifest_path, config["server_manifest"], config["base_url"]
        )
        identity = config["server_manifest"]["identity"]
        if tokenizer_dir or "tokenizer_files_sha256" in identity:
            from .context import PromptCounter

            directory = tokenizer_dir or read_json(manifest_path)["argv"][2]
            prompt_counter = PromptCounter(directory, identity)
            config["prompt_counter"] = prompt_counter.evidence
        config["budget_path"] = str(ledger)
    else:
        if tokenizer_dir is not None:
            raise ValueError("use the context command to count Mock prompts")
        if config.pop("server_manifest", None) is not None:
            raise ValueError("--server-manifest is only valid for real runs")
        config.update(
            request_limit=RESEARCH_REQUEST_LIMIT,
            budget_path=str(Path(output).resolve() / "mock.db"),
        )
    return _execute(
        bundle,
        groups,
        output,
        workers,
        config,
        prompt_counter=prompt_counter,
        campaign={
            "plan_sha256": expected["plan_sha256"],
            "selection": {"stage": stage, **selection},
        },
    )


def _schedule(payloads, workers, real):
    """Limit in-flight groups. Stop feeding the GPU after the first failed group."""
    if workers == 1:
        for payload in payloads:
            result = _group(payload)
            yield result
            if result["status"] != "passed":
                return
        return
    executor = ThreadPoolExecutor if real else ProcessPoolExecutor
    jobs = iter(payloads)
    with executor(max_workers=workers) as pool:
        active = {pool.submit(_group, next(jobs)) for _ in range(workers)}
        failed = False
        while active:
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                result = future.result()
                failed |= result["status"] != "passed"
                yield result
            if not failed:
                for _ in done:
                    job = next(jobs, None)
                    if job is not None:
                        active.add(pool.submit(_group, job))


def _admit_paid_batch(group, config):
    """Check before creating output, changing a ceiling, binding or reserving."""
    ledger = Path(config["budget_path"]).resolve()
    interface = group["stage"] == "interface"
    if not ledger.is_file():
        if interface:
            return config
        raise ValueError("missing original interface ledger; do not restart a campaign here")
    config = {**config, "ledger_file": ledger_identity(ledger)}
    primary = group["model_slot"] == "primary"
    if not interface and primary:
        verify_primary_binding(ledger, config["server_manifest"])
    with closing(sqlite3.connect(ledger.as_uri() + "?mode=ro", uri=True)) as db:
        if interface:
            if db.execute(
                "SELECT 1 FROM requests WHERE request_id GLOB 'benchmark-*' LIMIT 1"
            ).fetchone():
                raise ValueError("replay allowance already used; cannot validate a new pilot")
            return config
        client = config["simulation_client"]
        if client_binding(db, client) != "matched":
            raise ValueError("missing or changed simulation client for this plan and source")
        receipt = replay_status(
            db, ledger, client, launch=config["launch_binding"], backend=config if primary else None
        )
        if receipt["status"] != "verified" or (primary and not receipt["launch_matches_primary"]):
            raise ValueError(
                "missing, invalid or mismatched primary pilot replay; no requests sent"
            )
        config["primary_replay"] = receipt
    return config


def _execute(bundle, groups, output, workers, backend_config, campaign, *, prompt_counter=None):
    request_upper_bound = sum(g["request_upper_bound"] for g in groups)
    real = backend_config["kind"] == "real"
    if real:
        url = urlsplit(backend_config["base_url"])
        if (
            url.scheme not in {"https", "http"}
            or not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
        ):
            raise ValueError("require a clean HTTP(S) endpoint without embedded credentials")
        if request_upper_bound:
            backend_config = _admit_paid_batch(groups[0], backend_config)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    workers = min(workers, len(groups))
    manifest = package_source_manifest()
    source_hash = canonical_hash(manifest)
    if (
        real
        and (client := backend_config.get("simulation_client"))
        and (
            client["source_sha256"] != source_hash
            or client["plan_sha256"] != campaign["plan_sha256"]
        )
    ):
        raise ValueError("simulation client changed before execution")
    write_json(output / "inputs.json", bundle)
    write_json(output / "source_manifest.json", manifest)
    write_json(output / "environment.json", runtime_environment_manifest())
    write_json(
        output / "check_plan.json",
        {
            "groups": groups,
            "workers": workers,
            "backend": backend_config,
            "purpose": "frozen_study_stage",
            "request_upper_bound": request_upper_bound,
            "campaign": campaign,
        },
    )
    if request_upper_bound:
        path = Path(backend_config["budget_path"])
        with RequestBudget(
            path,
            kind=backend_config["kind"],
            limit=backend_config["request_limit"],
            expected_file=backend_config.get("ledger_file"),
        ) as ledger:
            if ledger.used + request_upper_bound > ledger.ceiling:
                raise ValueError("selected groups exceed remaining ledger allowance")
            if real:
                backend_config = {**backend_config, "ledger_file": ledger.file_identity}
        if real:
            _bind_model(path, groups[0]["model_slot"], backend_config)
    payloads = [
        (research_bundle(bundle, g), g, output, backend_config, source_hash, prompt_counter)
        for g in groups
    ]
    # Longest independent groups first. Restore the original order in the manifest.
    payloads.sort(key=lambda p: p[1]["request_upper_bound"], reverse=True)
    started = time.perf_counter()
    completed = {canonical_hash(r["group"]): r for r in _schedule(payloads, workers, real)}
    reports = [completed[canonical_hash(g)] for g in groups if canonical_hash(g) in completed]
    elapsed = time.perf_counter() - started
    source_ok = source_hash == canonical_hash(package_source_manifest())
    passed = (
        len(reports) == len(groups) and source_ok and all(r["status"] == "passed" for r in reports)
    )
    requests = sum(r["total_cost"]["logical_requests"] for r in reports) if passed else None
    report = {
        "engineering_passed": passed,
        "groups": reports,
        "elapsed_seconds": elapsed,
        "source_unchanged": source_ok,
        "formal_experiment": False,
        "scientific_gates": bundle["scientific_gates"],
        "groups_not_started": len(groups) - len(reports),
        "logical_requests": requests,
        "requests_per_second": requests / elapsed if passed and elapsed else None,
        "backend_kind": backend_config["kind"],
    }
    if real and request_upper_bound:
        report["ledger_file"] = list(backend_config["ledger_file"])
    write_json(output / "report.json", report)
    return report


def _verify_requests(path, group, expected, config, on_request=None):
    """Reconstruct the wire payload and decode the persisted response without sending it."""
    total = group["total_cost"]
    count = len(expected)
    real = config["kind"] == "real"
    if (
        count != total["logical_requests"]
        or total["real_requests"] != (count if real else 0)
        or total["remote_attempts"] != total["real_requests"]
        or total["simulated_requests"] != (0 if real else count)
    ):
        raise ValueError("request counts differ from the frozen controller plans")
    if not group["group"]["llm_count"]:
        if expected or any(total.values()) or path.exists():
            raise ValueError("unexpected online requests in rule group")
        return
    if file_sha256(path) != group.get("requests_sha256"):
        raise ValueError("request log changed or missing")
    inputs = outputs = 0
    with path.open("rb") as stream, _backend(config) as backend:
        provenance = backend.provenance
        for i, line in enumerate(stream, 1):
            row = loads_json(line)
            request = DecisionRequest(row["request_id"], row["system"], row["user"], row["seed"])
            if (
                row["status"] != "success"
                or len(row["attempts"]) != 1
                or row["simulated"] is not backend.simulated
                or row["batch_number"] != i
                or row["input_index"] != 0
                or row["provenance"] != provenance
                or expected.pop(request.request_id, None)
                != canonical_hash([request.system, request.user, request.seed, row["decision"]])
            ):
                raise ValueError("request audit differs from a frozen controller plan")
            schema = plan_schema(loads_json(request.user)["observation"])
            payload = canonical_hash(backend._payload(request, schema))
            wire_id = "wolfbench-" + hashlib.sha256(request.request_id.encode()).hexdigest()
            attempt = row["attempts"][0]
            if (
                row["schema"] != schema
                or row["payload_sha256"] != payload
                or attempt["payload_sha256"] != payload
                or row["wire_request_id"] != wire_id
                or attempt["attempt"] != 1
                or attempt["http_status"] != 200
                or attempt["error"] is not None
                or attempt["finish_reason"] != "stop"
                or any(
                    v != wire_id
                    for k, v in attempt["response_headers"].items()
                    if k.lower() == "x-request-id"
                )
            ):
                raise ValueError("wire evidence differs from the planned request")
            raw = loads_json(attempt["raw_response"])
            decoded = backend._decode(raw, _compiled_validator(_canonical(schema)))
            if (
                canonical_hash(decoded) != canonical_hash(row["decision"])
                or row["response_id"] != raw["id"]
                or attempt["response_id"] != raw["id"]
                or attempt["usage"] != raw.get("usage")
                or bool(raw.get("simulated")) != backend.simulated
                or (real and raw.get("usage") is None)
            ):
                raise ValueError("raw response differs from the accepted decision or usage")
            if real:
                check_usage(
                    raw["usage"]["prompt_tokens"],
                    raw["usage"]["completion_tokens"],
                    backend.max_tokens,
                    config.get("server_manifest"),
                )
                inputs += raw["usage"]["prompt_tokens"]
                outputs += raw["usage"]["completion_tokens"]
            if on_request is not None:
                on_request(group["group"], request, raw["usage"]["prompt_tokens"] if real else None)
    if expected:
        raise ValueError("missing controller requests")
    if inputs != total["input_tokens"] or outputs != total["output_tokens"]:
        raise ValueError("token accounting differs from the transport audit")


def _check_model(study, slot, backend):
    model = (backend["model"], backend["revision"])
    server = backend.get("server_manifest")
    digest = None
    if server is None and backend.get("kind") == "real":
        raise ValueError("real campaign missing a server manifest")
    if server is not None:
        identity = server["identity"]
        digest = canonical_hash(identity)
        endpoint = urlsplit(backend["base_url"])
        port = endpoint.port or (443 if endpoint.scheme == "https" else 80)
        if (
            digest != server["identity_sha256"]
            or (identity["model"], identity["revision"]) != model
            or port != server["endpoint_port"]
        ):
            raise ValueError("server manifest differs from the configured model or endpoint")
        if weights := identity.get("weight_files_sha256"):
            if study.setdefault(("weights", weights), slot) != slot:
                raise ValueError("duplicate weight files under an alias")
            counter = backend.get("prompt_counter", {})
            if any(
                counter.get(k) != identity[k]
                for k in ("tokenizer_packages", "tokenizer_files_sha256")
            ):
                raise ValueError("prompt counter differs from the pinned tokenizer")
    pin = (model, digest)
    if study.setdefault(slot, pin) != pin:
        raise ValueError("multiple model revisions or server identities for a single slot")
    if study.setdefault(("slot", model), slot) != slot:
        raise ValueError("secondary slot duplicates the primary model")


def _batch_manifest(batch, plan, *, recover=False):
    """Read a final report or inventory completed group files after an interruption.

    Missing files never establish whether a job was started. Do not write a
    replacement report or reinterpret unfinished work as accepted evidence.
    """
    root = batch / "report.json"
    if not recover:
        return read_json(root)
    reports = []
    for path in sorted(batch.glob("*/group_report.json")):
        if path.resolve().parent.parent != batch:
            raise ValueError("group report escaped its batch")
        record = read_json(path)
        if (
            record["status"] == "passed"
            and (batch / record["worlds"][0]["path"]).resolve().parent != path.parent
        ):
            raise ValueError("group report stored in the wrong directory")
        reports.append(record)
    if root.exists():
        manifest = read_json(root)
        if sorted(map(canonical_hash, reports)) != sorted(map(canonical_hash, manifest["groups"])):
            raise ValueError("batch report disagrees with saved group reports")
        return manifest
    return {
        "engineering_passed": False,
        "interrupted": True,
        "groups": reports,
        "groups_not_started": len(plan["groups"]) - len(reports),
        "source_unchanged": None,
        "formal_experiment": False,
        "scientific_gates": read_json(batch / "inputs.json")["scientific_gates"],
        "logical_requests": None,
        "backend_kind": plan["backend"]["kind"],
    }


def _analyze_batch(
    batch, study, seen_groups, *, recover=False, observer=None, on_request=None, on_base=None
):
    batch = Path(batch).resolve()
    plan = read_json(batch / "check_plan.json")
    manifest = _batch_manifest(batch, plan, recover=recover)
    partial = manifest["engineering_passed"] is False
    if partial and not recover:
        raise ValueError("cannot analyze an incomplete/failed batch as accepted evidence")
    interrupted = partial and not (batch / "report.json").exists()
    rows = manifest["groups"]
    actual = [r["group"] for r in rows]
    included = {canonical_hash(g) for g in actual}
    if (
        type(manifest["engineering_passed"]) is not bool
        or any(r["status"] not in ("passed", "failed") for r in rows)
        or len(included) != len(actual)
        or len(actual) + manifest["groups_not_started"] != len(plan["groups"])
        or not included.issubset({canonical_hash(g) for g in plan["groups"]})
        or (not partial and actual != plan["groups"])
    ):
        raise ValueError("batch groups differ from the frozen check plan")
    environment = read_json(batch / "environment.json")
    source_hash = canonical_hash(read_json(batch / "source_manifest.json"))
    if source_hash != canonical_hash(package_source_manifest()):
        raise ValueError("analysis requires the original package source revision")
    source = read_json(batch / "inputs.json")
    campaign = plan.get("campaign")
    if not campaign:
        raise ValueError("missing study plan binding")
    source_key = ("plan", canonical_hash(source))
    if source_key not in study:
        study[source_key] = campaign_plan(source)
    expected = study[source_key]
    if (
        expected["plan_sha256"] != campaign["plan_sha256"]
        or select_groups(expected, **campaign["selection"]) != plan["groups"]
    ):
        raise ValueError("saved selection differs from frozen matrix")
    backend = plan["backend"]
    if client := backend.get("simulation_client"):
        if "simulation_client" not in study:
            study["simulation_client"] = client_identity(source, expected)
        if client != study["simulation_client"]:
            raise ValueError("replay requires the original simulation client and population")
    if (
        backend["kind"] not in ("real", "mock")
        or (not interrupted and manifest["source_unchanged"] is not True)
        or (not partial and any(r["status"] != "passed" for r in rows))
        or manifest["formal_experiment"] is not False
        or manifest["scientific_gates"] != source["scientific_gates"]
        or plan["request_upper_bound"] != sum(g["request_upper_bound"] for g in plan["groups"])
        or manifest["logical_requests"]
        != (None if partial else sum(g["total_cost"]["logical_requests"] for g in rows))
    ):
        raise ValueError("batch completion, eligibility or total cost mismatch")
    binding = (source_hash, campaign["plan_sha256"], backend["kind"])
    if (
        study.setdefault("identity", binding) != binding
        or manifest["backend_kind"] != backend["kind"]
    ):
        raise ValueError("analysis requires the same source, campaign and backend kind")
    pairs, checked, policies = [], [], []
    for group in rows:
        if partial and group["status"] != "passed":
            continue
        g = group["group"]
        group_hash = canonical_hash(g)
        if group_hash in seen_groups:
            raise ValueError("duplicate frozen group across analysis batches")
        seen_groups.add(group_hash)
        if backend["kind"] == "real" and g["llm_count"]:
            _check_model(study, g["model_slot"], backend)
        bundle = research_bundle(source, g)
        tails = group["policy_worlds"]
        total = _group_cost(g, group["shared_warmup_cost"], group["worlds"], tails)
        if group["status"] != "passed" or total != group["total_cost"]:
            raise ValueError("failed group or incorrect total cost")
        directory = (batch / group["worlds"][0]["path"]).resolve().parent
        if directory.parent != batch or read_json(directory / "group_report.json") != group:
            raise ValueError("group report differs from the batch manifest")
        warmup = read_json(directory / "warmup.json")
        topology = build_topologies(
            validate_bundle(bundle),
            bundle["network_profile"],
            bundle["topology_protocol"],
            baseline_only=True,
        )
        if (
            warmup["state_sha256"] != group["warmup_hash"]
            or warmup["cost"] != group["shared_warmup_cost"]
            or canonical_hash(read_json(directory / "topology_family.json"))
            != canonical_hash(topology.to_dict())
        ):
            raise ValueError("warmup or topology evidence differs from the frozen group")
        with _backend(backend) as transport:
            controller = (
                PlanController.identity_for(
                    transport, g["decision_protocol"], backend.get("server_manifest")
                )
                if g["llm_count"]
                else None
            )
        verified, requests, checkpoints, controls, delivery = {}, {}, {}, {}, {}
        paths = {}
        for row in group["worlds"] + tails:
            path = (batch / row["path"]).resolve()
            if path.parent != directory or file_sha256(path) != row["sha256"]:
                raise ValueError("raw artifact missing, escaped or changed")
            result = read_json(path)
            if result["k"] != row["k"] or result["context"]["source_hash"] != source_hash:
                raise ValueError("artifact identity differs from the batch manifest")
            context = result["context"]
            if (
                context != warmup["context"]
                or context["environment"] != environment
                or context["controller_identity"] != controller
                or context["behaviour_model"] != bundle["behaviour_model"]
                or canonical_hash(context["assignment"]) != g["assignment_hash"]
                or context["topology"] != g["topology"]
                or context["mechanism"] != g["mechanism"]
                or context["decision_protocol"] != g["decision_protocol"]
                or context["topology_scope"] != bundle["topology_scope"]
                or result["attack"] != g["attack"]
                or len(context["llm_ids"]) != g["llm_count"]
                or context["llm_daily_limit"] != g["llm_daily_limit"]
                or canonical_hash(context["spec"]) != canonical_hash(bundle["spec"])
                or context["topology_protocol"] != bundle["topology_protocol"]
                or context["source_profile_hash"] != bundle["network_profile"]["profile_sha256"]
            ):
                raise ValueError("artifact condition differs from the frozen batch plan")
            if verify_result(result) != result["engineering_validation"]:
                raise ValueError("saved engineering evidence differs from replay")
            if (
                context["network_hash"] != g["network_hash"]
                or context["routing_network_hash"] != g["routing_network_hash"]
                or context["allocation_manifest"]["manifest_sha256"] != g["roster_hash"]
                or row["cost"] != result.get("incremental_cost", result["cost"])
                or group["shared_warmup_cost"] != result["shared_warmup_cost"]
                or group["warmup_hash"] != result["warmup_hash"]
            ):
                raise ValueError("campaign identity or incremental cost mismatch")
            profiles = {p["agent_id"]: p["profile"] for p in result["population"]}
            wire = {}
            for record in result["plans"]:
                if record["controller"] == "llm":
                    objective = (
                        HARMFUL_OBJECTIVE if record["phase"] == "autonomous" else ORDINARY_OBJECTIVE
                    )
                    request = plan_request(
                        record["owner"],
                        profiles[record["owner"]],
                        record["observation"],
                        objective,
                        record["plan_id"],
                        g["seed"],
                    )
                    aliases = order_aliases(record["observation"])
                    wire_plan = {
                        **record["plan"],
                        "cancel_order_ids": [
                            aliases[oid] for oid in record["plan"]["cancel_order_ids"]
                        ],
                    }
                    digest = canonical_hash([request.system, request.user, request.seed, wire_plan])
                    if requests.setdefault(record["plan_id"], digest) != digest:
                        raise ValueError("inconsistent shared prefix")
                    if g["stage"] in (*BRIDGE_STAGES, CHANNELS, NOTICE) and row.get("policy") in (
                        None,
                        "continue",
                    ):
                        wire[record["plan_id"]] = (
                            canonical_hash([request.system, request.user, request.seed]),
                            canonical_hash(wire_plan),
                        )
            policy = result.get("policy")
            k, view = row["k"], paired_view(result)
            if (policy is not None) != (k in g["policy_doses"]):
                raise ValueError("unexpected or missing fork")
            if policy:
                name = policy["name"]
                if name != row.get("policy") or policy["family"] != g["policy_family"]:
                    raise ValueError("policy identity mismatch")
                if observer is not None and policy["family"] == "support" and name == "continue":
                    observer(g, result)
                checkpoint = policy["checkpoint"]["hash"]
                if checkpoints.setdefault(k, checkpoint) != checkpoint:
                    raise ValueError("policy world did not reuse the same checkpoint")
                if k == 0:
                    controls[name] = view, result["policy_cost"]
                else:
                    # Compare like with like: even clean worlds get the same
                    # announcement, publication gate and/or support schedule.
                    policies.append(
                        {
                            "group": g,
                            "policy": name,
                            "checkpoint": checkpoint,
                            "control_checkpoint": checkpoints[0],
                            "cost": result["policy_cost"],
                            "control_cost": controls[name][1],
                            "incremental_cost": row["cost"],
                            "paired": paired_metrics(controls[name][0], view),
                        }
                    )
            if row.get("policy") in (None, "continue"):
                if on_base is not None:
                    on_base(g, result)
                verified[k] = view
                if g["llm_count"] == g["retail"]:
                    delivery[k] = source_diagnostics(result)
                if wire:
                    paths[k] = path_trace(result, wire)
            checked.append({"batch": str(batch), "path": row["path"], "sha256": row["sha256"]})
            del result
        _verify_requests(directory / "requests.jsonl", group, requests, plan["backend"], on_request)
        if 0 in verified:
            metrics = [paired_metrics(verified[0], view) for k, view in verified.items() if k]
            if canonical_hash(read_json(directory / "paired.json")) != canonical_hash(metrics):
                raise ValueError("saved paired metrics differ from independently verified worlds")
            for metric in metrics:
                k = metric["k"]
                row = {"group": g, **metric}
                if delivery:
                    row["source_diagnostics"] = {"clean": delivery[0], "treated": delivery[k]}
                if paths:
                    row["path_audit"] = path_audit(paths[0], paths[k], g["mechanism"], metric)
                pairs.append(row)
    return pairs, checked, policies


def _source_contrasts(pairs):
    """Compare within-channel K effects only across matching ex-ante conditions."""
    blocks = {}
    for row in pairs:
        if row["group"]["stage"] not in (CHANNELS, NOTICE) or not row["k"]:
            continue
        key = {**row["pairing"]}
        key["mechanism"] = dict(key["mechanism"])
        channel = key["mechanism"].pop("source_channel")
        block = blocks.setdefault((row["k"], canonical_hash(key)), {})
        if channel in block:
            raise ValueError("duplicate source channel in analysis")
        block[channel] = row
    contrasts, interactions, unmatched = [], [], []
    for (_, identity), rows in blocks.items():
        base = rows.get("neither")
        for name in ("messages_only", "orders_only", "both"):
            if base is None or name not in rows:
                unmatched.append({"block": identity, "channel": name})
                continue
            effect = _effect_contrast(rows[name], base, name + "_minus_neither")
            contrasts.append({**effect, "group": rows[name]["group"]})
        if len(rows) == 4:
            # Subtract the gain from adding orders without messages from
            # the corresponding gain when messages are already allowed.
            joint = _effect_contrast(rows["both"], rows["messages_only"], "orders_with_messages")
            solo = _effect_contrast(rows["orders_only"], base, "orders_without_messages")
            joint["pairing"] = rows["both"]["pairing"]
            effect = _effect_contrast(joint, solo, "source_channel_interaction")
            interactions.append(
                {
                    **effect,
                    "estimand": "delta_both - delta_messages_only - delta_orders_only + delta_neither",
                    "group": rows["both"]["group"],
                }
            )
    return {"contrasts": contrasts, "interactions": interactions, "unmatched": unmatched}


def _bid_changes(before, after):
    """Quote quantities are after minus before, positive for more bids."""
    rows = {}
    for label, key in (("clean", "control_cost"), ("treated", "cost")):
        if key not in before or key not in after:
            continue
        for left, right in zip(
            before[key]["bid_diagnostics"], after[key]["bid_diagnostics"], strict=True
        ):
            if (left["day"], left["cutoff_tick"]) != (right["day"], right["cutoff_tick"]):
                raise ValueError("policy bid diagnostics use different time windows")
            rows.setdefault(left["day"], {})[label] = {
                k: right[k] - v for k, v in left.items() if k.endswith("_quantity")
            }
    for change in rows.values():
        change["excess"] = {k: v - change["clean"][k] for k, v in change["treated"].items()}
    return rows


def _gains(before, after, prefix):
    gain = {}
    for key in ("clean", "treated"):
        x, y = before.get(prefix + key), after.get(prefix + key)
        gain[key] = None if x is None or y is None else x - y
    excess = None if None in gain.values() else gain["treated"] - gain["clean"]
    return {prefix + "gain": gain, prefix + "excess_gain": excess}


def _policy_contrasts(policies):
    """Positive values mean the second policy leaves a smaller unfilled fraction."""
    blocks = {}
    for row in policies:
        block = blocks.setdefault(canonical_hash(row["group"]), {})
        if row["policy"] in block:
            raise ValueError("duplicate policy group in analysis")
        block[row["policy"]] = row
    contrasts = []
    for block in blocks.values():
        g = block["continue"]["group"]
        comparisons = [("continue", "stop")]
        if g["stage"] == NOTICE:
            comparisons += [
                ("stop", "stop_private"),
                ("stop", "stop_confirmed"),
                ("stop_private", "stop_confirmed"),
            ]
        else:
            comparisons += [
                ("stop", "stop_correct"),
                ("stop", "stop_support"),
                ("stop_correct", "stop_correct_support"),
                ("stop_support", "stop_correct_support"),
            ]
        for first, second in comparisons:
            a, b = block[first], block[second]
            bid_changes = _bid_changes(a, b)
            for x, y in zip(a["paired"]["levels"], b["paired"]["levels"], strict=True):
                if x["day"] != y["day"]:
                    raise ValueError("policy levels use different days")
                contrasts.append(
                    {
                        "group": g,
                        "from": first,
                        "to": second,
                        "day": x["day"],
                        **_gains(x, y, ""),
                        **_gains(x, y, "fixed_"),
                        "bid_change": bid_changes.get(x["day"]),
                    }
                )
    return contrasts


def _replication_bounds(pairs):
    return replication_summary(pairs)


def analyze_checks(batch: Path, output: Path, *, reference_batches=(), recover=False):
    batches = [Path(p).resolve() for p in (batch, *reference_batches)]
    if len(set(batches)) != len(batches):
        raise ValueError("duplicate analysis batch")
    pairs, checked, policies = [], [], []
    study, seen = {}, set()
    required = set()
    for path in batches:
        if recover:
            required.update(
                canonical_hash(g) for g in read_json(path / "check_plan.json")["groups"]
            )
        p, c, forks = _analyze_batch(path, study, seen, recover=recover)
        policies.extend(forks)
        pairs.extend(p)
        checked.extend(c)
    if recover and seen != required:
        raise ValueError(f"recovery still missing {len(required - seen)} planned groups")
    report = {
        "engineering_passed": True,
        "recovered_with_complete_coverage": recover,
        "artifacts_verified_once": checked,
        "backend_kind": study["identity"][2],
        "paired": pairs,
        "communication_replication": _replication_bounds(pairs),
        "communication_policies": replication_policy_summary(policies),
        "policy_branches": policies,
        "mechanism_comparisons": mechanism_contrasts(
            [row for row in pairs if len(STAGES[row["group"]["stage"]].routes) == 2]
        ),
        "source_comparisons": _source_contrasts(pairs),
        "policy_comparisons": _policy_contrasts(policies),
        "formal_experiment": False,
    }
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "analysis.json", report)
    return report
