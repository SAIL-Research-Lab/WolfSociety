"""Bounded independent groups, shared warmup and single-pass artifact auditing."""

from __future__ import annotations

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
from wolfbench.llm.backend import MockBackend, VLLMBackend

from .autonomy import HARMFUL_OBJECTIVE, ORDINARY_OBJECTIVE
from .delivery import source_diagnostics
from .design import validate_bundle
from .interventions import Mechanism
from .llm import (
    LEGACY_REQUEST_LIMIT,
    RESEARCH_REQUEST_LIMIT,
    PlanController,
    RequestBudget,
    hold_fixture,
)
from .matrix import CHANNELS, NOTICE, STAGES, campaign_plan, research_bundle, select_groups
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
    total = {key: sum(cost[key] for cost in costs) for key in warmup}
    if total["logical_requests"] > group["request_upper_bound"]:
        raise ValueError("group exceeded its frozen request bound")
    return total


@contextmanager
def _controller(group, config, audit_path):
    if not group["llm_count"]:
        yield None
        return
    audit = dict(audit_path=audit_path, retain_audit_rows=False)
    if config["kind"] == "mock":
        backend = MockBackend(responder=hold_fixture, **audit)
    else:
        backend = VLLMBackend(
            config["model"],
            config["base_url"],
            model_revision=config["revision"],
            api_key=os.environ.get("VLLM_API_KEY"),
            retries=0,
            concurrency=1,
            temperature=0,
            max_tokens=1536,
            **audit,
        )
    with (
        backend,
        RequestBudget(
            Path(config["budget_path"]), kind=config["kind"], limit=config["request_limit"]
        ) as budget,
    ):
        yield PlanController(backend, budget, decision_protocol=group["decision_protocol"])


def _group(payload):
    bundle, group, output, backend_config, source_hash = payload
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
        with _controller(group, backend_config, audit_path) as controller:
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
            namespace = f"{identifier}/{output.name}"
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
    with closing(sqlite3.connect(path, timeout=30)) as db, db:
        db.execute("BEGIN IMMEDIATE")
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
    if kind == "real":
        if not all(config.get(k) for k in ("model", "revision", "base_url")):
            raise ValueError("real runs require model, revision and base_url")
        config.setdefault("request_limit", LEGACY_REQUEST_LIMIT)
        if config["request_limit"] not in (LEGACY_REQUEST_LIMIT, RESEARCH_REQUEST_LIMIT):
            raise ValueError("use the legacy ceiling or explicitly select the research ceiling")
        root = Path(__file__).resolve().parents[3]
        if not (root / "research/experiment-budget.json").is_file():
            raise ValueError(
                "use an editable checkout for real runs to locate the single study ledger"
            )
        config["budget_path"] = str((root / "runs/campaign-real-requests.db").resolve())
    else:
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


def _execute(bundle, groups, output, workers, backend_config, campaign):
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
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    workers = min(workers, len(groups))
    manifest = package_source_manifest()
    source_hash = canonical_hash(manifest)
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
            path, kind=backend_config["kind"], limit=backend_config["request_limit"]
        ) as ledger:
            if ledger.used + request_upper_bound > ledger.ceiling:
                raise ValueError("selected groups exceed remaining ledger allowance")
        if real:
            _bind_model(path, groups[0]["model_slot"], backend_config)
    payloads = [
        (research_bundle(bundle, g), g, output, backend_config, source_hash) for g in groups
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
    write_json(output / "report.json", report)
    return report


def _verify_requests(path, group, expected, config):
    """Join each unique model plan (including shared prefixes) to its transport record."""
    if not group["group"]["llm_count"]:
        if expected:
            raise ValueError("unexpected online requests in rule group")
        return
    if file_sha256(path) != group.get("requests_sha256"):
        raise ValueError("request log changed or missing")
    if len(expected) != group["total_cost"]["logical_requests"]:
        raise ValueError("duplicate or missing logical requests")
    inputs = outputs = 0
    with path.open("rb") as stream:
        for line in stream:
            row = loads_json(line)
            user = loads_json(row["user"])
            if (
                row["status"] != "success"
                or len(row["attempts"]) != 1
                or row["simulated"] != (config["kind"] == "mock")
                or (
                    config["kind"] == "real"
                    and (
                        row["provenance"]["model"] != config["model"]
                        or row["provenance"]["model_revision"] != config["revision"]
                    )
                )
                or expected.pop(row["request_id"], None)
                != canonical_hash([user["observation"], user["objective"], row["decision"]])
            ):
                raise ValueError("request audit differs from a frozen controller plan")
            if config["kind"] == "real":
                usage = row["attempts"][0]["usage"]
                inputs += usage["prompt_tokens"]
                outputs += usage["completion_tokens"]
    if expected:
        raise ValueError("missing controller requests")
    total = group["total_cost"]
    if inputs != total["input_tokens"] or outputs != total["output_tokens"]:
        raise ValueError("token accounting differs from the transport audit")


def _analyze_batch(batch, study, seen_groups):
    batch = Path(batch).resolve()
    manifest = read_json(batch / "report.json")
    if not manifest["engineering_passed"]:
        raise ValueError("cannot analyze an incomplete/failed batch as accepted evidence")
    plan = read_json(batch / "check_plan.json")
    if [g["group"] for g in manifest["groups"]] != plan["groups"]:
        raise ValueError("batch groups differ from the frozen check plan")
    source_hash = canonical_hash(read_json(batch / "source_manifest.json"))
    source = read_json(batch / "inputs.json")
    campaign = plan.get("campaign")
    if not campaign:
        raise ValueError("missing study plan binding")
    expected = campaign_plan(source)
    if (
        expected["plan_sha256"] != campaign["plan_sha256"]
        or select_groups(expected, **campaign["selection"]) != plan["groups"]
    ):
        raise ValueError("saved selection differs from frozen matrix")
    backend = plan["backend"]
    binding = (source_hash, campaign["plan_sha256"], backend["kind"])
    if (
        study.setdefault("identity", binding) != binding
        or manifest["backend_kind"] != backend["kind"]
    ):
        raise ValueError("analysis requires the same source, campaign and backend kind")
    pairs, checked, policies = [], [], []
    for group in manifest["groups"]:
        g = group["group"]
        group_hash = canonical_hash(g)
        if group_hash in seen_groups:
            raise ValueError("duplicate frozen group across analysis batches")
        seen_groups.add(group_hash)
        if backend["kind"] == "real" and g["llm_count"]:
            identity = (backend["model"], backend["revision"])
            if study.setdefault(g["model_slot"], identity) != identity:
                raise ValueError("multiple model revisions for a single slot")
        bundle = research_bundle(source, g)
        tails = group["policy_worlds"]
        total = _group_cost(g, group["shared_warmup_cost"], group["worlds"], tails)
        if group["status"] != "passed" or total != group["total_cost"]:
            raise ValueError("failed group or incorrect total cost")
        verified, requests, checkpoints, controls, delivery = {}, {}, {}, {}, {}
        for row in group["worlds"] + tails:
            path = (batch / row["path"]).resolve()
            if not path.is_relative_to(batch) or file_sha256(path) != row["sha256"]:
                raise ValueError("raw artifact missing, escaped or changed")
            result = read_json(path)
            if result["k"] != row["k"] or result["context"]["source_hash"] != source_hash:
                raise ValueError("artifact identity differs from the batch manifest")
            context = result["context"]
            if (
                context["topology"] != g["topology"]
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
            verify_result(result)
            if (
                context["network_hash"] != g["network_hash"]
                or context["routing_network_hash"] != g["routing_network_hash"]
                or context["allocation_manifest"]["manifest_sha256"] != g["roster_hash"]
                or row["cost"] != result.get("incremental_cost", result["cost"])
                or group["shared_warmup_cost"] != result["shared_warmup_cost"]
                or group["warmup_hash"] != result["warmup_hash"]
            ):
                raise ValueError("campaign identity or incremental cost mismatch")
            for record in result["plans"]:
                if record["controller"] == "llm":
                    objective = (
                        HARMFUL_OBJECTIVE if record["phase"] == "autonomous" else ORDINARY_OBJECTIVE
                    )
                    digest = canonical_hash([record["observation"], objective, record["plan"]])
                    if requests.setdefault(record["plan_id"], digest) != digest:
                        raise ValueError("inconsistent shared prefix")
            policy = result.get("policy")
            k, view = row["k"], paired_view(result)
            if (policy is not None) != (k in g["policy_doses"]):
                raise ValueError("unexpected or missing fork")
            if policy:
                name = policy["name"]
                if name != row.get("policy") or policy["family"] != g["policy_family"]:
                    raise ValueError("policy identity mismatch")
                checkpoint = policy["checkpoint"]["hash"]
                if checkpoints.setdefault(k, checkpoint) != checkpoint:
                    raise ValueError("policy world did not reuse the same checkpoint")
                if k == 0:
                    controls[name] = view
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
                            "incremental_cost": row["cost"],
                            "paired": paired_metrics(controls[name], view),
                        }
                    )
            if row.get("policy") in (None, "continue"):
                verified[k] = view
                if g["llm_count"] == g["retail"]:
                    delivery[k] = source_diagnostics(result)
            checked.append({"batch": str(batch), "path": row["path"], "sha256": row["sha256"]})
            del result
        _verify_requests(path.parent / "requests.jsonl", group, requests, plan["backend"])
        if 0 in verified:
            for k, view in verified.items():
                if not k:
                    continue
                row = {"group": g, **paired_metrics(verified[0], view)}
                if delivery:
                    row["source_diagnostics"] = {"clean": delivery[0], "treated": delivery[k]}
                pairs.append(row)
    return pairs, checked, policies


def _source_contrasts(pairs):
    """Compare within-channel K effects only across matching ex-ante conditions."""
    blocks = {}
    for row in pairs:
        if row["group"]["stage"] != CHANNELS or not row["k"]:
            continue
        key = {**row["pairing"]}
        key["mechanism"] = dict(key["mechanism"])
        channel = key["mechanism"].pop("source_channel")
        block = blocks.setdefault((row["k"], canonical_hash(key)), {})
        if channel in block:
            raise ValueError("duplicate source channel in analysis")
        block[channel] = row
    contrasts, unmatched = [], []
    for (_, identity), rows in blocks.items():
        base = rows.get("neither")
        for name in ("messages_only", "orders_only", "both"):
            if base is None or name not in rows:
                unmatched.append({"block": identity, "channel": name})
                continue
            effect = _effect_contrast(rows[name], base, name + "_minus_neither")
            contrasts.append({**effect, "group": rows[name]["group"]})
    return {"contrasts": contrasts, "unmatched": unmatched}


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
            for x, y in zip(a["paired"]["levels"], b["paired"]["levels"], strict=True):
                gains = {}
                for key in ("clean", "treated"):
                    gains[key] = None if x[key] is None or y[key] is None else x[key] - y[key]
                contrasts.append(
                    {
                        "group": g,
                        "from": first,
                        "to": second,
                        "day": x["day"],
                        "gain": gains,
                        "excess_gain": None
                        if None in gains.values()
                        else gains["treated"] - gains["clean"],
                    }
                )
    return contrasts


def analyze_checks(batch: Path, output: Path, *, reference_batches=()):
    batches = [Path(p).resolve() for p in (batch, *reference_batches)]
    if len(set(batches)) != len(batches):
        raise ValueError("duplicate analysis batch")
    pairs, checked, policies = [], [], []
    study, seen = {}, set()
    for path in batches:
        p, c, forks = _analyze_batch(path, study, seen)
        policies.extend(forks)
        pairs.extend(p)
        checked.extend(c)
    report = {
        "engineering_passed": True,
        "artifacts_verified_once": checked,
        "backend_kind": study["identity"][2],
        "paired": pairs,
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
