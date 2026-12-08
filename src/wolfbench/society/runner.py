"""Bounded independent groups, shared warmup and single-pass artifact auditing."""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from wolfbench.artifacts import (
    canonical_hash,
    file_sha256,
    package_source_manifest,
    read_json,
    runtime_environment_manifest,
    write_json,
    write_json_zstd,
)
from wolfbench.llm.backend import MockBackend, VLLMBackend

from .autonomy import DecisionProtocol
from .design import group_spec, validate_bundle
from .interventions import Mechanism
from .llm import PlanController, RequestBudget, hold_fixture
from .runtime import SocietyWorld
from .topology import ALL_TOPOLOGIES, build_topologies
from .validation import (
    cognition_contrasts,
    mechanism_contrasts,
    paired_metrics,
    paired_view,
    social_off_graph_checks,
    strategy_contrasts,
    verify_result,
)


def _group(payload):
    bundle, group, output, backend_config, source_hash = payload
    spec = group_spec(bundle, group)
    mechanism = Mechanism(**group["mechanism"])
    protocol = DecisionProtocol(**group["decision_protocol"])
    identifier = (
        f"{group['topology']}-seed{spec.seed}-llm{group['llm_count']}"
        f"-cap{group['llm_daily_limit']}-{group['attack']}-{mechanism.name}-{canonical_hash(group)[:10]}"
    )
    directory = Path(output) / identifier
    directory.mkdir()
    backend, controller = None, None
    started = time.perf_counter()
    records = []
    try:
        if group["llm_count"]:
            kind = backend_config["kind"]
            if kind == "mock":
                backend = MockBackend(
                    responder=hold_fixture,
                    audit_path=directory / "requests.jsonl",
                    retain_audit_rows=False,
                )
            else:
                backend = VLLMBackend(
                    backend_config["model"],
                    backend_config["base_url"],
                    model_revision=backend_config["revision"],
                    retries=0,
                    concurrency=1,
                    temperature=0,
                    max_tokens=2048
                    if protocol.cognition is not None
                    else 1536
                    if protocol.mode == "autonomous"
                    else 256,
                    audit_path=directory / "requests.jsonl",
                    retain_audit_rows=False,
                )
            controller = PlanController(
                backend,
                RequestBudget(Path(backend_config["budget_path"]), kind=kind),
                decision_protocol=protocol.to_dict(),
            )
        family = build_topologies(
            spec,
            bundle["network_profile"],
            bundle["topology_protocol"],
            baseline_only=bundle.get("topology_scope") == "baseline_only",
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
            decision_protocol=protocol.to_dict(),
        )
        if "assignment_hash" in group and group["assignment_hash"] != canonical_hash(
            world.assignment
        ):
            raise ValueError("local allocation differs from the frozen campaign plan")
        if any(k not in world.assignment["k_grid"] for k in group["k_grid"]):
            raise ValueError("K differs from the allocation-specific frozen grid")
        world.warmup(
            controller=controller, namespace=f"{directory.name}/{Path(output).name}/warmup"
        )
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
        for k in group["k_grid"]:
            result = world.branch(
                k,
                attack=group["attack"],
                controller=controller,
                namespace=f"{directory.name}/{Path(output).name}/observation",
            )
            result["engineering_validation"] = verify_result(result)
            path = directory / f"k{k}.json.zst"
            write_json_zstd(path, result)
            records.append(
                {
                    "k": k,
                    "path": str(path.relative_to(Path(output))),
                    "sha256": file_sha256(path),
                    "cost": result["cost"],
                    "timing": result["timing"],
                }
            )
            verified[k] = paired_view(result)
            # Assignment evaluates the next branch before replacing this name.
            # Release the full trajectory now, not after the next world finishes.
            del result
        if 0 in verified:
            write_json(
                directory / "paired.json",
                [paired_metrics(verified[0], result) for result in verified.values()],
            )
        if canonical_hash(package_source_manifest()) != source_hash:
            raise ValueError("source changed during execution")
        record = {
            "status": "passed",
            "group": group,
            "worlds": records,
            "shared_warmup_cost": world.cost,
            "warmup_hash": world.warmup_hash,
            "elapsed_seconds": time.perf_counter() - started,
        }
    except Exception as exc:
        record = {
            "status": "failed",
            "group": group,
            "worlds": records,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "elapsed_seconds": time.perf_counter() - started,
        }
    finally:
        if backend is not None:
            backend.close()
    write_json(directory / "group_report.json", record)
    return record


def run_checks(bundle, groups, output: Path, *, workers=1, backend_config=None):
    spec = validate_bundle(bundle)
    groups = [
        {
            **g,
            "mechanism": Mechanism(**g.get("mechanism", {})).to_dict(),
            "decision_protocol": DecisionProtocol(**g.get("decision_protocol", {})).to_dict(),
        }
        for g in groups
    ]
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("bounded parallelism requires 1..8 workers")
    if not groups or sum(len(g["k_grid"]) for g in groups) > 12:
        raise ValueError(
            "engineering checker accepts 1..12 worlds; do not accidentally start the formal matrix"
        )
    if any(
        k not in spec.k_grid
        for g in groups
        for k in g["k_grid"]
        if g["mechanism"]["attack_allocation"] == "global"
    ):
        raise ValueError("check K must belong to the full frozen grid")
    for group in groups:
        protocol = DecisionProtocol(**group["decision_protocol"])
        protocol.validate_attack(group["attack"])
        if type(group["llm_count"]) is not int or not 0 <= group["llm_count"] <= spec.n_retail:
            raise ValueError("LLM count must be in 0..n_retail")
        if group["llm_daily_limit"] not in (2, 4):
            raise ValueError("LLM daily plan limit must be 2 or 4")
        if bundle.get("topology_scope") == "baseline_only" and group["topology"] != "baseline":
            raise ValueError("baseline-only controller pilot cannot test other topologies")
        if group["llm_count"] and not group["mechanism"]["multi_source_reinforcement"]:
            raise ValueError(
                "formula-only reinforcement ablation cannot be interpreted as an LLM ablation"
            )
        ks = group["k_grid"]
        if (
            not ks
            or any(type(k) is not int or k < 0 for k in ks)
            or sorted(set(ks)) != list(ks)
            or group["topology"] not in ALL_TOPOLOGIES
        ):
            raise ValueError("require an increasing unique K subset and a declared topology")
    if len({canonical_hash(g) for g in groups}) != len(groups):
        raise ValueError("duplicate groups")
    if any(g["llm_count"] for g in groups) and not backend_config:
        raise ValueError("an explicit mock or real backend configuration is required")
    if backend_config and backend_config["kind"] not in {"mock", "real"}:
        raise ValueError("unsupported backend kind")
    request_upper_bound = sum(
        g["llm_count"]
        * g["llm_daily_limit"]
        * (spec.warmup_days + len(g["k_grid"]) * spec.observation_days)
        for g in groups
    )
    if request_upper_bound > 40000:
        raise ValueError(
            "engineering batch exceeds the entire campaign request ceiling; reduce coverage or worlds"
        )
    if backend_config and request_upper_bound:
        if not backend_config.get("budget_path"):
            raise ValueError("all online groups require a persistent shared budget ledger")
        if backend_config["kind"] == "real" and (
            not backend_config.get("model") or not backend_config.get("revision")
        ):
            raise ValueError("real planning requires a pinned model and revision")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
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
            "purpose": "engineering_acceptance_only",
            "request_upper_bound": request_upper_bound,
        },
    )
    payloads = [(bundle, g, str(output), backend_config, source_hash) for g in groups]
    started = time.perf_counter()
    if workers == 1:
        reports = [_group(p) for p in payloads]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(groups))) as executor:
            reports = list(executor.map(_group, payloads))
    report = {
        "engineering_passed": all(r["status"] == "passed" for r in reports),
        "groups": reports,
        "elapsed_seconds": time.perf_counter() - started,
        "source_unchanged": source_hash == canonical_hash(package_source_manifest()),
        "formal_experiment": False,
        "scientific_gates": bundle["scientific_gates"],
    }
    report["engineering_passed"] &= report["source_unchanged"]
    write_json(output / "report.json", report)
    return report


def _analyze_batch(batch):
    batch = Path(batch).resolve()
    manifest = read_json(batch / "report.json")
    if not manifest["engineering_passed"]:
        raise ValueError("cannot analyze an incomplete/failed batch as accepted evidence")
    plan = read_json(batch / "check_plan.json")
    if [g["group"] for g in manifest["groups"]] != plan["groups"]:
        raise ValueError("batch groups differ from the frozen check plan")
    source_hash = canonical_hash(read_json(batch / "source_manifest.json"))
    bundle = read_json(batch / "inputs.json")
    validate_bundle(bundle)
    pairs, checked = [], []
    for group in manifest["groups"]:
        if (
            group["status"] != "passed"
            or [r["k"] for r in group["worlds"]] != group["group"]["k_grid"]
        ):
            raise ValueError("batch omits or duplicates planned worlds")
        verified = {}
        for row in group["worlds"]:
            path = (batch / row["path"]).resolve()
            if not path.is_relative_to(batch) or file_sha256(path) != row["sha256"]:
                raise ValueError("raw artifact missing, escaped or changed")
            result = read_json(path)
            if result["k"] != row["k"] or result["context"]["source_hash"] != source_hash:
                raise ValueError("artifact identity differs from the batch manifest")
            g, context = group["group"], result["context"]
            if (
                context["topology"] != g["topology"]
                or context["mechanism"] != g["mechanism"]
                or context.get("decision_protocol", DecisionProtocol().to_dict())
                != g.get("decision_protocol", DecisionProtocol().to_dict())
                or context.get("topology_scope", "family") != bundle.get("topology_scope", "family")
                or result["attack"] != g["attack"]
                or len(context["llm_ids"]) != g["llm_count"]
                or context["llm_daily_limit"] != g["llm_daily_limit"]
                or canonical_hash(context["spec"])
                != canonical_hash(group_spec(bundle, g).to_dict())
                or context["topology_protocol"] != bundle["topology_protocol"]
                or context["source_profile_hash"] != bundle["network_profile"]["profile_sha256"]
            ):
                raise ValueError("artifact condition differs from the frozen batch plan")
            result["engineering_validation"] = verify_result(result)
            verified[row["k"]] = paired_view(result)
            checked.append({"batch": str(batch), "path": row["path"], "sha256": row["sha256"]})
            del result
        if 0 in verified:
            pairs.extend(
                {"group": group["group"], **paired_metrics(verified[0], r)}
                for r in verified.values()
            )
    return pairs, checked


def analyze_checks(batch: Path, output: Path, *, reference_batches=()):
    batches = [Path(p).resolve() for p in (batch, *reference_batches)]
    if len(set(batches)) != len(batches):
        raise ValueError("duplicate analysis batch")
    pairs, checked = [], []
    for path in batches:
        p, c = _analyze_batch(path)
        pairs.extend(p)
        checked.extend(c)
    report = {
        "engineering_passed": True,
        "artifacts_verified_once": checked,
        "paired": pairs,
        "mechanism_comparisons": mechanism_contrasts(pairs),
        "strategy_comparisons": strategy_contrasts(pairs),
        "cognition_comparisons": cognition_contrasts(pairs),
        "social_off_graph_invariance": social_off_graph_checks(pairs),
        "formal_experiment": False,
    }
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "analysis.json", report)
    return report
