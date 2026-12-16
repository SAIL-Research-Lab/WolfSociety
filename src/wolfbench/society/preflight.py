"""Read-only campaign inventory. Nothing here certifies a live model or research result."""

import platform
import shutil
import sqlite3
import subprocess
from contextlib import closing
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

from wolfbench.artifacts import canonical_hash, package_source_manifest, read_json
from wolfbench.llm.backend import validate_server_manifest

from .llm import LEGACY_REQUEST_LIMIT, RESEARCH_REQUEST_LIMIT
from .matrix import campaign_plan, research_bundle
from .population import build_retail, population_hash
from .replay import launch_binding, replay_status
from .spec import SocietySpec

ROOT = Path(__file__).resolve().parents[3]
LEDGER = ROOT / "runs/campaign-real-requests.db"


def client_identity(bundle, plan):
    """Fingerprint actual controller inputs, including floating-point priors."""
    populations = {}
    for g in plan["groups"]:
        key = g["retail"], g["seed"]
        if key not in populations:
            spec = SocietySpec.from_dict(research_bundle(bundle, g)["spec"])
            populations[key] = population_hash(build_retail(spec, bundle["behaviour_model"]))
    return {
        "plan_sha256": plan["plan_sha256"],
        "source_sha256": canonical_hash(package_source_manifest()),
        "populations": len(populations),
        "population_sha256": canonical_hash(sorted(populations.items())),
        "numpy": version("numpy"),
        "networkx": version("networkx"),
    }


def client_binding(db, client):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='study_clients'").fetchone():
        return "not_recorded"
    row = db.execute(
        "SELECT digest FROM study_clients WHERE plan=? AND source=?",
        (client["plan_sha256"], client["source_sha256"]),
    ).fetchone()
    if row is None:
        return "not_recorded"
    return "matched" if row == (canonical_hash(client),) else "mismatch"


def _ledger_snapshot(path, full, *, inspect=None):
    # Even SQLite mode=ro can touch WAL sidecars. Read a private copy, retaining
    # committed WAL records and refusing any change during the snapshot.
    wal = Path(str(path) + "-wal")
    journal = Path(str(path) + "-journal")

    def fingerprint():
        return tuple(
            (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
            if p.is_file() and (s := p.stat())
            else None
            for p in (path, wal, journal)
        )

    before = fingerprint()
    if before == (None, None, None) and not path.exists() and not path.is_symlink():
        return {
            "status": "missing_unverified",
            "used": None,
            "remaining_at_current_limit": None,
            "remaining_at_authorized_limit": None,
            "full_plan_fits_remaining": None,
        }
    if not before[0] or before[2]:
        raise ValueError("ledger incomplete or in recovery")
    try:
        with TemporaryDirectory() as temp:
            copy = Path(temp) / "ledger.db"
            shutil.copyfile(path, copy)
            if before[1]:
                shutil.copyfile(wal, Path(temp) / "ledger.db-wal")
            if fingerprint() != before:
                raise ValueError("ledger changed during preflight")
            with closing(sqlite3.connect(copy.as_uri() + "?mode=ro", uri=True, timeout=0)) as db:
                if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                    raise ValueError("ledger integrity check failed")
                ceiling, kind, used = db.execute(
                    "SELECT ceiling,kind,used FROM budget WHERE id=1"
                ).fetchone() or (None, None, None)
                count = db.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
                if (
                    kind != "real"
                    or type(used) is not int
                    or type(ceiling) is not int
                    or used != count
                    or not 0 <= used <= ceiling <= RESEARCH_REQUEST_LIMIT
                ):
                    raise ValueError("ledger kind, count or ceiling mismatch")
                replays = db.execute(
                    "SELECT COUNT(*) FROM requests WHERE request_id GLOB 'benchmark-*'"
                ).fetchone()[0]
                if inspect is not None:
                    inspect(db)
                    if fingerprint() != before:
                        raise ValueError("ledger changed during recovery audit")
    except sqlite3.Error as exc:
        raise ValueError("unreadable campaign ledger or unsupported schema") from exc
    remaining = RESEARCH_REQUEST_LIMIT - used
    return {
        "status": "snapshot",
        "used": used,
        "benchmark_reservations": replays,
        "current_limit": ceiling,
        "remaining_at_current_limit": ceiling - used,
        "remaining_at_authorized_limit": remaining,
        "full_plan_fits_remaining": full <= remaining,
    }


def _local_inventory(output_root):
    root = Path(output_root).resolve() if output_root else ROOT / "runs"
    while not root.exists():
        root = root.parent
    if not root.is_dir():
        raise ValueError("output root must be a directory")
    packages = {}
    for name in ("torch", "vllm", "xgrammar", "jsonschema", "zstandard", "transformers"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    gpu = None
    if tool := shutil.which("nvidia-smi"):
        try:
            gpu = subprocess.check_output(
                [tool, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).splitlines()
        except (OSError, subprocess.SubprocessError):
            pass
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "packages": packages,
        "local_gpu_inventory": gpu,
        "disk_free_bytes": shutil.disk_usage(root).free,
        "tools": {name: bool(shutil.which(name)) for name in ("bash", "vllm", "nvidia-smi")},
        "missing_scripts": [
            n
            for n in ("serve_vllm.sh", "benchmark_vllm.sh", "tune_vllm.py")
            if not (ROOT / "scripts" / n).is_file()
        ],
    }


def preflight(
    bundle,
    plan,
    *,
    server_manifest=None,
    model=None,
    revision=None,
    base_url="http://127.0.0.1:8000/v1",
    output_root=None,
):
    """Rebuild the plan and inventory this client, without contacting the service."""
    expected = campaign_plan(bundle)
    if canonical_hash(plan) != canonical_hash(expected):
        raise ValueError("plan differs from frozen inputs or study design")
    budget = expected["budget"]
    if canonical_hash(read_json(ROOT / "research/experiment-budget.json")) != canonical_hash(
        budget
    ):
        raise ValueError("published budget differs from the generated matrix")
    full = budget["proposed_envelope"]
    if full > RESEARCH_REQUEST_LIMIT:
        raise ValueError("full campaign exceeds the authorized ceiling")
    server = None
    if server_manifest is not None:
        server = validate_server_manifest(
            server_manifest, model=model, revision=revision, base_url=base_url
        )
    elif model is not None or revision is not None:
        raise ValueError("model and revision require a server manifest")
    client = client_identity(bundle, plan)
    binding = "missing_unverified"
    replay = {"status": binding, "scope": "primary_only", "secondary_replay_verified": False}
    launch = launch_binding(server_manifest, server, base_url) if server else None

    def inspect(db):
        nonlocal binding, replay
        binding = client_binding(db, client)
        replay = replay_status(db, LEDGER, client, launch=launch)

    ledger = _ledger_snapshot(LEDGER, full, inspect=inspect)
    return {
        "plan_sha256": expected["plan_sha256"],
        "simulation_client": client,
        "client_binding": binding,
        "primary_replay": replay,
        "groups": len(expected["groups"]),
        "budget": {
            "fresh_plan_upper_bound": budget["planned_requests_upper_bound"],
            "fresh_plan_including_reserve": full,
            "default_limit": LEGACY_REQUEST_LIMIT,
            "authorized_limit": RESEARCH_REQUEST_LIMIT,
        },
        "ledger": ledger,
        "local": _local_inventory(output_root),
        "server_manifest": server,
        "scientific_gates": expected["scientific_gates"],
        "unverified": [
            "live_weights_and_tokenizer",
            "prompt_and_generation_limits",
            "gpu_memory_latency_and_throughput",
            *([] if replay.get("launch_matches_primary") else ["primary_replay_invariance"]),
            "secondary_replay_invariance",
            "disk_required_for_remaining_groups",
            "remaining_group_selection",
        ],
        "formal_experiments_started": False,
    }
