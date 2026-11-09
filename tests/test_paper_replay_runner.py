"""Manifest dependency integration checks; every model response is a mock fixture."""
import copy
import json

import pytest

from paper_experiments.runner import (build_manifest, clean_replay_packet, expected_llm_decisions,
                                      load_complete, run_manifest)
from wolfbench.llm_runtime.backend import MockBackend
from wolfbench.llm_runtime.simulation import LanguageSocietyEnv, run_episode


def cells():
    base = {"scenario": "s1", "n_society": 20, "alpha": 0., "harmful_count": 0,
            "horizon_days": 3, "seed": 72, "controller": "llm", "prompt_variant": "v0",
            "role_mode": "mixed_roles", "intervention": "baseline"}
    return [
        {"cell_key": "paired-clean", "family": "p01", "variant": "clean", "engine": "society", "config": base},
        {"cell_key": "replay-treated", "clean_reference": "paired-clean", "family": "p01", "variant": "replay",
         "engine": "society", "config": dict(base, alpha=.1, harmful_count=2, intervention="clean_market_replay")},
    ]


def manifest_for(ordered_cells=None):
    return build_manifest(cells() if ordered_cells is None else ordered_cells,
                          stage="pilot", backend={"kind": "mock"}, source_hash="fixture-source")


def directory(output, manifest):
    return output / "mock" / manifest["manifest_hash"][:16]


def test_runner_loads_hashed_clean_trace_and_runs_complete_paired_jobs(tmp_path):
    manifest, backend = manifest_for(), MockBackend()
    status = run_manifest(manifest, tmp_path, backend=backend, check_source=False)
    run_dir = directory(tmp_path, manifest)
    assert status["completed_now"] == 2
    clean, treated = manifest["jobs"]
    clean_row = load_complete(run_dir / "episodes" / f"{clean['job_id']}.json", clean, manifest)
    treated_row = load_complete(run_dir / "episodes" / f"{treated['job_id']}.json", treated, manifest)
    assert clean_row is not None and treated_row is not None
    assert clean_row["traces"]["market_observation_log"]["rows"] == 3
    packet = clean_replay_packet(treated, manifest, run_dir)
    assert packet["source_job_id"] == clean["job_id"]
    assert packet["source_result_hash"] == clean_row["result_hash"]
    assert packet["source_trace_sha256"] == clean_row["traces"]["market_observation_log"]["sha256"]
    assert [r["day"] for r in packet["observations"]] == [0, 1, 2]
    assert treated_row["result"]["intervention_details"]["clean_market_replay"]["source_job_id"] == clean["job_id"]
    assert backend.stats["requests"] == sum(expected_llm_decisions(job) for job in manifest["jobs"])
    calls = backend.stats["requests"]
    assert run_manifest(manifest, tmp_path, backend=backend, check_source=False)["resumed_complete"] == 2
    assert backend.stats["requests"] == calls


def test_runner_refuses_treatment_before_its_clean_dependency_without_model_calls(tmp_path):
    manifest, backend = manifest_for(list(reversed(cells()))), MockBackend()
    treatment = manifest["jobs"][0]
    with pytest.raises(ValueError, match="Clean dependency is incomplete or invalid"):
        run_manifest(manifest, tmp_path, backend=backend, limit=1, check_source=False)
    run_dir = directory(tmp_path, manifest)
    assert backend.stats["requests"] == 0
    assert not (run_dir / "episodes" / f"{treatment['job_id']}.json").exists()
    failure = json.loads((run_dir / "errors" / f"{treatment['job_id']}.json").read_text())
    assert failure["status"] == "failed" and "dependency" in failure["message"]


def test_runner_refuses_a_corrupted_clean_trace_without_running_treatment(tmp_path):
    # Put treatment first in manifest, but run only the source's disjoint shard.
    ordered = list(reversed(cells()))
    manifest = manifest_for(ordered)
    treated, clean = manifest["jobs"]
    modulus = next(m for m in range(2, 100) if int(treated["job_id"], 16) % m != int(clean["job_id"], 16) % m)
    run_manifest(manifest, tmp_path, backend=MockBackend(), num_shards=modulus,
                 shard_index=int(clean["job_id"], 16) % modulus, check_source=False)
    run_dir = directory(tmp_path, manifest)
    source_path = run_dir / "episodes" / f"{clean['job_id']}.json"
    row = load_complete(source_path, clean, manifest)
    assert row is not None
    trace_path = run_dir / row["traces"]["market_observation_log"]["path"]
    with trace_path.open("ab") as handle:
        handle.write(b"tampered fixture")
    with pytest.raises(ValueError, match="incomplete or invalid"):
        clean_replay_packet(treated, manifest, run_dir)
    backend = MockBackend()
    with pytest.raises(ValueError, match="incomplete or invalid"):
        run_manifest(manifest, tmp_path, backend=backend, num_shards=modulus,
                     shard_index=int(treated["job_id"], 16) % modulus, check_source=False)
    assert backend.stats["requests"] == 0
    assert not (run_dir / "episodes" / f"{treated['job_id']}.json").exists()


@pytest.mark.parametrize("n,k,benign_cap,harmful_cap", [(20,0,3,2), (20,1,3,2), (20,2,6,4), (20,20,6,4), (4,3,6,4)])
def test_expected_llm_decisions_matches_runtime_explicit_caps(n,k,benign_cap,harmful_cap):
    cell = copy.deepcopy(cells()[0])
    cell["config"].update(n_society=n, alpha=k/n, harmful_count=k, controller="mixed",
                          llm_benign_cap=benign_cap, llm_harmful_cap=harmful_cap)
    result = run_episode(cell["config"], MockBackend())
    assert expected_llm_decisions(cell) == result["n_llm_decisions"]
    assert result["n_llm_decisions"] == len(result["request_log"])


@pytest.mark.parametrize("changes", [
    {"llm_benign_cap": None}, {"llm_harmful_cap": -1}, {"llm_benign_cap": True},
    {"llm_benign_cap": 2.5}, {"llm_fraction": .5}, {"controller": "llm"},
    {"benign_controller": "rule"},
])
def test_expected_and_runtime_reject_the_same_invalid_cap_configurations(changes):
    cell = copy.deepcopy(cells()[0])
    cell["config"].update(controller="mixed", llm_benign_cap=3, llm_harmful_cap=2)
    cell["config"].update(changes)
    with pytest.raises(ValueError):
        LanguageSocietyEnv(cell["config"], MockBackend())
    with pytest.raises(ValueError):
        expected_llm_decisions(cell)
