"""Portable analysis tests; synthetic CPU transport is NOT real model evidence.

The complete rows are produced by the actual runner/runtime. HTTP responses are
injected in memory, never sent to an endpoint, and all outputs stay in tmp_path.
"""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import shutil

import pytest

from paper_experiments import paper_replication_report as reporting
from paper_experiments.runner import atomic_json, build_manifest, canonical, digest, run_manifest
from wolfbench.llm_runtime.backend import HTTPResult, VLLMBackend


def transport(url, body, headers, timeout):
    request = json.loads(body)
    decision = {"orders": [], "message": {"action": "none", "asset": "", "text": "",
                "sentiment": 0, "intensity": 0, "confidence": .5, "source_message_id": ""},
                "memory": "TEST_ONLY CPU fixture"}
    response = {"id": "chatcmpl-" + headers["X-Request-Id"], "model": request["model"],
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": canonical(decision)}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
    return HTTPResult(200, canonical(response).encode(), {"X-Request-Id": headers["X-Request-Id"]})


def cell(k, controller="llm", engine="society", *, n=8, horizon=2, seed=71):
    refs = ([{"section": "watts_null", "variant": "watts"}] if engine == "watts_null" else
            [{"section": "controller", "variant": "all_rule"}] if controller == "rule" else
            [{"section": "s1_curve", "variant": "baseline"}, {"section": "fixed_k", "variant": "baseline"}])
    return {"family": "paper_replication", "variant": engine + "_" + controller,
            "engine": engine, "paper_refs": refs,
            "config": {"scenario": "s1", "n_society": n, "horizon_days": horizon,
                       "harmful_count": k, "alpha": k / n, "seed": seed,
                       "controller": controller, "role_mode": "mixed_roles", "prompt_variant": "v0"}}


@pytest.fixture(scope="module")
def source_template(tmp_path_factory):
    root = tmp_path_factory.mktemp("TEST_ONLY_replication")
    settings = {"kind": "vllm", "model": "TEST_ONLY_CPU_MODEL", "model_revision": "a" * 40,
                "base_url": "http://127.0.0.1:8000/v1", "concurrency": 2,
                "temperature": .7, "max_tokens": 512, "timeout": 10., "retries": 0,
                "api_key_env": "UNUSED_TEST_ENV", "chat_template_kwargs": None}
    cells = [cell(0), cell(2), cell(2, "rule"), cell(2, "rule", "watts_null"), cell(5), cell(6)]
    protocol = {"TEST_ONLY": True, "n_society": 8, "horizon_days": 2}
    manifest = build_manifest(cells, stage="pilot", backend=settings, source_hash="b" * 64, grid=protocol)
    backend = VLLMBackend(settings["model"], model_revision=settings["model_revision"],
                          concurrency=2, temperature=.7, max_tokens=512, request_timeout=10.,
                          retries=0, transport=transport)
    result = run_manifest(manifest, root, backend=backend, limit=4, check_source=False)
    backend.close()
    path = Path(result["run_dir"])
    failed = manifest["jobs"][-1]["job_id"]
    atomic_json(path / "errors" / (failed + ".json"),
                {"status": "failed", "error_type": "TEST_ONLY", "message": "intentional failure fixture"})
    atomic_json(root / "protocol.json", protocol)
    return path, root / "protocol.json"


@pytest.fixture
def source(source_template, tmp_path):
    target = tmp_path / "source"
    shutil.copytree(source_template[0], target)
    return target


def read_json(path):
    return json.loads(Path(path).read_text())


def rewrite_trace(source, row_path, key, mutation):
    row = read_json(row_path)
    desc = row["traces"][key]
    path = source / desc["path"]
    with gzip.open(path, "rt") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    mutation(records)
    with gzip.open(path, "wt") as handle:
        for record in records:
            handle.write(canonical(record) + "\n")
    desc.update(sha256=reporting.sha256_file(path), rows=len(records))
    atomic_json(row_path, row)


def test_wilson_does_not_report_zero_uncertainty_for_three_equal_seeds():
    low, high = reporting.wilson(0, 3)
    assert low == 0 and high == pytest.approx(.5614970318)
    low, high = reporting.wilson(3, 3)
    assert low == pytest.approx(.4385029682) and high == 1
    assert reporting.wilson(0, 0) == (None, None)


def test_actual_runner_rows_all_rule_null_and_partial_are_distinct(source, source_template):
    rows, sensitivity, _ = reporting.read_runs([source], protocol_path=source_template[1])
    assert [row["status"] for row in rows] == ["complete"] * 4 + ["pending", "failed"]
    assert rows[0]["real_llm_confirmed"] is True and rows[0]["llm_calls"] == 16
    assert rows[2]["real_llm_confirmed"] is None and rows[2]["llm_calls"] == 0
    assert rows[3]["engine"] == "watts_null" and rows[3]["trace_audit_pass"] is True
    assert rows[3]["retail_loss_pct_actual_horizon"] is None
    assert rows[0]["requested_hold_rate"] == 1
    assert sensitivity[rows[0]["job_id"]] and not sensitivity[rows[3]["job_id"]]
    for row in rows[4:]:
        assert row["collapse"] is None and row["actual_k"] is None and row["llm_calls"] is None


def test_reused_job_is_one_sample_per_section_and_never_duplicate_cost(source):
    jobs, _, _ = reporting.read_runs([source, source])
    assert len(jobs) == 6 and sum(r["llm_calls"] or 0 for r in jobs) == 32
    rows, pairs = reporting.expand_sections(jobs)
    assert len(rows) == 10
    curves = reporting.summarize(rows)
    main = next(r for r in curves if r["paper_section"] == "s1_curve" and r["k"] == 2)
    assert main["n_eligible"] == 1 and main["alpha"] == .25
    pair = next(r for r in pairs if r["paper_section"] == "s1_curve" and r["planned_k"] == 2)
    assert pair["paired_eligible"] and pair["clean_job_id"] == jobs[0]["job_id"]
    with pytest.raises(ValueError, match="Duplicate independent"):
        reporting.expand_sections([*jobs, jobs[0]])


def test_clean_pairs_require_same_horizon_variant_controller_and_seed(source):
    jobs, _, _ = reporting.read_runs([source])
    sample = deepcopy(jobs[1]); sample["horizon_days"] = 3
    rows, _ = reporting.expand_sections([jobs[0], sample])
    assert all(r["retail_loss_pct_actual_horizon_minus_clean"] is None
               for r in rows if r["planned_k"] == 2)
    sample = deepcopy(jobs[1]); sample["seed"] += 1
    rows, _ = reporting.expand_sections([jobs[0], sample])
    assert all(not r["clean_pair_eligible"] for r in rows if r["planned_k"] == 2)


@pytest.mark.parametrize("mutation", ["missing_request", "wrong_action", "simulated_audit"])
def test_resealed_trace_corruption_is_excluded_not_plotted(source, mutation):
    manifest = read_json(source / "manifest.json")
    path = source / "episodes" / (manifest["jobs"][0]["job_id"] + ".json")
    if mutation == "missing_request":
        rewrite_trace(source, path, "request_log", lambda rows: rows.pop())
    elif mutation == "simulated_audit":
        rewrite_trace(source, path, "backend_audit", lambda rows: rows[0].update(simulated=True))
    else:
        def change(rows):
            rows[0]["raw_decision"]["memory"] = "different executed action"
        rewrite_trace(source, path, "decision_log", change)
    jobs, _, _ = reporting.read_runs([source])
    assert jobs[0]["status"] == "invalid" and not jobs[0]["analysis_eligible"]
    assert jobs[0]["collapse"] is None
    rows, _ = reporting.expand_sections(jobs)
    assert all(r["retail_loss_pct_actual_horizon_minus_clean"] is None
               for r in rows if r["planned_k"] == 2)


def test_null_does_not_use_population_trace_requirements_but_checks_outcome(source):
    manifest = read_json(source / "manifest.json")
    path = source / "episodes" / (manifest["jobs"][3]["job_id"] + ".json")
    row = read_json(path)
    assert not row["traces"]
    row["result"]["audit"]["llm_calls"] = 1
    row["result_hash"] = digest(row["result"])
    atomic_json(path, row)
    jobs, _, _ = reporting.read_runs([source])
    assert jobs[3]["status"] == "invalid"


def test_protocol_rejection_and_non_applicable_single_size_outputs(source, source_template, tmp_path, monkeypatch):
    wrong = tmp_path / "wrong.json"; atomic_json(wrong, {"wrong": True})
    with pytest.raises(ValueError, match="grid_hash"):
        reporting.read_runs([source], protocol_path=wrong)
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    output = tmp_path / "report"
    summary = reporting.report([source], output, protocol_path=source_template[1])
    data = read_json(output / "report.json")
    assert summary["unique_jobs_eligible"] == 4
    assert data["finite_size_fit"] == {"status": "not_identifiable_single_N", "n_society": 8, "nu": None}
    assert data["cross_model_comparison"]["status"] == "pending"
    assert data["legacy_raw_results"]["status"] == "not_applicable_not_imported"
    assert list((output / "figures").glob("*.pdf"))
    assert (output / "threshold_sensitivity.csv").exists()
    assert (output / "crossings.csv").exists() and (output / "crossings.json").exists()
    assert data["coverage_appendix"]["status"] == "verified_protocol_scope"
    assert next(r for r in data["crossings"] if r["paper_section"] == "s1_curve")["status"] == "pending"
    with pytest.raises(ValueError, match="exists"):
        reporting.report([source], output)


def crossing_cells(probabilities):
    return [{"paper_section": "s1_curve", "paper_variant": "baseline", "scenario": "s1",
             "controller": "llm", "engine": "society", "n_society": 20, "horizon_days": 30,
             "k": index, "alpha": index / 20, "collapse_rate": probability,
             "planned_seeds": [1, 2, 3], "eligible_seeds": [1, 2, 3],
             "n_planned": 3, "n_eligible": 3, "complete": 3, "pending": 0, "failed": 0, "invalid": 0}
            for index, probability in enumerate(probabilities)]


@pytest.mark.parametrize("probabilities,status,bracket", [
    ([0, 0, 1/3], "right_censored", None),
    ([2/3, 1, 1], "left_boundary_failed", None),
    ([0, 1/3, 2/3], "observed_crossing", (1, 2)),
    ([0, 2/3, 1/3, 1], "multiple_crossings", None),
    ([0, 1/3, 0, 2/3], "observed_crossing_nonmonotone", (2, 3)),
])
def test_complete_grid_crossing_censoring_and_nonmonotonicity(probabilities, status, bracket):
    row = reporting.crossing_summary(crossing_cells(probabilities))[0]
    assert row["status"] == status and row["grid_complete"]
    assert (row["k_lower"], row["k_upper"]) == (bracket or (None, None))
    assert "nu" not in row and "alpha_c" not in row
    if status == "right_censored":
        assert row["right_censor_k"] == 2 and row["right_censor_alpha"] == .1
    if status == "left_boundary_failed":
        assert row["left_boundary_probability"] == 2/3
    if status == "multiple_crossings":
        assert row["upcrossings"] == 2 and row["downcrossings"] == 1
    if status.endswith("nonmonotone"):
        assert row["nonmonotone_steps"] == 1


@pytest.mark.parametrize("problem,status", [("pending", "pending"), ("failed", "incomplete_failed_or_invalid"),
                                           ("unmatched", "unmatched_seed_grid")])
def test_incomplete_or_unmatched_grid_does_not_publish_an_apparent_crossing(problem, status):
    cells = crossing_cells([0, 1/3, 1])
    if problem == "unmatched":
        cells[-1].update(planned_seeds=[2, 3, 4], eligible_seeds=[2, 3, 4])
    else:
        cells[-1].update(n_eligible=2, eligible_seeds=[1, 2], complete=2)
        cells[-1][problem] = 1
    row = reporting.crossing_summary(cells)[0]
    assert row["status"] == status
    assert row["k_lower"] is None and row["alpha_upper"] is None
    assert row["upcrossings"] is None and row["observed_crossings"] == []


def test_protocol_coverage_preserves_pending_and_not_applicable_without_fabricating_jobs(tmp_path):
    protocol = {"pending": [{"section": "cross_model", "status": "pending_additional_models", "models": ["later-model"]}],
                "not_applicable": [{"section": "finite_size", "reason": "Only one N"}],
                "postprocessing": ["Fixed-N observed crossing/censoring"]}
    path = tmp_path / "protocol.json"; atomic_json(path, protocol)
    appendix = reporting.protocol_coverage_appendix(path, digest(protocol))
    assert appendix["pending"] == protocol["pending"]
    assert appendix["not_applicable"] == protocol["not_applicable"]
    assert appendix["declared_postprocessing"] == protocol["postprocessing"]
    assert appendix["protocol_hash"] == digest(protocol)
    assert "jobs" not in appendix
    with pytest.raises(ValueError, match="grid_hash"):
        reporting.protocol_coverage_appendix(path, "wrong-hash")
    assert reporting.protocol_coverage_appendix(None, None)["status"] == "protocol_not_supplied"
