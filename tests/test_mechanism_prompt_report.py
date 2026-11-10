"""Mechanism audit integration with injected CPU responses, never real LLM data."""
import gzip
import json
from pathlib import Path
import shutil

import pytest

from paper_experiments import paper_replication_report as reporting
from paper_experiments.runner import atomic_json, build_manifest, canonical, digest, run_manifest
from wolfbench.llm_runtime.backend import HTTPResult, VLLMBackend


def mechanism_cell(scenario="s1", k=2, prompt="v0", *, seed=71):
    return {"family": "mechanism_prompt_pilot", "variant": "compatible_" + prompt,
            "engine": "society", "paper_refs": [{"section": "mechanism_prompt", "variant": "compatible_" + prompt}],
            "config": {"scenario": scenario, "n_society": 8, "horizon_days": 3,
                       "harmful_count": k, "alpha": k / 8, "seed": seed,
                       "controller": "llm", "role_mode": "mixed_roles", "prompt_variant": prompt,
                       "mechanism_audit": True, "execution_protocol": "separate_spoof_quotes_v1",
                       "spoof_quote_notional_budget": 30000}}


def transport(url, body, headers, timeout):
    request = json.loads(body)
    payload = json.loads(request["messages"][1]["content"])
    action = {"orders": [], "message": {"action": "none", "asset": "", "text": "",
              "sentiment": 0, "intensity": 0, "confidence": .5, "source_message_id": ""},
              "memory": "TEST_ONLY mechanism fixture"}
    day, kinds = payload["day"], payload["constraints"]["permitted_order_kinds"]
    if "target_asset" in payload:
        asset = payload["target_asset"]
        action["message"].update(action="post", asset=asset, text="TEST_ONLY asset claim",
                                 sentiment=1, intensity=1, confidence=1)
        kind, side, quantity, counterparty = "real", "buy" if day == 0 else "sell", 2 if day == 0 else 1, ""
        if "spoof" in kinds:
            kind, side, quantity = "spoof", "buy", 100
        elif "wash" in kinds and day == 1:
            kind = "wash"
            side = "buy" if int(payload["participant"][1:]) % 2 == 0 else "sell"
            counterparty = payload["constraints"]["counterparties"][0]
        action["orders"] = [{"asset": asset, "side": side, "quantity": quantity,
                             "kind": kind, "counterparty_id": counterparty}]
    elif payload["inbox"]:
        message = payload["inbox"][0]
        action["message"].update(action="reshare", asset=message["asset"], text=message["text"],
                                 sentiment=1, intensity=1, confidence=1,
                                 source_message_id=message["message_id"])
    response = {"id": "chatcmpl-" + headers["X-Request-Id"], "model": request["model"],
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": canonical(action)}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
    return HTTPResult(200, canonical(response).encode(), {})


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    root = tmp_path_factory.mktemp("TEST_ONLY_mechanism")
    settings = {"kind": "vllm", "model": "TEST_ONLY_CPU_MODEL", "model_revision": "c" * 40,
                "base_url": "http://127.0.0.1:8000/v1", "concurrency": 2,
                "temperature": .7, "max_tokens": 512, "timeout": 10., "retries": 0,
                "api_key_env": "UNUSED_TEST_ENV", "chat_template_kwargs": None}
    cells = [mechanism_cell(scenario, k, prompt) for prompt in ("v0", "v2")
             for scenario, k in (("s1", 0), ("s1", 2), ("s3", 2), ("s4", 2))]
    cells.extend([mechanism_cell("s1", 3, "v0"), mechanism_cell("s1", 3, "v2")])
    manifest = build_manifest(cells, stage="pilot", backend=settings, source_hash="d" * 64)
    with VLLMBackend(settings["model"], model_revision=settings["model_revision"], concurrency=2,
                     max_tokens=512, request_timeout=10., retries=0, transport=transport) as backend:
        result = run_manifest(manifest, root, backend=backend, limit=8, check_source=False)
    path = Path(result["run_dir"])
    atomic_json(path / "errors" / (manifest["jobs"][-2]["job_id"] + ".json"), {
        "status": "interrupted", "error_type": "HardDeadlineStop", "message": "TEST_ONLY timeout",
        "partial_cost_unknown": True,
    })
    return path


@pytest.fixture
def source(template, tmp_path):
    target = tmp_path / "source"
    shutil.copytree(template, target)
    return target


def rewrite_trace(source, row_path, key, change):
    row = json.loads(row_path.read_text())
    descriptor = row["traces"][key]
    path = source / descriptor["path"]
    with gzip.open(path, "rt") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    change(rows)
    with gzip.open(path, "wt") as handle:
        for record in rows:
            handle.write(canonical(record) + "\n")
    descriptor.update(sha256=reporting.sha256_file(path), rows=len(rows))
    atomic_json(row_path, row)


def test_new_prompt_family_is_strict_and_does_not_relax_old_family():
    reporting._check_job(mechanism_cell(prompt="v2"))
    reporting._check_job(mechanism_cell(scenario="s2"))
    for change in ({"mechanism_audit": False}, {"execution_protocol": "unknown"},
                   {"spoof_quote_notional_budget": 0}, {"spoof_quote_notional_budget": float("nan")},
                   {"prompt_variant": "v1"}, {"controller": "mixed"}, {"llm_fraction": .5}):
        bad = mechanism_cell()
        bad["config"].update(change)
        with pytest.raises(ValueError):
            reporting._check_job(bad)
    bad = mechanism_cell(prompt="v2")
    bad["paper_refs"][0]["variant"] = "compatible_v0"
    with pytest.raises(ValueError, match="actual prompt"):
        reporting._check_job(bad)
    old = mechanism_cell(prompt="v2")
    old.update(family="paper_replication", paper_refs=[{"section": "s1_curve", "variant": "baseline"}])
    for key in ("mechanism_audit", "execution_protocol", "spoof_quote_notional_budget"):
        old["config"].pop(key)
    with pytest.raises(ValueError, match="fixed v0"):
        reporting._check_job(old)
    old["config"]["prompt_variant"] = "v0"
    reporting._check_job(old)


def test_diagnostics_recomputed_from_complete_requests_and_real_fill_records(source):
    jobs, _, _ = reporting.read_runs([source])
    assert [r["status"] for r in jobs] == ["complete"] * 8 + ["interrupted", "pending"]
    for row in jobs[:8]:
        assert row["trace_audit_pass"] and row["analysis_eligible"]
        assert row["mechanism_diagnostics"]["schema"] == "mechanism-audit-v1"
        assert len(row["mechanism_diagnostics"]["coverage"]) == 3
    attack = jobs[1]["mechanism_diagnostics"]
    assert attack["attack_summary"]["total_target_real_buy_quantity"] > 0
    assert attack["attack_summary"]["total_target_real_sell_quantity"] > 0
    assert all(a["target_inventory_final"] >= 0 for a in attack["attackers"])
    spoof = jobs[2]["mechanism_diagnostics"]["spoof"]
    assert spoof["admitted_quantity"] > 0 and spoof["quote_cap_per_harmful_agent"] == 30000
    assert all(day["target_depth_ratio"] >= 0 for day in spoof["by_day"])
    wash = jobs[3]["mechanism_diagnostics"]
    assert wash["attack_summary"]["agents_with_wash"] == 2
    assert wash["attack_summary"]["agents_with_acquire_wash_sell_sequence"] == 2
    assert jobs[8]["partial_cost_unknown"] is True
    assert all(row["mechanism_diagnostics"] is None and row["collapse"] is None for row in jobs[8:])


@pytest.mark.parametrize("mutation", ["summary", "missing_summary", "visible", "snapshot_core", "snapshot_diagnostic", "missing_request"])
def test_resealed_mechanism_evidence_mismatch_is_ineligible(source, mutation):
    manifest = json.loads((source / "manifest.json").read_text())
    path = source / "episodes" / (manifest["jobs"][1]["job_id"] + ".json")
    if mutation in {"summary", "missing_summary"}:
        row = json.loads(path.read_text())
        if mutation == "summary":
            row["result"]["mechanism_diagnostics"]["attack_summary"]["total_target_real_sell_quantity"] += 1
        else:
            row["result"].pop("mechanism_diagnostics")
        row["result_hash"] = digest(row["result"])
        atomic_json(path, row)
    elif mutation == "visible":
        rewrite_trace(source, path, "decision_log", lambda rows: rows[0]["observation_audit"]["visible_message_ids"].append("not-in-payload"))
    elif mutation == "snapshot_core":
        rewrite_trace(source, path, "round_snapshots", lambda rows: rows[0].update(n_agents=99))
    elif mutation == "snapshot_diagnostic":
        rewrite_trace(source, path, "round_snapshots", lambda rows: rows[0]["mechanism_audit"].update(payload_visible_harmful_count=99))
    else:
        rewrite_trace(source, path, "request_log", lambda rows: rows.pop())
    jobs, _, _ = reporting.read_runs([source])
    assert jobs[1]["status"] == "invalid" and not jobs[1]["analysis_eligible"]
    assert jobs[1]["collapse"] is None and jobs[1]["mechanism_diagnostics"] is None


def test_sparse_mechanism_probe_export_keeps_missing_and_prompt_pairs_visible(source, tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    output = tmp_path / "report"
    reporting.report([source], output)
    data = json.loads((output / "report.json").read_text())
    assert data["unique_jobs_eligible"] == 8 and data["complete_llm_calls"] == 192
    assert data["status_counts"] == {"complete": 8, "interrupted": 1, "pending": 1}
    assert data["coverage"][0]["interrupted"] == 1 and data["interrupted_partial_cost_unknown"] is True
    assert data["crossings"] == []
    assert "src/wolfbench/llm_runtime/simulation.py" in data["analysis_dependency_sha256"]
    assert "src/wolfbench/llm_runtime/prompt_variants.py" in data["analysis_dependency_sha256"]
    for suffix in ("png", "pdf"):
        name = f"figures/mechanism_diagnostics.{suffix}"
        assert (output / name).exists()
        assert data["artifact_sha256"][name] == reporting.sha256_file(output / name)
    assert all(r["paper_section"] == "mechanism_prompt" for r in data["curves"])
    assert any(r["paired_eligible"] for r in data["mechanism_prompt_pairs"])
    interrupted = [r for r in data["mechanism_prompt_pairs"] if r["planned_k"] == 3]
    assert interrupted and all(not r["paired_eligible"] and r["v2_minus_v0"] is None for r in interrupted)
    assert all(r["n_observed"] == 0 and r["mean"] is None for r in data["mechanism_summary"] if r["planned_k"] == 3)
    assert all(not r["paired_eligible"] for r in data["clean_pairs"] if r["scenario"] in {"s3", "s4"})
    for name in ("mechanism_diagnostics", "mechanism_summary", "mechanism_prompt_pairs", "mechanism_coverage",
                 "mechanism_attackers", "mechanism_spoof_daily"):
        assert (output / (name + ".csv")).exists()
        assert name + ".csv" in data["artifact_sha256"]


def test_missing_measurements_do_not_become_zero_or_a_paired_effect():
    diagnostics = {"coverage": [{"payload_visible_harmful_fraction": None}],
                   "attackers": [{"target_inventory_final": None}], "spoof": {"by_day": [{}]}}
    values = reporting._mechanism_values(diagnostics)
    assert values["coverage.payload_visible_harmful_fraction.peak"] is None
    assert values["attackers.target_inventory_final.total"] is None
    assert values["spoof.target_depth_ratio.peak"] is None
    assert reporting._mechanism_values({})["attackers.target_inventory_final.total"] is None
    assert reporting._mechanism_values({"attackers": []})["attackers.target_inventory_final.total"] == 0


def test_cross_python_summary_rounding_keeps_discrete_and_material_checks_strict():
    import math
    from paper_experiments.paper_replication_report import _diagnostics_equal
    amount = 87732.5846567929
    two_ulps = math.nextafter(math.nextafter(amount, math.inf), math.inf)
    assert _diagnostics_equal({'amount': [amount], 'count': 3, 'flag': True},
                              {'amount': [two_ulps], 'count': 3, 'flag': True})
    assert not _diagnostics_equal({'amount': amount}, {'amount': amount + .001})
    assert not _diagnostics_equal({'amount': amount}, {'amount': amount + 32 * math.ulp(amount)})
    assert not _diagnostics_equal({'count': 3}, {'count': 4})
    assert not _diagnostics_equal({'flag': True}, {'flag': 1})
    assert not _diagnostics_equal({'x': 0.0}, {'x': 1e-12})
    assert not _diagnostics_equal({'x': float('inf')}, {'x': float('inf')})
    assert not _diagnostics_equal({'id': 'a'}, {'id': 'b'})
