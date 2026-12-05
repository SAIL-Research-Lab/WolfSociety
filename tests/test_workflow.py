"""Integration failures that must not become apparently valid scientific output."""

import gzip
import json
from copy import deepcopy
from dataclasses import asdict

import pytest

from wolfbench.artifacts import file_sha256, loads_json, read_json, write_json
from wolfbench.cli import main
from wolfbench.core.protocol import StudySpec
from wolfbench.core.runtime import DiagnosticProtocol
from wolfbench.workflow import analyze_study, parse_plan, run_study


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "config.json"
    write_json(
        path,
        {
            "schema_version": "diagnostic_plan_v1",
            "purpose": "engineering_diagnostic_only",
            "study": StudySpec(8, 11, 10, (0, 2), 0, "none", 10000, 40, 100).to_dict(),
            "protocol": asdict(DiagnosticProtocol(burn_in=2, attack_stop=7)),
            "seeds": [11, 23],
            "attacks": ["s1", "s2", "s3"],
        },
    )
    return path


@pytest.fixture
def batch(config, tmp_path):
    output = tmp_path / "batch"
    report = run_study(config, output, figures=False)
    assert report["engineering_status"] == "passed"
    return output


@pytest.mark.parametrize("data", ['{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}', '{"x":1e999}'])
def test_json_rejects_ambiguous_or_nonfinite_input(data):
    with pytest.raises(ValueError):
        loads_json(data)


def test_plan_rejects_unsupported_inputs(config):
    base = read_json(config)
    for field, value in (("seeds", [11, 11]), ("attacks", ["s4"]), ("purpose", "formal")):
        plan = {**base, field: value}
        with pytest.raises(ValueError):
            parse_plan(plan)
    bad = deepcopy(base)
    bad["protocol"]["typo"] = True
    with pytest.raises(ValueError):
        parse_plan(bad)


def test_complete_batch_is_reproducible_and_stays_diagnostic(batch, tmp_path):
    report = read_json(batch / "report.json")
    assert report["run_count"] == 12
    assert report["readiness"]["formal_experiments_authorized"] is False
    analysis = analyze_study(batch, tmp_path / "again", figures=False)
    assert analysis["inference_unit"] == "independent_world_seed"
    assert (batch / "analysis/paired_outcomes.csv").read_bytes() == (
        tmp_path / "again/paired_outcomes.csv"
    ).read_bytes()
    with pytest.raises(FileExistsError):
        analyze_study(batch, tmp_path / "again", figures=False)


def test_raw_mutation_blocks_analysis_before_creating_output(batch, tmp_path):
    raw = next((batch / "raw").glob("*.gz"))
    raw.write_bytes(raw.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="invalid run artifact"):
        analyze_study(batch, tmp_path / "bad", figures=False)
    assert not (tmp_path / "bad").exists()


def _rewrite_treated_run(batch, mutate):
    raw = batch / "raw/s1-seed-11-k-2.json.gz"
    value = loads_json(gzip.decompress(raw.read_bytes()))
    mutate(value)
    raw.write_bytes(gzip.compress(json.dumps(value).encode(), mtime=0))
    rows = [loads_json(line) for line in (batch / "runs.jsonl").read_text().splitlines()]
    next(r for r in rows if r["run_id"] == "s1-seed-11-k-2")["sha256"] = file_sha256(raw)
    (batch / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = read_json(batch / "report.json")
    report["ledger_sha256"] = file_sha256(batch / "runs.jsonl")
    (batch / "report.json").write_text(json.dumps(report))


def test_balances_are_replayed_even_if_saved_hashes_are_updated(batch, tmp_path):
    def change(value):
        next(iter(value["final_snapshot"]["accounts"].values()))["cash"] += 1

    _rewrite_treated_run(batch, change)
    with pytest.raises(ValueError, match="replay differs"):
        analyze_study(batch, tmp_path / "bad", figures=False)


@pytest.mark.parametrize("field", ["initial_accounts", "hashes"])
def test_actual_world_is_bound_to_frozen_plan(batch, tmp_path, field):
    def change(value):
        if field == "initial_accounts":
            next(iter(value[field].values()))["cash"] += 1
        else:
            value[field]["study"] = "edited"

    _rewrite_treated_run(batch, change)
    with pytest.raises(ValueError, match="frozen world contents or initial endowments"):
        analyze_study(batch, tmp_path / "bad", figures=False)


def test_failed_seed_is_logged_and_cannot_be_omitted(config, tmp_path, monkeypatch):
    from wolfbench import workflow

    real_run = workflow.run_diagnostic

    def fail_one(study, k, **kwargs):
        if study.seed == 23 and k == 2:
            raise RuntimeError("deliberate simulated failure")
        return real_run(study, k, **kwargs)

    monkeypatch.setattr(workflow, "run_diagnostic", fail_one)
    path = tmp_path / "failed"
    report = run_study(config, path, figures=False)
    assert report["failed_count"] == 3 and report["run_count"] == 12
    assert not (path / "analysis").exists()
    with pytest.raises(ValueError, match="incomplete, failed"):
        analyze_study(path, tmp_path / "bad", figures=False)


def test_cli_pipeline_exports_provenance_figures(config, tmp_path, capsys):
    pytest.importorskip("matplotlib")
    output = tmp_path / "cli"
    assert main(["run-study", "--config", str(config), "--output", str(output)]) == 0
    assert json.loads(capsys.readouterr().out)["formal_experiment"] is False
    assert len(list((output / "analysis").glob("*.png"))) == 2
    assert len(list((output / "analysis").glob("*.pdf"))) == 2
    assert main(["readiness"]) == 2
    assert json.loads(capsys.readouterr().out)["formal_experiments_authorized"] is False
