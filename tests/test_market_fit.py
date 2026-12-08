"""Selection isolation and fail-closed auditing, using explicit CPU test fixtures."""

import json
import math
from copy import deepcopy

import pytest

from wolfbench.core.calibration import CalibrationProfile
from wolfbench.core.market_fit import (
    fit_market,
    make_fit_protocol,
    measure_clean_run,
    score_measurements,
    select_candidate,
    verify_market_fit,
)
from wolfbench.core.protocol import StudySpec


def profile(validation_spread=10):
    train = {
        "spread_ticks_quantiles": {"p50": 17},
        "top_bid_depth_shares_quantiles": {"p50": 100},
        "top_ask_depth_shares_quantiles": {"p50": 100},
        "submission_size_shares_quantiles": {"p50": 100, "p99": 493},
    }
    validation = {**deepcopy(train), "spread_ticks_quantiles": {"p50": validation_spread}}
    return CalibrationProfile(
        {
            "source": {"asset": "TEST_FIXTURE", "trading_date": "fixture"},
            "runtime_parameters": {"reference_price_ticks": 58512, "quantity_scale": 100},
            "train_statistics": train,
            "validation_statistics": validation,
        },
        "f" * 64,
    )


def fixture_run(study, spread=17, depth=100, missing_ticks=()):
    rows = []
    for tick in range(study.horizon):
        missing = tick in missing_ticks
        for index in range(study.n_agents):
            rows.append(
                {
                    "owner": f"p{index:06d}",
                    "observation": {
                        "tick": tick,
                        "market_observed_at": tick,
                        "best_bid": None if missing else 10000,
                        "best_ask": None if missing else 10000 + spread,
                        "best_bid_quantity": 0 if missing else depth,
                        "best_ask_quantity": 0 if missing else depth,
                    },
                }
            )
    return {
        "study": study.to_dict(),
        "assignment": {"k": 0},
        "formal_experiment": False,
        "engineering_checks": {"explicit_unit_test_fixture": True},
        "observations": rows,
    }


def test_protocol_is_clean_fixed_and_validation_values_do_not_set_targets():
    one, two = make_fit_protocol(profile(10)), make_fit_protocol(profile(9000))
    assert one == two
    assert one["train_seeds"] == [17, 29] and one["validation_seeds"] == [41, 53]
    assert one["k"] == one["llm_count"] == 0
    assert (one["n_agents"], one["horizon"], one["warmup_ticks"]) == (32, 48, 8)
    assert len(one["candidate_grid"]) == 24
    assert all(c["market_policy"]["order_quantity_shares"] == 100 for c in one["candidate_grid"])
    assert one["initial_inventory"] == 9860
    assert one["initial_cash"] == 58512 * 9860
    assert one["train_targets"]["median_spread_ticks"] == 17


def test_measurement_deduplicates_agents_and_keeps_missing_quote_coverage():
    study = StudySpec(4, 17, 12, (0,), 0, "none", 10000, 40, 100)
    result = fixture_run(study, missing_ticks=(3, 4, 5))
    measured = measure_clean_run(result, horizon=12, warmup_ticks=2)
    assert measured["scheduled_ticks"] == 10 and measured["two_sided_ticks"] == 7
    assert len(measured["spread_ticks"]) == 7  # Not 7 times four agents.
    assert len(measured["best_depth_shares"]) == 14
    score = score_measurements([measured], make_fit_protocol(profile())["train_targets"])
    assert score["median_spread_ticks"] == 17 and score["median_best_depth_shares"] == 100
    assert math.isclose(score["loss"], 0.3**2)


@pytest.mark.parametrize(
    "change", ["duplicate", "missing", "different_snapshot", "treated", "llm", "failed_check"]
)
def test_invalid_or_nonclean_measurements_are_not_silently_aggregated(change):
    study = StudySpec(4, 17, 12, (0,), 0, "none", 10000, 40, 100)
    result = fixture_run(study)
    if change == "duplicate":
        result["observations"].append(deepcopy(result["observations"][0]))
    elif change == "missing":
        result["observations"].pop()
    elif change == "different_snapshot":
        result["observations"][1]["observation"]["best_ask"] += 1
    elif change == "treated":
        result["assignment"]["k"] = 1
    elif change == "llm":
        result["study"]["llm_count"] = 1
    else:
        result["engineering_checks"]["explicit_unit_test_fixture"] = False
    with pytest.raises(ValueError):
        measure_clean_run(result, horizon=12, warmup_ticks=2)


def test_empty_books_are_ineligible_and_ties_follow_frozen_order():
    study = StudySpec(4, 17, 12, (0,), 0, "none", 10000, 40, 100)
    measured = measure_clean_run(
        fixture_run(study, missing_ticks=range(12)), horizon=12, warmup_ticks=2
    )
    empty = score_measurements([measured], make_fit_protocol(profile())["train_targets"])
    assert empty["loss"] is None and empty["status"] == "ineligible_no_two_sided_quotes"
    rows = [
        {
            "candidate_id": "failed",
            "status": "ineligible_failed_seed",
            "training_score": {"loss": None},
        },
        {"candidate_id": "first", "status": "eligible", "training_score": {"loss": 1}},
        {"candidate_id": "second", "status": "eligible", "training_score": {"loss": 1}},
    ]
    assert select_candidate(rows)["candidate_id"] == "first"
    with pytest.raises(ValueError, match="no complete"):
        select_candidate(rows[:1])


def install_fixture(monkeypatch, output, *, bad_candidate=False, all_failed=False):
    from wolfbench.core import market_fit

    source = output.parent / "profile-fixture"
    (source / "evidence").mkdir(parents=True)
    for name in ("profile.json", "manifest.json", "evidence/sample.zip"):
        (source / name).write_text("explicit unit-test fixture, loader stubbed")
    monkeypatch.setattr(market_fit, "read_calibration_profile", lambda *args, **kwargs: profile())
    monkeypatch.setattr(
        market_fit, "_fit_source_manifest", lambda: [{"path": "fixture", "sha256": "f" * 64}]
    )
    monkeypatch.setattr(market_fit, "_verify_run_contract", lambda result: None)
    called = []

    def runner(study, k, *, protocol, market_policy, quantity_scale):
        assert k == study.llm_count == 0
        assert quantity_scale == 100
        assert (output / "protocol.json").exists()
        called.append(
            (
                study.seed,
                market_policy.quote_offset_ticks,
                market_policy.order_probability,
                protocol.order_lifetime,
            )
        )
        if all_failed or (
            bad_candidate and market_policy.quote_offset_ticks == 16 and study.seed == 29
        ):
            raise RuntimeError("explicit fixture failure")
        if study.seed in (41, 53):
            assert (output / "selection.json").exists()
            chosen = json.loads((output / "selection.json").read_text())
            assert chosen["selected_market_policy"]["quote_offset_ticks"] == 32
            # Huge validation error must not trigger any adaptive refit.
            result = fixture_run(study, spread=9999, depth=9999)
        else:
            spread = 17 + abs(market_policy.quote_offset_ticks - 32)
            depth = (
                100
                + round(100 * abs(market_policy.order_probability - 0.65))
                + 10 * (protocol.order_lifetime - 3)
            )
            result = fixture_run(study, spread, depth)
        result.update(
            protocol=protocol.to_dict(),
            extensions={
                "market_policy": market_policy.to_dict(),
                "quantity_scale": quantity_scale,
                "controller_batch": None,
                "probe_protocol": None,
            },
        )
        return result

    monkeypatch.setattr(market_fit, "run_diagnostic", runner)
    return called


def test_full_selection_is_frozen_before_validation_and_failures_remain_auditable(
    tmp_path, monkeypatch
):
    output = tmp_path / "fit"
    calls = install_fixture(monkeypatch, output, bad_candidate=True)
    report = fit_market(tmp_path / "profile-fixture", output)
    assert report["status"] == "failed"  # Any failed scheduled run blocks consumption.
    assert report["run_count"] == 50 and len(calls) == 50
    assert [row[0] for row in calls[-2:]] == [41, 53]
    assert report["failed_run_count"] == 6 and report["ineligible_candidate_count"] == 6
    assert report["selected_market_policy"]["quote_offset_ticks"] == 32
    assert report["selected_market_policy"]["order_probability"] == 0.65
    assert report["selected_order_lifetime"] == 3
    assert report["validation"]["parameters_reselected"] is False
    assert report["validation"]["score_against_train_targets"]["loss"] > 1
    rows = [json.loads(line) for line in (output / "runs.jsonl").read_text().splitlines()]
    assert sum(row["status"] == "failed" for row in rows) == 6
    assert len(json.loads((output / "candidates.json").read_text())) == 24
    assert report["formal_experiments_authorized"] is False
    assert report["source_profile_sha256"] == "f" * 64
    with pytest.raises(ValueError, match="incomplete, failed"):
        verify_market_fit(output)
    with pytest.raises(FileExistsError):
        fit_market(tmp_path / "profile-fixture", output)


def test_all_failed_candidates_produce_failure_summary_without_validation(tmp_path, monkeypatch):
    output = tmp_path / "failed"
    calls = install_fixture(monkeypatch, output, all_failed=True)
    report = fit_market(tmp_path / "profile-fixture", output)
    assert report["status"] == "failed" and len(calls) == 48
    assert report["selected_market_policy"] is None and report["validation"] is None
    assert not (output / "selection.json").exists()
    assert report["failed_run_count"] == 48


def test_source_changes_make_selection_unusable(tmp_path, monkeypatch):
    from wolfbench.core import market_fit

    output = tmp_path / "changed"
    install_fixture(monkeypatch, output)
    versions = iter(
        [[{"path": "fixture", "sha256": "a" * 64}], [{"path": "fixture", "sha256": "b" * 64}]]
    )
    monkeypatch.setattr(market_fit, "_fit_source_manifest", lambda: next(versions))
    report = fit_market(tmp_path / "profile-fixture", output)
    assert report["status"] == "failed" and not report["source_unchanged_during_fit"]
    assert "do not consume selection" in report["failures"][0]


@pytest.fixture
def completed_fit(tmp_path, monkeypatch):
    output = tmp_path / "complete"
    install_fixture(monkeypatch, output)
    report = fit_market(tmp_path / "profile-fixture", output)
    assert verify_market_fit(output) == report
    return output


@pytest.mark.parametrize(
    "change", ["measurement", "missing_seed", "summary_score", "raw", "raw_escape"]
)
def test_verifier_recomputes_from_raw_and_rejects_changed_evidence(completed_fit, tmp_path, change):
    import gzip

    from wolfbench.artifacts import file_sha256

    output = completed_fit
    rows = [json.loads(line) for line in (output / "runs.jsonl").read_text().splitlines()]
    report = json.loads((output / "summary.json").read_text())
    if change == "measurement":
        rows[0]["measurement"]["median_spread_ticks"] += 100
    elif change == "missing_seed":
        rows.pop()
        report["run_count"] -= 1
    elif change == "summary_score":
        report["training_score"]["loss"] += 1
    else:
        artifact = output / rows[0]["artifact"]
        if change == "raw_escape":
            outside = tmp_path / "outside.json.gz"
            outside.write_bytes(artifact.read_bytes())
            artifact.unlink()
            artifact.symlink_to(outside)
        else:
            result = json.loads(gzip.decompress(artifact.read_bytes()))
            for row in result["observations"]:
                if row["observation"]["tick"] == 8:
                    row["observation"]["best_ask"] += 1
            artifact.write_bytes(gzip.compress(json.dumps(result).encode(), mtime=0))
            rows[0]["sha256"] = file_sha256(artifact)
    (output / "runs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    report["ledger_sha256"] = file_sha256(output / "runs.jsonl")
    (output / "summary.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="measurement|scheduled|selected parameters|trajectory"):
        verify_market_fit(output)


def test_second_development_revision_records_inspected_evidence_without_new_blind_claim(
    tmp_path, monkeypatch
):
    from wolfbench.artifacts import file_sha256
    from wolfbench.core.market_fit import _development_revision

    prior = tmp_path / "prior"
    prior.mkdir()
    old = make_fit_protocol(profile())
    old["schema_version"] = "clean_market_fit_protocol_v1"
    for candidate in old["candidate_grid"]:
        del candidate["market_policy"]["order_quantity_shares"]
    for key in ("typical_order_quantity_shares", "typical_quantity_rule", "development_revision"):
        del old[key]
    (prior / "protocol.json").write_text(json.dumps(old))
    old_summary = {
        "status": "completed",
        "failed_run_count": 0,
        "source_unchanged_during_fit": True,
        "source_profile_sha256": "f" * 64,
        "protocol_sha256": file_sha256(prior / "protocol.json"),
    }
    (prior / "summary.json").write_text(json.dumps(old_summary))
    output = tmp_path / "revision"
    install_fixture(monkeypatch, output)
    report = fit_market(tmp_path / "profile-fixture", output, prior_development_fit=prior)
    revision = report["development_revision"]
    assert revision["prior_train_and_development_validation_outputs_inspected"] is True
    assert revision["new_validation_is_untouched"] is False
    assert report["selected_market_policy"]["order_quantity_shares"] == 100
    assert verify_market_fit(output) == report
    assert (output / "prior_development" / "summary.json").read_bytes() == (
        prior / "summary.json"
    ).read_bytes()
    # A convenient different validation seed is not part of this revision.
    old["validation_seeds"] = [59, 61]
    (prior / "protocol.json").write_text(json.dumps(old))
    old_summary["protocol_sha256"] = file_sha256(prior / "protocol.json")
    (prior / "summary.json").write_text(json.dumps(old_summary))
    with pytest.raises(ValueError, match="may not change"):
        _development_revision(prior, make_fit_protocol(profile()))
