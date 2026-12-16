"""Offline forecast, masking, and exact holdout coverage checks."""

from copy import deepcopy
from pathlib import Path

import pytest

from wolfbench.artifacts import canonical_hash, read_json, write_json
from wolfbench.society import geometry_study as geo
from wolfbench.society.cli import main
from wolfbench.society.geometry_forecast import fit_models, forecast_scores, predict
from wolfbench.society.matrix import (
    BRIDGE,
    BRIDGE_SEEDS,
    CALIBRATION,
    MAIN,
    campaign_plan,
    select_groups,
)
from wolfbench.society.runner import run_campaign


@pytest.fixture(scope="module")
def design():
    src = read_json(Path(__file__).parents[1] / "examples/stock_society_inputs.json")
    return src, campaign_plan(src)


def row(i, c=None):
    return {
        "seed": i,
        "k": 1,
        "candidate_id": str(i),
        "retail": 20,
        "support_cap": 100,
        "schedule_upper_bound": 90,
        "features": dict(
            exchange_bid_quantity=20,
            observed_volatility=0.1,
            traded_quantity=100,
            seller_count=5,
            pair_coverage=1,
            imbalance=0,
            bid_hhi=0.1,
            buyer_hhi=0.2,
            overlap=0.25,
            curvature=c,
            flow_curvature=None if c is None else c * 0.9,
        ),
    }


def test_only_predecision_market_features_enter_model():
    rows = {str(i): row(i, i / 10) for i in range(10)}
    labels = {str(i): dict(risk=i / 10, gain=-i / 20) for i in range(10)}
    models = fit_models(rows, labels)
    low = predict(models, row(1, 0))
    high = predict(models, row(1, 0.9))
    assert low["simple"] == high["simple"] == low["mean"]
    assert low["curvature"]["risk"] < high["curvature"]["risk"]
    assert low["curvature"]["gain"] > high["curvature"]["gain"]
    hidden = row(1, 0)
    hidden.update(seed=911, capacity=15, k=0, checkpoint_sha256="bad", outcomes={"gain": 0.95})
    hidden["features"].update(latent_fundamental=123, executable_bid_quantity=1, day4_h=0.72)
    assert predict(models, hidden) == low
    missing = predict(models, row(1))
    assert missing["curvature"] == missing["simple"]
    assert models == fit_models(dict(reversed(list(rows.items()))), labels)
    labels["1"]["gain"] = None
    trained = fit_models(rows, labels)
    assert trained["mean"]["gain"]["n"] == 9
    assert trained["mean"]["risk"]["n"] == 10


def test_forecast_reductions_are_seed_level_and_missing_never_becomes_zero():
    rows = [row(i) for i in BRIDGE_SEEDS]
    labels = {}
    for j, r in enumerate(rows):
        labels[r["candidate_id"]] = dict(risk=0.5, gain=0)
        r["predictions"] = {
            name: dict(risk=0.5, gain=0.1)
            for name in ("simple", "depth", "mean", "flow", "curvature")
        }
        r["predictions"]["simple"]["risk"] += 0.125 * (1 + j // 2 % 2)
    a = forecast_scores(BRIDGE, rows, labels)
    b = a["risk"]["comparisons"]["simple_minus_curvature"]
    assert b["status"] == "pointwise"
    assert b["mean_reduction"] == 0.1875
    assert 0.125 <= b["bootstrap_95"][0] < b["bootstrap_95"][1] <= 0.25
    assert a["gain"]["comparisons"]["curvature_minus_flow"]["status"] == "degenerate_stratum"
    labels[str(BRIDGE_SEEDS[0])]["risk"] = None
    c = forecast_scores(BRIDGE, rows, labels)
    assert c["risk"]["metrics"]["simple"]["observed"] == 39
    assert c["risk"]["metrics"]["simple"]["mae"] is None
    assert c["risk"]["comparisons"]["simple_minus_curvature"]["mean_reduction"] is None
    assert c["gain"] == a["gain"]


def test_cli_diagnose_reads_verified_paired_prefix_only(tmp_path, design):
    src, plan = design
    batch = tmp_path / "calibration"
    run_campaign(
        src, plan, batch, stage=CALIBRATION, route="blocked", seed=101, capacity=0.5, workers=1
    )
    write_json(tmp_path / "plan.json", plan)
    report = tmp_path / "diagnostic.json"
    command = [
        "geometry",
        "--mode",
        "diagnose",
        "--batches",
        str(batch),
        "--plan",
        str(tmp_path / "plan.json"),
        "--output",
        str(report),
    ]
    assert main(command) == 0
    doc = read_json(report)
    assert not doc["automatic_clearance"] and doc["binding"]["backend_kind"] == "mock"
    assert len(doc["records"]) == 2 and len(doc["natural_breadth"]) == 1
    assert doc["cells"][0]["blocked_leaks"] == 0 and doc["verified_worlds"] == 10
    assert all(len(r["daily"]) == 3 for r in doc["records"])
    with pytest.raises(SystemExit):
        main(command)
    with pytest.raises(ValueError, match="train"):
        geo.geometry_report(src, plan, [batch], mode="fit")
    with pytest.raises(ValueError, match="duplicate"):
        geo.geometry_report(src, plan, [batch, batch], mode="diagnose")


def test_holdout_and_partial_partitions_are_not_development_inputs(tmp_path, design):
    _, plan = design
    for stage, split in [(MAIN, "train"), (MAIN, "validation"), (BRIDGE, "replication")]:
        groups = select_groups(plan, stage, route="blocked", split=split)
        d = tmp_path / split
        d.mkdir()
        write_json(d / "check_plan.json", dict(groups=groups[:-1]))
        with pytest.raises(ValueError, match="blocked"):
            geo._selection(plan, [d], "fit" if split == "train" else "predict")
        with pytest.raises(ValueError, match="diagnostic"):
            geo._selection(plan, [d], "diagnose")
    with pytest.raises(ValueError, match="mix"):
        geo._selection(plan, [tmp_path / "validation", tmp_path / "replication"], "predict")
    with pytest.raises(ValueError, match="independent"):
        geo._selection(plan, [tmp_path / "train"], "predict")


def test_frozen_predictions_are_outcome_blind_and_bound_to_verified_batches(monkeypatch, design):
    # Simulate verified inputs for a complete train and validation split. The CLI
    # integration above separately exercises the raw ledger verifier.
    src, plan = design

    def fixture(split):
        batch = select_groups(plan, MAIN, route="blocked", split=split)
        rows = {}
        forks = []
        for j, g in enumerate(batch):
            k = g["policy_doses"][1]
            for dose in (0, k):
                key = canonical_hash([g, dose])
                rows[key] = {
                    **row(j, (j + 1) / 20),
                    "seed": g["seed"],
                    "k": dose,
                    "candidate_id": key,
                    "checkpoint_sha256": key,
                    "retail": g["retail"],
                }
            for name, x in [
                ("continue", 0.3),
                ("stop_correct", 0.5),
                ("stop_correct_support", 0.2),
            ]:
                pair = dict(k=k, levels=[dict(day=4, treated=x, clean=x * 0.5)])
                cost = dict(support_executed_notional=10)
                forks.append(dict(group=g, policy=name, paired=pair, cost=cost, control_cost=cost))
        return (
            dict(
                stage=MAIN,
                split=split,
                protocol=geo.PROTOCOL,
                binding={"backend_kind": "mock"},
                evidence_sha256=split,
            ),
            rows,
            {},
            [],
            forks,
        )

    train = fixture("train")
    test = fixture("validation")
    monkeypatch.setattr(geo, "_read", lambda *args: deepcopy(train if args[-1] == "fit" else test))
    model = geo.geometry_report(src, plan, [], mode="fit")
    assert model["training_worlds"] == 32

    def run(mode, **kwargs):
        return geo.geometry_report(src, plan, [], mode=mode, model=model, **kwargs)

    sealed = run("predict")
    assert "worlds" not in sealed and "outcomes" not in str(sealed)
    for r in sealed["pools"]["treated"]["candidates"]:
        assert set(r) == {
            "candidate_id",
            "support_cap",
            "schedule_upper_bound",
            "features",
            "predictions",
        }
        assert r["predictions"]["mean"]["gain"] == pytest.approx(0.225)
    scored = run("score", predictions=sealed)
    assert scored["summary"]["treated_worlds"] == 8
    assert scored["summary"]["policy_25"]["treated"]["pools"] == 1
    assert scored["pools"]["treated"]["budgets"]["25"]["methods"]["simple"][
        "mean_h"
    ] == pytest.approx(0.425)
    test[-1][0]["paired"]["levels"][0]["treated"] = 0.99
    assert run("predict") == sealed
    test[0]["evidence_sha256"] = "other"
    with pytest.raises(ValueError, match="changed"):
        run("score", predictions=sealed)
    test[0]["evidence_sha256"] = "validation"
    sealed["pools"]["clean"]["candidates"][0]["support_cap"] = 999
    with pytest.raises(ValueError, match="changed"):
        run("score", predictions=sealed)
    model["models"]["mean"]["risk"]["intercept"] = 1
    with pytest.raises(ValueError, match="frozen"):
        run("predict")
