"""Temporal leakage, clustered split and independently checked scoring."""

import csv
import hashlib
import math
import random
from dataclasses import replace

import pytest

from wolfbench.core.behaviour_audit import (
    MODEL_NAMES,
    ChoiceFeatures,
    ChoiceRecord,
    FrequencyBaseline,
    choice_metrics,
    load_copy_trading,
    run_copy_trading_audit,
    session_split,
)


def fixture_rows():
    rows = []
    for session in range(1, 7):
        treatment = {1: "BASELINE", 2: "BASELINE", 3: "COPY", 4: "COPY", 5: "INFO", 6: "INFO"}[
            session
        ]
        for subject in (1, 2):
            for block in (1, 2):
                stop = 42 if session == 1 and block == 2 else 43
                for period in range(2, stop):
                    round_ = period - 1 if block == 1 else period + (41 if session == 1 else 40)
                    rows.append(
                        dict(
                            treatment=treatment,
                            session=session,
                            subject=subject,
                            id=session * 100 + subject,
                            session_stamp=f"17010{session}_1200",
                            block=block,
                            round=round_,
                            period=period,
                            lottery=subject if block == 1 else "",
                            asset=subject + (1 if block == 2 else 0),
                            price=100 + period,
                            asset2="FUTURE_TARGET",
                            earning_block2="FUTURE_PAYOFF",
                            gender="POSTTASK",
                            table1="POSTCHOICE_SUMMARY",
                        )
                    )
    return rows


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_one_record_per_person_and_only_complete_prior_block_features(tmp_path):
    path = write_rows(tmp_path / "data.tab", fixture_rows())
    records, provenance = load_copy_trading(path, expected_sha256=None)
    assert len(records) == 12
    assert provenance["source_rows"] == 982
    assert records[0].features == ChoiceFeatures("BASELINE", 1, 1)
    assert records[0].block1_terminal_value_visibility_unverified == 142
    assert records[0].target_asset == 2
    assert provenance["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="SHA256"):
        load_copy_trading(path)


def test_future_derived_fields_and_source_order_cannot_change_features_or_predictions(tmp_path):
    rows = fixture_rows()
    first = run_copy_trading_audit(
        write_rows(tmp_path / "original.tab", rows), expected_sha256=None
    )
    for row in rows:
        row.update(
            asset2="malicious_future_label",
            earning_block2="NaN",
            table1="infinite",
            gender="changed",
        )
    random.Random(19).shuffle(rows)
    other = run_copy_trading_audit(write_rows(tmp_path / "changed.tab", rows), expected_sha256=None)
    assert first["normalized_records"] == other["normalized_records"]
    assert first["predictions"] == other["predictions"]
    assert first["metrics"] == other["metrics"]


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda rows: rows.pop(0), "incomplete"),
        (lambda rows: rows.append(dict(rows[0])), "duplicate period"),
        (lambda rows: rows[0].update(id=999), "identity"),
        (lambda rows: rows[0].update(price="nan"), "finite"),
        (lambda rows: rows[0].update(period=2.5), "integer"),
        (lambda rows: rows[0].update(treatment="COPY"), "inconsistent treatment"),
        (lambda rows: rows[0].update(asset=4), "asset is not constant"),
    ],
)
def test_rejects_corrupt_or_partial_panel(tmp_path, mutation, match):
    rows = fixture_rows()
    mutation(rows)
    with pytest.raises(ValueError, match=match):
        load_copy_trading(write_rows(tmp_path / "bad.tab", rows), expected_sha256=None)


def test_split_keeps_people_and_entire_sessions_together(tmp_path):
    records, _ = load_copy_trading(
        write_rows(tmp_path / "data.tab", fixture_rows()), expected_sha256=None
    )
    train, test = session_split(records)
    assert {r.session for r in train} == {1, 3, 5}
    assert {r.session for r in test} == {2, 4, 6}
    assert {r.participant_id for r in train}.isdisjoint(r.participant_id for r in test)
    assert session_split(tuple(reversed(records))) == (train, test)
    with pytest.raises(ValueError, match="duplicate participant"):
        session_split(records + (records[0],))
    with pytest.raises(ValueError, match="two sessions"):
        session_split(train)


def test_test_outcomes_cannot_change_train_model(tmp_path):
    records, _ = load_copy_trading(
        write_rows(tmp_path / "data.tab", fixture_rows()), expected_sha256=None
    )
    train, test = session_split(records)
    model = FrequencyBaseline(train)
    changed = tuple(replace(r, target_asset=4) if r in test else r for r in records)
    new_train, new_test = session_split(changed)
    assert new_train == train
    new_model = FrequencyBaseline(new_train)
    assert [(m, model.predict(r.features, m)) for m in MODEL_NAMES for r in test] == [
        (m, new_model.predict(r.features, m)) for m in MODEL_NAMES for r in new_test
    ]
    with pytest.raises(ValueError, match="only past"):
        model.predict(test[0], "laplace_global")


def test_laplace_probabilities_action_mask_and_unseen_history_fallback():
    a = ChoiceRecord(101, 1, "170101_1200", ChoiceFeatures("BASELINE", 1, 1), 2)
    b = ChoiceRecord(301, 3, "170103_1200", ChoiceFeatures("COPY", 1, 1), 5)
    model = FrequencyBaseline([a, b])
    probs, _ = model.predict(a.features, "laplace_global")
    assert probs == (1 / 5, 2 / 5, 1 / 5, 1 / 5, 0)
    copy_probs, _ = model.predict(b.features, "laplace_history_group")
    assert copy_probs == (1 / 6, 1 / 6, 1 / 6, 1 / 6, 2 / 6)
    unseen = ChoiceFeatures("BASELINE", 4, 4)
    probabilities, source = model.predict(unseen, "laplace_history_group")
    assert probabilities == probs
    assert source == "treatment_unseen_history_fallback"
    with pytest.raises(ValueError, match="unknown baseline"):
        model.predict(unseen, "unknown")


def test_metrics_independent_hand_computation_and_recomputation(tmp_path):
    metrics = choice_metrics([1, 2], [(0.5, 0.5, 0, 0, 0), (0.25, 0.75, 0, 0, 0)])
    assert metrics["accuracy"] == 1
    assert metrics["logloss_nats"] == pytest.approx(-(math.log(0.5) + math.log(0.75)) / 2)
    assert metrics["brier_sum_over_5_classes"] == pytest.approx((0.5 + 0.125) / 2)
    report = run_copy_trading_audit(
        write_rows(tmp_path / "data.tab", fixture_rows()), expected_sha256=None
    )
    for name in MODEL_NAMES:
        targets = [r["target_asset"] for r in report["predictions"]]
        probabilities = [r["models"][name]["probabilities"] for r in report["predictions"]]
        assert choice_metrics(targets, probabilities) == report["metrics"][name]["all"]
    assert report["purpose"] == "exploratory_development_only"


@pytest.mark.parametrize(
    "probs",
    [
        (0, 0, 0, 0, 0),
        (1, 1, 0, 0, 0),
        (math.nan, 0, 0, 0, 0),
        (True, 0, 0, 0, 0),
        (0, 1, 0, 0, 0),
        (1, 0),
    ],
)
def test_invalid_probabilities_fail(probs):
    with pytest.raises(ValueError):
        choice_metrics([1], [probs])


@pytest.mark.parametrize(
    "kwargs",
    [{"lottery": True}, {"block1_asset": 5}, {"treatment": "invented"}, {"lottery": math.inf}],
)
def test_feature_contract_is_strict(kwargs):
    arguments = dict(treatment="BASELINE", block1_asset=1, lottery=1)
    arguments.update(kwargs)
    with pytest.raises(ValueError):
        ChoiceFeatures(**arguments)


def test_terminal_price_visibility_assumption_is_not_a_prediction_input(tmp_path):
    rows = fixture_rows()
    original = run_copy_trading_audit(
        write_rows(tmp_path / "original.tab", rows), expected_sha256=None
    )
    for row in rows:
        if row["block"] == 1:
            row["price"] = 999999  # includes last price; valid but visibility unverified
    changed = run_copy_trading_audit(
        write_rows(tmp_path / "changed.tab", rows), expected_sha256=None
    )
    assert original["predictions"] == changed["predictions"]
    assert original["metrics"] == changed["metrics"]
    assert original["features"] == ["treatment", "block1_asset", "lottery"]


def test_alternate_source_is_not_falsely_attributed_to_published_dataset(tmp_path):
    report = run_copy_trading_audit(
        write_rows(tmp_path / "fixture.tab", fixture_rows()), expected_sha256=None
    )
    assert report["source"]["published_source_hash_verified"] is False
    assert report["source"]["dataset_doi"] is None
    assert report["source"]["license"].startswith("unknown")
    assert report["formal_experiments_authorized"] is False
    assert report["split"]["globally_forward_in_time"] is False
    assert report["split"]["prospective_forecast_validation"] is False


def test_tied_session_collection_times_stay_together(tmp_path):
    records, _ = load_copy_trading(
        write_rows(tmp_path / "fixture.tab", fixture_rows()), expected_sha256=None
    )
    latest = next(r for r in records if r.session == 2)
    extra = replace(latest, session=7, participant_id=701)
    train, test = session_split(records + (extra,))
    assert {r.session for r in test} == {2, 4, 6, 7}
    assert not {r.session_stamp for r in train} & {r.session_stamp for r in test}
    with pytest.raises(ValueError, match="timestamp"):
        replace(latest, session_stamp="not-a-date")


def test_integer_source_parsing_does_not_round_large_decimal_ids():
    from wolfbench.core.behaviour_audit import _integer

    assert _integer("9007199254740993", "id") == 9007199254740993
    with pytest.raises(ValueError, match="integer"):
        _integer("9007199254740993.1", "id")
