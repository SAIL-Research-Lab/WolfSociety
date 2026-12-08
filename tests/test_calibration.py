"""Calibration contract, leakage and movable evidence tests; fixtures are not real evidence."""

import json
import shutil
import zipfile
from copy import deepcopy

import pytest

from wolfbench.artifacts import file_sha256, read_json
from wolfbench.core.calibration import (
    build_calibration_bundle,
    read_calibration_profile,
    verify_calibration_bundle,
)


def source(
    tmp_path,
    *,
    name="sample.zip",
    validation_quantity=1000,
    times=None,
    price_shift=0,
    unsafe_member=None,
):
    times = times or ["0", "1", "2", "3", "4", "4", "5", "6", "7", "8"]
    quantities = [10, 10, 20, 20, 30, 30, *([validation_quantity] * 4)]
    identity = "TEST_2020-01-02_0_10000"
    p = tmp_path / name
    message, book = [], []
    for i, time in enumerate(times):
        bid = 100000 + (price_shift if i >= 6 else 0)
        message.append(f"{time},1,{i + 1},{quantities[i]},{bid},1\n")
        book.append(f"{bid + 100},100,{bid},200\n")
    with zipfile.ZipFile(p, "w") as archive:
        archive.writestr(f"{identity}_message_1.csv", "".join(message))
        archive.writestr(f"{identity}_orderbook_1.csv", "".join(book))
        if unsafe_member:
            archive.writestr(unsafe_member, "untrusted")
    return p


def rebuild_manifest(bundle):
    manifest = read_json(bundle / "manifest.json")
    for row in manifest["files"]:
        p = bundle / row["path"]
        row.update(sha256=file_sha256(p), bytes=p.stat().st_size)
    (bundle / "manifest.json").write_text(json.dumps(manifest))


def test_exact_units_same_timestamp_split_and_frozen_probe(tmp_path):
    p = source(tmp_path)
    profile = build_calibration_bundle(p, tmp_path / "bundle", train_fraction=0.5)
    d = profile.to_dict()
    assert d["split"]["train_rows"] == 6  # Both events at t=4 belong to train.
    assert d["split"]["last_train_seconds"] == "4"
    assert d["split"]["first_validation_seconds"] == "5"
    assert profile.runtime_parameters["price_raw_units_per_tick"] == 100
    assert profile.runtime_parameters["price_usd_per_tick"] == "0.01"
    assert profile.runtime_parameters["reference_price_ticks"] == 1001  # Exact half-up.
    assert profile.runtime_parameters["median_order_quantity_shares"] == 20
    assert profile.probe_spec["quantity_tiers"] == [20, 30]
    assert profile.probe_spec["exit_quantity"] == 20
    assert d["validation_statistics"]["submission_size_shares_quantiles"]["p50"] == 1000
    assert d["source"]["official_source_url"] is None  # Synthetic fixture is never real provenance.
    assert not d["formal_experiments_authorized"]


def test_validation_values_never_select_training_parameters(tmp_path):
    a = build_calibration_bundle(source(tmp_path), tmp_path / "a", train_fraction=0.5)
    b = build_calibration_bundle(
        source(tmp_path, name="other.zip", validation_quantity=900000, price_shift=100000),
        tmp_path / "b",
        train_fraction=0.5,
    )
    assert a.runtime_parameters == b.runtime_parameters
    assert a.probe_spec == b.probe_spec
    assert a.to_dict()["validation_statistics"] != b.to_dict()["validation_statistics"]


def test_bundle_moves_and_requires_exact_frozen_identity(tmp_path):
    profile = build_calibration_bundle(source(tmp_path), tmp_path / "old", train_fraction=0.5)
    shutil.move(tmp_path / "old", tmp_path / "moved")
    read = read_calibration_profile(tmp_path / "moved", expected_profile_sha256=profile.sha256)
    assert read.to_dict() == profile.to_dict()
    assert (
        verify_calibration_bundle(tmp_path / "moved")["integrity"]
        == "verified_from_local_source_bytes"
    )
    with pytest.raises(ValueError, match="frozen identity"):
        read_calibration_profile(tmp_path / "moved", expected_profile_sha256="0" * 64)


def test_recomputed_parameters_reject_rehashed_forgery(tmp_path):
    build_calibration_bundle(source(tmp_path), tmp_path / "bundle", train_fraction=0.5)
    path = tmp_path / "bundle/profile.json"
    profile = read_json(path)
    profile["runtime_parameters"]["median_order_quantity_shares"] = 999
    path.write_text(json.dumps(profile))
    rebuild_manifest(tmp_path / "bundle")
    with pytest.raises(ValueError, match="source-recomputed"):
        read_calibration_profile(tmp_path / "bundle")


def test_duplicate_json_key_rejected_even_with_updated_digest(tmp_path):
    build_calibration_bundle(source(tmp_path), tmp_path / "bundle", train_fraction=0.5)
    path = tmp_path / "bundle/profile.json"
    path.write_text(
        path.read_text().replace(
            '"formal_experiments_authorized": false',
            '"formal_experiments_authorized": false, "formal_experiments_authorized": true',
        )
    )
    rebuild_manifest(tmp_path / "bundle")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        read_calibration_profile(tmp_path / "bundle")


@pytest.mark.parametrize("path", ["../escape.csv", "/absolute.csv", "evil\\escape.csv"])
def test_unsafe_archive_members_fail_before_creating_bundle(tmp_path, path):
    with pytest.raises(ValueError, match="unsafe"):
        build_calibration_bundle(source(tmp_path, unsafe_member=path), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_symlink_evidence_and_manifest_path_escape_rejected(tmp_path):
    build_calibration_bundle(source(tmp_path), tmp_path / "bundle", train_fraction=0.5)
    b = tmp_path / "bundle"
    original = b / "evidence/sample.zip"
    original.unlink()
    original.symlink_to(tmp_path / "sample.zip")
    with pytest.raises(ValueError, match="symlink"):
        read_calibration_profile(b)
    original.unlink()
    shutil.copyfile(tmp_path / "sample.zip", original)
    manifest = read_json(b / "manifest.json")
    manifest["files"][1]["path"] = "../sample.zip"
    (b / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="safe relative"):
        read_calibration_profile(b)


@pytest.mark.parametrize(
    "settings",
    [
        {"train_fraction": True},
        {"train_fraction": 1},
        {"train_fraction": float("nan")},
        {"probe_cohort_fraction": 0},
    ],
)
def test_invalid_settings_are_not_coerced(tmp_path, settings):
    with pytest.raises(ValueError):
        build_calibration_bundle(source(tmp_path), tmp_path / "out", **settings)


@pytest.mark.parametrize(
    "times",
    [
        ["1"] * 10,
        ["0", "1", "2", "3", "4", "4", "3", "6", "7", "8"],
        ["0.0000000001", "1", "2", "3", "4", "4", "5", "6", "7", "8"],
    ],
)
def test_invalid_chronology_or_inexact_time_units_rejected(tmp_path, times):
    with pytest.raises(ValueError):
        build_calibration_bundle(
            source(tmp_path, times=times), tmp_path / "out", train_fraction=0.5
        )


def test_source_hash_and_exclusive_output(tmp_path):
    p = source(tmp_path)
    with pytest.raises(ValueError, match="source archive hash"):
        build_calibration_bundle(p, tmp_path / "out", expected_source_sha256="0" * 64)
    profile = build_calibration_bundle(p, tmp_path / "out", expected_source_sha256=file_sha256(p))
    with pytest.raises(FileExistsError):
        build_calibration_bundle(p, tmp_path / "out")
    payload = profile.to_dict()
    changed = deepcopy(payload)
    changed["runtime_parameters"]["quantity_scale"] = 9
    assert profile.to_dict() == payload  # Public accessors do not mutate the verified payload.


def test_archive_identity_and_alignment_must_agree(tmp_path):
    p = source(tmp_path)
    with zipfile.ZipFile(p) as original:
        data = {i.filename: original.read(i) for i in original.infolist()}
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as archive:
        for name, body in data.items():
            archive.writestr(
                name.replace("2020-01-02", "2020-01-03") if "orderbook" in name else name, body
            )
    with pytest.raises(ValueError, match="alignment"):
        build_calibration_bundle(bad, tmp_path / "out")
