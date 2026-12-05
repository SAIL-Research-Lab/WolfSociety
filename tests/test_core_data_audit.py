"""Tests for acquisition trust boundaries and leakage-safe candidate partitions."""

import json
import zipfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from wolfbench.core.data_audit import (
    Downloader,
    archive_inventory,
    audit,
    chronological_split,
    csv_profile,
    extract_selected,
    graph_profile,
    sha256,
)


def test_download_cache_rejects_tamper_and_paths(tmp_path):
    def fake_curl(command, **kwargs):
        Path(command[command.index("--output") + 1]).write_bytes(b"a,b\n1,2\n")
        from subprocess import CompletedProcess

        return CompletedProcess(command, 0, "200 https://example.org/a.csv", "")

    d = Downloader(tmp_path)
    with patch("subprocess.run", side_effect=fake_curl) as call:
        f = d.fetch("https://example.org/a.csv", "a.csv")
        d.fetch("https://example.org/a.csv", "a.csv")
        assert call.call_count == 1
        assert "--insecure" not in call.call_args.args[0]
    f.write_text("changed")
    with pytest.raises(ValueError, match="identity mismatch"):
        d.fetch("https://example.org/a.csv", "a.csv")
    with pytest.raises(ValueError, match="HTTPS"):
        d.fetch("https://example.org/a.csv", "../outside.csv")
    with pytest.raises(ValueError, match="HTTPS"):
        d.fetch("http://example.org/a.csv", "other.csv")


def test_failed_bytes_count_toward_budget_across_restarts(tmp_path):
    def fake_curl(command, **kwargs):
        from subprocess import CompletedProcess

        Path(command[command.index("--output") + 1]).write_bytes(b"123456")
        return CompletedProcess(command, 28, "000", "timeout")

    with patch("subprocess.run", side_effect=fake_curl):
        assert Downloader(tmp_path, cap=6).fetch("https://example.org/a", "a") is None
    with pytest.raises(ValueError, match="budget exhausted"):
        Downloader(tmp_path, cap=6).fetch("https://example.org/b", "b")


def test_chronological_split_does_not_split_tied_times_or_cross_embargo():
    times = pd.Series(pd.date_range("2020-01-01", periods=100, freq="h").repeat(2))
    split = chronological_split(times, pd.Timedelta(hours=3))
    b1, b2 = map(pd.Timestamp, split["boundaries"])
    groups = {k: times.iloc[v] for k, v in split["indices"].items()}
    assert groups["train"].max() < b1 - pd.Timedelta(hours=3)
    assert groups["validation"].min() > b1 + pd.Timedelta(hours=3)
    assert groups["validation"].max() < b2 - pd.Timedelta(hours=3)
    assert groups["test"].min() > b2 + pd.Timedelta(hours=3)
    assert not set(groups["train"]) & set(groups["validation"])
    assert not set(groups["validation"]) & set(groups["test"])
    with pytest.raises(ValueError):
        chronological_split(pd.Series([pd.NaT] * 20), pd.Timedelta(0))


def test_csv_missing_duplicate_and_time_audit(tmp_path):
    f = tmp_path / "observed.csv"
    f.write_text("date,value\n2021-01-02,2\n2021-01-01,\n2021-01-02,2\n")
    p = csv_profile(f)
    assert p["rows"] == 3
    assert p["missing"]["value"] == 1
    assert p["duplicate_rows"] == 1
    assert p["time_columns"]["date"]["monotonic"] is False


def test_archive_reports_unsafe_paths_without_extracting(tmp_path):
    path = tmp_path / "untrusted.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("../outside.csv", "a\n1")
        z.writestr("data/safe.csv", "a\n2")
    inventory = archive_inventory(path)
    assert inventory[0]["safe_relative_path"] is False
    assert inventory[1]["safe_relative_path"] is True
    assert not (tmp_path / "data").exists()
    with pytest.raises(ValueError, match="unsafe ZIP"):
        extract_selected(path, tmp_path / "extracted")


def test_extraction_is_bounded_and_ignores_tweet_ids(tmp_path):
    path = tmp_path / "bundle.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("version/GME/GME0edgelist.csv", "1234567890123456789,2,3\n2,2,1\n")
        z.writestr("version/gme-tweet-ids.txt", "1234567890123456789\n")
    with pytest.raises(ValueError, match="cap"):
        extract_selected(path, tmp_path / "selected", max_bytes=1)
    members = extract_selected(path, tmp_path / "selected")
    assert len(members) == 1
    assert len(members[0]["sha256"]) == 64
    graph = graph_profile(tmp_path / "selected/version/GME/GME0edgelist.csv")
    assert graph["nodes"] == 2
    assert graph["self_loops"] == 1
    assert graph["weight_sum"] == 4
    assert not (tmp_path / "selected/version/gme-tweet-ids.txt").exists()


def test_archive_symlink_rejected(tmp_path):
    path = tmp_path / "symlink.zip"
    entry = zipfile.ZipInfo("data/escape.csv")
    entry.create_system = 3
    entry.external_attr = 0o120777 << 16
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(entry, "../../outside")
    with pytest.raises(ValueError, match="unsafe ZIP"):
        extract_selected(path, tmp_path / "extracted")


def manifest_for(root, path):
    body = {
        "files": [{"path": path.name, "sha256": sha256(path), "bytes": path.stat().st_size}],
        "attempts": [],
    }
    (root / "download_manifest.json").write_text(json.dumps(body))
    return body


def test_empty_or_metadata_only_audit_is_not_success(tmp_path):
    p = tmp_path / "download_manifest.json"
    p.write_text('{"files":[],"attempts":[]}')
    with pytest.raises(ValueError, match="nonempty"):
        audit(tmp_path)
    f = tmp_path / "README.md"
    f.write_text("not empirical observations")
    manifest_for(tmp_path, f)
    with pytest.raises(ValueError, match="no nonempty supported"):
        audit(tmp_path)
    assert not (tmp_path / "audit.json").exists()


def test_audit_rejects_duplicate_escape_size_and_hash_mismatch(tmp_path):
    f = tmp_path / "observed.csv"
    f.write_text("x\n1\n")
    original = manifest_for(tmp_path, f)
    for entries in [
        [original["files"][0]] * 2,
        [{**original["files"][0], "path": "../observed.csv"}],
        [{**original["files"][0], "bytes": 999}],
        [{**original["files"][0], "sha256": "fake"}],
    ]:
        (tmp_path / "download_manifest.json").write_text(json.dumps({**original, "files": entries}))
        with pytest.raises(ValueError):
            audit(tmp_path)


def test_timeout_partial_bytes_are_counted_and_empty_download_rejected(tmp_path):
    import subprocess

    def timeout(command, **kwargs):
        Path(command[command.index("--output") + 1]).write_bytes(b"12345")
        raise subprocess.TimeoutExpired(command, 1)

    with patch("subprocess.run", side_effect=timeout):
        assert Downloader(tmp_path, cap=5).fetch("https://example.org/a", "a") is None
    assert not (tmp_path / "a.part").exists()
    with pytest.raises(ValueError, match="budget"):
        Downloader(tmp_path, cap=5).fetch("https://example.org/b", "b")
    empty = tmp_path / "empty"
    empty.mkdir()

    def no_body(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, "200 https://example.org/a", "")

    with patch("subprocess.run", side_effect=no_body):
        assert Downloader(empty).fetch("https://example.org/a", "a") is None


def test_split_rejects_row_ids_nat_embargo_and_empty_partitions():
    with pytest.raises(ValueError, match="numeric"):
        chronological_split(pd.Series(range(20)), pd.Timedelta(0))
    times = pd.Series(pd.date_range("2020-01-01", periods=20))
    with pytest.raises(ValueError):
        chronological_split(times, pd.NaT)
    with pytest.raises(ValueError, match="empty"):
        chronological_split(times, pd.Timedelta(days=100))
    with pytest.raises(ValueError, match="units"):
        chronological_split(times, 1)


def test_unlisted_empirical_archive_is_not_read_as_verified_data(tmp_path):
    f = tmp_path / "observed.csv"
    f.write_text("x\n1\n")
    manifest_for(tmp_path, f)
    (tmp_path / "lobster").mkdir()
    (tmp_path / "lobster/sample.zip").write_bytes(b"not even a ZIP")
    with pytest.raises(ValueError, match="unlisted audit input"):
        audit(tmp_path)


def test_partial_file_symlink_and_credentials_are_rejected_without_network(tmp_path):
    d = Downloader(tmp_path)
    (tmp_path / "a.part").write_bytes(b"unaccounted")
    with pytest.raises(ValueError, match="unaccounted"):
        d.fetch("https://example.org/a", "a")
    with pytest.raises(ValueError, match="HTTPS"):
        d.fetch("https://name:secret@example.org/a", "b")
