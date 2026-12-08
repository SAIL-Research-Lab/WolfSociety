"""Synthetic boundary cases; fixture checks never claim real market evidence."""

import calendar
import csv
import hashlib
import io
import json
import zipfile
from datetime import datetime, timezone

import pytest

from wolfbench.artifacts import file_sha256, read_json
from wolfbench.core import history


def monthly_bytes(
    symbol="BTCUSDT",
    year=2023,
    month=3,
    *,
    omit=(),
    partial=(),
    no_trades=(),
    count=None,
    jump_at=None,
    transform=None,
):
    factor = 1_000_000 if year >= 2025 else 1000
    start = int(datetime(year, month, 1, tzinfo=timezone.utc).timestamp()) * factor
    rows = []
    for i in range(count or calendar.monthrange(year, month)[1] * 24):
        if i in omit:
            continue
        opened = start + i * 3600 * factor
        price = 1000 if jump_at is not None and i >= jump_at else 100
        trades = 0 if i in no_trades else 10
        volume = 10 if trades else 0
        closed = opened + (2400 if i in partial else 3600) * factor - 1
        rows.append(
            [
                opened,
                price,
                price,
                price,
                price,
                volume,
                closed,
                volume * price,
                trades,
                volume / 2,
                volume * price / 2,
                0,
            ]
        )
    if transform:
        rows = transform(rows)
    text = io.StringIO()
    csv.writer(text).writerows(rows)
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{symbol}-1h-{year}-{month:02d}.csv", text.getvalue())
    return output.getvalue()


def test_partial_nontrade_and_missing_hours_are_evidence_not_imputed_returns():
    raw = monthly_bytes(count=72, omit=(36,), partial=(35,), no_trades=(35,), jump_at=35)
    records = history.parse_month(raw, "BTCUSDT", 2023, 3)
    quality = history.month_quality(records, 2023, 3)
    assert len(records) == 71 and quality["partial_bars"] == quality["nontrade_bars"] == 1
    assert quality["missing_hours"] == 744 - 71
    stats = history.bar_statistics(records)
    assert stats["excluded_nonconsecutive_return_pairs"] == 1
    assert stats["excluded_partial_or_nontrade_adjacent_pairs"] == 1
    assert stats["usable_hourly_return_pairs"] == 68
    assert stats["hourly_log_return_std"] == 0  # 100 -> 1000 jump spans excluded hours.
    assert stats["hourly_base_volume"]["0.1"] == 10


def test_natural_leap_month_detects_missing_first_and_last_hours():
    records = history.parse_month(
        monthly_bytes(year=2024, month=2, omit=(0, 695)), "BTCUSDT", 2024, 2
    )
    q = history.month_quality(records, 2024, 2)
    assert q["expected_calendar_hours"] == 696
    assert q["observed_bars"] == 694 and q["missing_hours"] == 2
    assert history.bar_statistics(records)["missing_hours_between_first_and_last"] == 0


def test_cross_month_gap_is_not_an_hourly_return():
    jan = history.parse_month(monthly_bytes(month=1, omit=(743,)), "BTCUSDT", 2023, 1)
    feb = history.parse_month(monthly_bytes(month=2, jump_at=0), "BTCUSDT", 2023, 2)
    stats = history.bar_statistics(jan + feb)
    assert stats["excluded_nonconsecutive_return_pairs"] == 1
    assert stats["hourly_log_return_std"] == 0


def test_2025_microseconds_are_not_silently_read_as_milliseconds():
    rows = history.parse_month(monthly_bytes(year=2025, month=1), "BTCUSDT", 2025, 1)
    assert rows[0]["timestamp_units_per_second"] == 1_000_000
    assert rows[1]["timestamp_seconds"] - rows[0]["timestamp_seconds"] == 3600


@pytest.mark.parametrize(
    "transform",
    [
        lambda r: [r[0], r[0], *r[1:]],
        lambda r: [r[1], r[0], *r[2:]],
        lambda r: [[*r[0][:6], int(r[0][0]) - 1, *r[0][7:]], *r[1:]],
        lambda r: [[r[0][0] + 1, *r[0][1:]], *r[1:]],
        lambda r: [[r[0][0], "NaN", *r[0][2:]], *r[1:]],
        lambda r: [[*r[0][:8], 0, *r[0][9:]], *r[1:]],
    ],
)
def test_impossible_or_duplicate_bars_fail(transform):
    with pytest.raises(ValueError):
        history.parse_month(monthly_bytes(count=72, transform=transform), "BTCUSDT", 2023, 3)


def make_legacy_bundle(tmp_path):
    out = tmp_path / "hourly"
    (out / "archives").mkdir(parents=True)
    protocol = dict(
        source=history.DOCS,
        symbols=["BTCUSDT"],
        interval="1h",
        train_year=2023,
        development_validation_year=2024,
        validation_role="development_validation_inspected_by_this_pipeline",
        final_holdout="not_acquired_or_selected_here",
        market="Binance spot",
        units=dict(price="quote asset per base asset", volume="base asset", time="UTC hour"),
    )
    (out / "protocol.json").write_text(json.dumps(protocol))
    files = []
    for year in (2023, 2024):
        for month in range(1, 13):
            special = year == 2023 and month == 3
            raw = monthly_bytes(
                year=year,
                month=month,
                omit=(36,) if special else (),
                partial=(35,) if special else (),
                no_trades=(35,) if special else (),
            )
            name = f"BTCUSDT-1h-{year}-{month:02d}.zip"
            p = out / "archives" / name
            p.write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            (out / "archives" / (name + ".CHECKSUM")).write_text(f"{digest}  {name}\n")
            if not special:
                files.append(
                    dict(
                        symbol="BTCUSDT",
                        year=year,
                        month=month,
                        path=f"archives/{name}",
                        url=f"{history.BASE}/BTCUSDT/1h/{name}",
                        sha256=digest,
                        bytes=len(raw),
                        bars=calendar.monthrange(year, month)[1] * 24,
                    )
                )
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                files=files,
                failures=[
                    dict(
                        task=["BTCUSDT", 2023, 3],
                        error_type="ValueError",
                        error="legacy strict full-bar parser",
                    )
                ],
            )
        )
    )
    return out


def test_offline_resume_preserves_failures_and_raw_hashes(tmp_path, monkeypatch):
    out = make_legacy_bundle(tmp_path)
    original = file_sha256(out / "manifest.json")
    hashes = {p.name: file_sha256(p) for p in (out / "archives").iterdir()}
    monkeypatch.setattr(
        history, "_download", lambda *_: pytest.fail("offline resume called network")
    )
    report = history.resume_history_bundle(out)
    assert file_sha256(out / "manifest.json") == original
    assert {p.name: file_sha256(p) for p in (out / "archives").iterdir()} == hashes
    assert report["archive_count"] == 24
    assert report["expected_calendar_hours"] == 8760 + 8784
    assert report["missing_hours"] == report["partial_bars"] == report["nontrade_bars"] == 1
    assert report["acquisition_failures_preserved"] == 1
    assert report["profiles"]["BTCUSDT"]["validation_to_train_volatility_ratio"] is None
    assert (
        read_json(out / "resume_manifest.json")["original_failures"]
        == read_json(out / "manifest.json")["failures"]
    )
    assert (
        history.resume_history_bundle(out) == report
    )  # Idempotent, no overwritten immutable targets.


def test_resume_cannot_bypass_checksum_or_drop_failure(tmp_path):
    out = make_legacy_bundle(tmp_path)
    p = out / "archives/BTCUSDT-1h-2023-03.zip.CHECKSUM"
    p.write_text("0" * 64 + "  BTCUSDT-1h-2023-03.zip\n")
    with pytest.raises(ValueError, match="offline resume incomplete"):
        history.resume_history_bundle(out)
    assert not (out / "resume_manifest.json").exists()
    attempt = read_json(next((out / "resume_attempts").iterdir()))
    assert len(attempt["failures"]) == 1 and len(attempt["original_failures"]) == 1


def test_analyze_rechecks_checksum_and_original_identity(tmp_path):
    out = make_legacy_bundle(tmp_path)
    history.resume_history_bundle(out)
    p = out / "archives/BTCUSDT-1h-2023-03.zip.CHECKSUM"
    p.write_text("0" * 64 + "  BTCUSDT-1h-2023-03.zip\n")
    with pytest.raises(ValueError, match="checksum"):
        history.analyze_history_bundle(out)


def test_resume_rejects_manifest_escape(tmp_path):
    out = make_legacy_bundle(tmp_path)
    manifest = read_json(out / "manifest.json")
    manifest["files"][0]["path"] = "../elsewhere.zip"
    (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="archive path"):
        history.resume_history_bundle(out)


def test_resume_rejects_even_hash_matching_symlink_evidence(tmp_path):
    out = make_legacy_bundle(tmp_path)
    p = out / "archives/BTCUSDT-1h-2023-01.zip"
    target = tmp_path / "outside.zip"
    p.rename(target)
    p.symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        history.resume_history_bundle(out)


def test_validation_year_does_not_change_training_targets(tmp_path):
    original = make_legacy_bundle(tmp_path / "original")
    changed = make_legacy_bundle(tmp_path / "changed")
    manifest = read_json(changed / "manifest.json")

    def alternating_prices(rows):
        for i, row in enumerate(rows):
            price = 100 + 10 * (i % 2)
            row[1:5] = [price] * 4
            row[7] = row[5] * price
            row[10] = row[9] * price
        return rows

    # Change every validation month's distribution; training bytes stay identical.
    for month in range(1, 13):
        name = f"BTCUSDT-1h-2024-{month:02d}.zip"
        raw = monthly_bytes(year=2024, month=month, transform=alternating_prices)
        (changed / "archives" / name).write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        (changed / "archives" / (name + ".CHECKSUM")).write_text(f"{digest}  {name}\n")
        descriptor = next(r for r in manifest["files"] if r["year"] == 2024 and r["month"] == month)
        descriptor.update(sha256=digest, bytes=len(raw))
    (changed / "manifest.json").write_text(json.dumps(manifest))
    before = history.resume_history_bundle(original)["profiles"]["BTCUSDT"]
    after = history.resume_history_bundle(changed)["profiles"]["BTCUSDT"]
    assert after["training_targets"] == before["training_targets"]
    assert after["development_validation_observed"]["hourly_log_return_std"] > 0
    assert before["development_validation_observed"]["hourly_log_return_std"] == 0
