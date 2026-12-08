"""Public hourly spot-market calibration targets, distinct from order-book data.

Only training-year bars set targets. Later-year comparisons are development
validation, never an untouched final holdout or an identified impact model.
"""

from __future__ import annotations

import calendar
import csv
import hashlib
import io
import math
import re
import stat
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from wolfbench.artifacts import canonical_hash, file_sha256, read_json, write_json

BASE = "https://data.binance.vision/data/spot/monthly/klines"
DOCS = "https://github.com/binance/binance-public-data"


def _download(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        value = response.read(2_000_001)
    if len(value) > 2_000_000 or not value:
        raise ValueError("public monthly file empty or exceeds bounded download size")
    return value


def parse_month(raw: bytes, symbol: str, year: int, month: int) -> list[dict]:
    """Retain valid partial/nontrade bars; gaps remain explicit, never interpolated."""
    if (
        not isinstance(raw, bytes)
        or not 0 < len(raw) <= 2_000_000
        or not isinstance(symbol, str)
        or re.fullmatch(r"[A-Z0-9]{3,16}", symbol) is None
        or type(year) is not int
        or not 2018 <= year <= 2025
        or type(month) is not int
        or not 1 <= month <= 12
    ):
        raise ValueError("invalid bounded monthly identity/archive")
    name = f"{symbol}-1h-{year}-{month:02d}.csv"
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if archive.namelist() != [name]:
            raise ValueError("unexpected or oversized monthly archive member")
        item = archive.getinfo(name)
        if (
            item.file_size > 10_000_000
            or item.flag_bits & 1
            or stat.S_ISLNK(item.external_attr >> 16)
        ):
            raise ValueError("oversized, encrypted or symbolic monthly archive member")
        content = archive.read(name).decode("utf-8")
    records = []
    factor = 1_000_000 if year >= 2025 else 1000
    for row in csv.reader(io.StringIO(content)):
        if len(row) != 12:
            raise ValueError("expected twelve hourly kline columns")
        if any(re.fullmatch(r"\d{1,20}", row[i]) is None for i in (0, 6, 8)):
            raise ValueError("timestamps/trade counts must be unsigned integer units")
        opened, closed, trades = int(row[0]), int(row[6]), int(row[8])
        stamp = datetime.fromtimestamp(opened // factor, tz=timezone.utc)
        values = [float(row[i]) for i in (1, 2, 3, 4, 5, 7, 9, 10)]
        if any(not math.isfinite(x) for x in values):
            raise ValueError("nonfinite market bar")
        op, high, low, close, volume, quote, buy_base, buy_quote = values
        if (
            stamp.year != year
            or stamp.month != month
            or opened % (3600 * factor)
            or not opened <= closed <= opened + 3600 * factor - 1
            or min(op, high, low, close) <= 0
            or not low <= min(op, close) <= max(op, close) <= high
            or min(volume, quote, buy_base, buy_quote, trades) < 0
            or buy_base > volume + 1e-8
            or buy_quote > quote + 1e-6
            or (trades == 0 and (volume != 0 or quote != 0 or not op == high == low == close))
            or (trades > 0 and (volume <= 0 or quote <= 0))
        ):
            raise ValueError("invalid bar units, calendar, OHLC bounds or volume")
        complete = closed == opened + 3600 * factor - 1
        records.append(
            {
                "timestamp_seconds": opened // factor,
                "open": op,
                "high": high,
                "low": low,
                "close": close,
                "volume_base": volume,
                "volume_quote": quote,
                "trades": trades,
                "open_timestamp_raw": opened,
                "close_timestamp_raw": closed,
                "timestamp_units_per_second": factor,
                "interval_complete": complete,
                "has_trades": trades > 0,
                "return_eligible": complete and trades > 0,
                "quality_flags": ([] if complete else ["partial_interval"])
                + ([] if trades else ["no_trades"]),
            }
        )
    if not records or any(
        b["timestamp_seconds"] <= a["timestamp_seconds"] for a, b in zip(records, records[1:])
    ):
        raise ValueError("empty, duplicate or unordered hourly bars")
    return records


def bar_statistics(records: list[dict]) -> dict:
    if len(records) < 48:
        raise ValueError("insufficient market observations")
    times = np.array([r["timestamp_seconds"] for r in records], dtype=np.int64)
    delta = np.diff(times)
    if np.any(delta <= 0) or np.any(delta % 3600):
        raise ValueError("duplicate, unordered or off-hour grouped records")
    close = np.array([r["close"] for r in records])
    eligible = np.array([r["return_eligible"] for r in records], dtype=bool)
    pairs = (delta == 3600) & eligible[:-1] & eligible[1:]
    returns = np.diff(np.log(close))[pairs]
    volume = np.array([r["volume_base"] for r in records])[eligible]
    trades = np.array([r["trades"] for r in records])[eligible]
    if len(returns) < 2 or len(volume) < 2:
        raise ValueError("insufficient adjacent complete traded observations")

    def quantiles(values):
        return {str(q): float(np.quantile(values, q)) for q in (0.1, 0.5, 0.9, 0.99)}

    return {
        "bars": len(records),
        "complete_traded_bars": int(eligible.sum()),
        "partial_bars": sum(not r["interval_complete"] for r in records),
        "nontrade_bars": sum(not r["has_trades"] for r in records),
        "missing_hours_between_first_and_last": int(np.sum(delta // 3600 - 1)),
        "usable_hourly_return_pairs": int(pairs.sum()),
        "excluded_nonconsecutive_return_pairs": int(np.sum(delta != 3600)),
        "excluded_partial_or_nontrade_adjacent_pairs": int(np.sum((delta == 3600) & ~pairs)),
        "hourly_log_return_std": float(returns.std(ddof=1)),
        "absolute_hourly_return": quantiles(np.abs(returns)),
        "hourly_base_volume": quantiles(volume),
        "hourly_trade_count": quantiles(trades),
        "bar_average_trade_base_quantity": quantiles(volume / trades),
        "first_timestamp": records[0]["timestamp_seconds"],
        "last_timestamp": records[-1]["timestamp_seconds"],
        "sampling": "returns only between consecutive UTC hours with two complete traded bars; volume/size targets use complete traded bars",
        "limitations": [
            "partial/nontrade bars remain in evidence/quality counts; excluded from target samples",
            "bar-average trade size is not the distribution of individual order sizes",
            "OHLCV does not identify spread, depth, cancellations, impact, wealth or people",
        ],
    }


def build_history_bundle(
    output: Path,
    *,
    symbols=("BTCUSDT", "ETHUSDT"),
    train_year=2023,
    validation_year=2024,
    download=_download,
) -> dict:
    if (
        not symbols
        or len(set(symbols)) != len(symbols)
        or len(symbols) > 4
        or any(
            not isinstance(s, str) or re.fullmatch(r"[A-Z0-9]{3,16}", s) is None for s in symbols
        )
        or type(train_year) is not int
        or type(validation_year) is not int
        or not 2018 <= train_year < validation_year <= 2025
    ):
        raise ValueError("invalid bounded chronological public-market specification")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "archives").mkdir()
    protocol = {
        "source": DOCS,
        "symbols": list(symbols),
        "interval": "1h",
        "train_year": train_year,
        "development_validation_year": validation_year,
        "validation_role": "development_validation_inspected_by_this_pipeline",
        "final_holdout": "not_acquired_or_selected_here",
        "market": "Binance spot",
        "units": {
            "price": "quote asset per base asset",
            "volume": "base asset",
            "time": "UTC hour",
        },
    }
    write_json(output / "protocol.json", protocol)

    def fetch(task):
        symbol, year, month = task
        name = f"{symbol}-1h-{year}-{month:02d}.zip"
        url = f"{BASE}/{symbol}/1h/{name}"
        checksum = download(url + ".CHECKSUM").decode("utf-8").strip().split()
        if (
            len(checksum) != 2
            or checksum[1].lstrip("*") != name
            or re.fullmatch(r"[a-f0-9]{64}", checksum[0]) is None
        ):
            raise ValueError("invalid publisher checksum descriptor")
        data = download(url)
        if hashlib.sha256(data).hexdigest() != checksum[0]:
            raise ValueError("publisher checksum mismatch")
        path = output / "archives" / name
        with path.open("xb") as stream:
            stream.write(data)
        with (output / "archives" / (name + ".CHECKSUM")).open("x") as stream:
            stream.write(" ".join(checksum) + "\n")
        # Keep checksum-verified raw evidence even when semantic parsing fails.
        rows = parse_month(data, symbol, year, month)
        return {
            "symbol": symbol,
            "year": year,
            "month": month,
            "path": f"archives/{name}",
            "url": url,
            "sha256": checksum[0],
            "bytes": len(data),
            "bars": len(rows),
        }

    tasks = [
        (s, y, m) for s in symbols for y in (train_year, validation_year) for m in range(1, 13)
    ]
    records, failures = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [(t, pool.submit(fetch, t)) for t in tasks]
        for task, future in futures:
            try:
                records.append(future.result())
            except Exception as exc:
                failures.append(
                    {"task": list(task), "error_type": type(exc).__name__, "error": str(exc)}
                )
    write_json(output / "manifest.json", {"files": records, "failures": failures})
    if failures:
        raise ValueError(
            f"public market acquisition incomplete: {len(failures)} files; see manifest"
        )
    return analyze_history_bundle(output)


def analyze_history_bundle(output: Path) -> dict:
    output = _safe_path(output)
    protocol, tasks = _context(output)
    original = _original_manifest(output, tasks)
    selected = (
        "resume_manifest.json" if (output / "resume_manifest.json").exists() else "manifest.json"
    )
    manifest = read_json(_safe_path(output / selected))
    if selected == "resume_manifest.json":
        if (
            not isinstance(manifest, dict)
            or set(manifest)
            != {
                "schema_version",
                "mode",
                "original_manifest_sha256",
                "original_failures",
                "files",
                "failures",
            }
            or manifest["schema_version"] != "hourly_offline_resume_v1"
            or manifest["mode"] != "existing_local_archives_only_no_network"
            or manifest["original_manifest_sha256"] != file_sha256(output / "manifest.json")
            or manifest["original_failures"] != original["failures"]
        ):
            raise ValueError("offline resume provenance mismatch")
    expected = set(tasks)
    files = manifest["files"]
    if (
        manifest["failures"]
        or len(files) != len(expected)
        or {(r["symbol"], r["year"], r["month"]) for r in files} != expected
    ):
        raise ValueError("incomplete or duplicated historical-data manifest")
    grouped, qualities = {}, []
    for row in sorted(files, key=lambda r: (r["symbol"], r["year"], r["month"])):
        actual, rows = _local_month(output, row["symbol"], row["year"], row["month"])
        if any(key not in actual or value != actual[key] for key, value in row.items()):
            raise ValueError("archive descriptor differs from verified local evidence")
        if selected == "resume_manifest.json" and row != actual:
            raise ValueError("incomplete resumed source/quality descriptor")
        grouped.setdefault((row["symbol"], row["year"]), []).extend(rows)
        qualities.append(
            {
                "symbol": row["symbol"],
                "year": row["year"],
                "month": row["month"],
                **actual["quality"],
            }
        )
    profiles = {}
    for symbol in protocol["symbols"]:
        train = bar_statistics(grouped[symbol, protocol["train_year"]])
        validation = bar_statistics(grouped[symbol, protocol["development_validation_year"]])
        profiles[symbol] = {
            "training_targets": train,
            "development_validation_observed": validation,
            "validation_to_train_volatility_ratio": validation["hourly_log_return_std"]
            / train["hourly_log_return_std"]
            if train["hourly_log_return_std"]
            else None,
            "simulator_fit_status": "not_fitted; empirical targets only",
            "order_book_parameters_identified": False,
        }
    report = {
        "schema_version": "hourly_market_targets_v2",
        "source": DOCS,
        "scope": protocol,
        "profiles": profiles,
        "archive_count": len(files),
        "bars": sum(r["bars"] for r in files),
        "expected_calendar_hours": sum(q["expected_calendar_hours"] for q in qualities),
        "missing_hours": sum(q["missing_hours"] for q in qualities),
        "partial_bars": sum(q["partial_bars"] for q in qualities),
        "nontrade_bars": sum(q["nontrade_bars"] for q in qualities),
        "monthly_quality": qualities,
        "source_archive_bytes": sum(r["bytes"] for r in files),
        "manifest_path": selected,
        "manifest_sha256": file_sha256(output / selected),
        "original_manifest_sha256": file_sha256(output / "manifest.json"),
        "protocol_sha256": file_sha256(output / "protocol.json"),
        "acquisition_failures_preserved": len(original["failures"]),
        "formal_experiments_authorized": False,
        "cross_market_transfer_authorized": False,
        "data_reuse_license_status": "not independently verified; public download is not a license determination",
    }
    _write_once_or_same(output / "market_targets.json", report)
    return report


def _safe_path(path):
    path = Path(path).absolute()
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("symlink historical evidence paths are not accepted")
    return path.resolve()


def month_quality(records, year, month):
    start = int(datetime(year, month, 1, tzinfo=timezone.utc).timestamp())
    expected = set(range(start, start + calendar.monthrange(year, month)[1] * 86400, 3600))
    observed = {r["timestamp_seconds"] for r in records}
    if len(observed) != len(records) or not observed <= expected:
        raise ValueError("monthly calendar identity mismatch")
    missing = sorted(expected - observed)
    exceptional = [
        {
            k: r[k]
            for k in (
                "timestamp_seconds",
                "open_timestamp_raw",
                "close_timestamp_raw",
                "timestamp_units_per_second",
                "trades",
                "quality_flags",
            )
        }
        for r in records
        if r["quality_flags"]
    ]
    return dict(
        expected_calendar_hours=len(expected),
        observed_bars=len(records),
        missing_hours=len(missing),
        missing_open_timestamps_seconds=missing,
        partial_bars=sum(not r["interval_complete"] for r in records),
        nontrade_bars=sum(not r["has_trades"] for r in records),
        exceptional_bars=exceptional,
        status="complete"
        if not missing and not exceptional
        else "observed_with_explicit_gaps_or_flags",
        missing_value_policy="not imputed; not zero volume by assumption",
    )


def _context(output):
    path = _safe_path(output / "protocol.json")
    if not path.is_file() or path.stat().st_size > 100_000:
        raise ValueError("missing or oversized history protocol")
    p = read_json(path)
    keys = {
        "source",
        "symbols",
        "interval",
        "train_year",
        "development_validation_year",
        "validation_role",
        "final_holdout",
        "market",
        "units",
    }
    if not isinstance(p, dict) or set(p) != keys:
        raise ValueError("invalid historical protocol schema")
    if (
        not isinstance(p["symbols"], list)
        or not 1 <= len(p["symbols"]) <= 4
        or any(
            not isinstance(s, str) or re.fullmatch(r"[A-Z0-9]{3,16}", s) is None
            for s in p["symbols"]
        )
        or len(set(p["symbols"])) != len(p["symbols"])
        or type(p["train_year"]) is not int
        or type(p["development_validation_year"]) is not int
        or not 2018 <= p["train_year"] < p["development_validation_year"] <= 2025
        or p["source"] != DOCS
        or p["interval"] != "1h"
        or p["market"] != "Binance spot"
        or p["validation_role"] != "development_validation_inspected_by_this_pipeline"
        or p["final_holdout"] != "not_acquired_or_selected_here"
        or p["units"]
        != dict(price="quote asset per base asset", volume="base asset", time="UTC hour")
    ):
        raise ValueError("invalid historical scope, symbols, units or temporal split")
    return p, [
        (s, y, m)
        for s in p["symbols"]
        for y in (p["train_year"], p["development_validation_year"])
        for m in range(1, 13)
    ]


def _local_month(output, symbol, year, month):
    name = f"{symbol}-1h-{year}-{month:02d}.zip"
    path = _safe_path(output / "archives" / name)
    checksum_path = _safe_path(output / "archives" / (name + ".CHECKSUM"))
    if (
        not path.is_file()
        or not 0 < path.stat().st_size <= 2_000_000
        or not checksum_path.is_file()
        or not 0 < checksum_path.stat().st_size <= 4096
    ):
        raise ValueError("missing or oversized local archive/checksum")
    fields = checksum_path.read_text().strip().split()
    if (
        len(fields) != 2
        or fields[1].lstrip("*") != name
        or re.fullmatch(r"[a-f0-9]{64}", fields[0]) is None
    ):
        raise ValueError("invalid publisher checksum descriptor")
    if file_sha256(path) != fields[0]:
        raise ValueError("publisher checksum mismatch")
    rows = parse_month(path.read_bytes(), symbol, year, month)
    return dict(
        symbol=symbol,
        year=year,
        month=month,
        path=f"archives/{name}",
        url=f"{BASE}/{symbol}/1h/{name}",
        sha256=fields[0],
        bytes=path.stat().st_size,
        checksum_path=f"archives/{name}.CHECKSUM",
        checksum_sha256=file_sha256(checksum_path),
        bars=len(rows),
        quality=month_quality(rows, year, month),
    ), rows


def _original_manifest(output, tasks):
    path = _safe_path(output / "manifest.json")
    if not path.is_file() or path.stat().st_size > 10_000_000:
        raise ValueError("missing or oversized original manifest")
    manifest = read_json(path)
    if (
        not isinstance(manifest, dict)
        or set(manifest) != {"files", "failures"}
        or not isinstance(manifest["files"], list)
        or not isinstance(manifest["failures"], list)
    ):
        raise ValueError("invalid original manifest schema")
    identities = set()
    for row in manifest["files"]:
        if not isinstance(row, dict):
            raise ValueError("invalid original descriptor")
        identity = row.get("symbol"), row.get("year"), row.get("month")
        if identity not in tasks or identity in identities:
            raise ValueError("unexpected or duplicated original identity")
        identities.add(identity)
        s, y, m = identity
        relative = f"archives/{s}-1h-{y}-{m:02d}.zip"
        if row.get("path") != relative:
            raise ValueError("unsafe or mismatched original archive path")
        path = _safe_path(output / relative)
        if (
            not path.is_file()
            or type(row.get("bytes")) is not int
            or path.stat().st_size != row["bytes"]
            or file_sha256(path) != row.get("sha256")
        ):
            raise ValueError("original downloaded evidence bytes/hash changed")
    return manifest


def _write_once_or_same(path, value):
    path = _safe_path(path)
    if not path.exists():
        write_json(path, value)
    elif read_json(path) != value:
        raise ValueError(f"immutable historical artifact differs: {path.name}")


def resume_history_bundle(output: Path) -> dict:
    """Verify local ZIP+CHECKSUM only; keep original failure history and raw bytes."""
    output = _safe_path(output)
    _, tasks = _context(output)
    original = _original_manifest(output, tasks)
    records, failures = [], []
    for task in tasks:
        try:
            records.append(_local_month(output, *task)[0])
        except Exception as exc:
            failures.append(dict(task=list(task), error_type=type(exc).__name__, error=str(exc)))
    attempt = dict(
        schema_version="hourly_offline_resume_v1",
        mode="existing_local_archives_only_no_network",
        original_manifest_sha256=file_sha256(output / "manifest.json"),
        original_failures=original["failures"],
        files=records,
        failures=failures,
    )
    attempts = _safe_path(output / "resume_attempts")
    attempts.mkdir(exist_ok=True)
    _write_once_or_same(attempts / f"{canonical_hash(attempt)}.json", attempt)
    if failures:
        raise ValueError(
            f"offline resume incomplete: {len(failures)} archives; see resume_attempts"
        )
    _write_once_or_same(output / "resume_manifest.json", attempt)
    return analyze_history_bundle(output)
