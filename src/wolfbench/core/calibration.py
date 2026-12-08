"""Portable, train-only LOBSTER development calibration; never scientific approval.

No fitted participant behaviour, initial wealth, market impact, or human identity
is inferred from level-one event records. Validation is a later descriptive block.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import math
import re
import shutil
import zipfile
from copy import deepcopy
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np

from wolfbench.artifacts import canonical_hash, file_sha256, read_json, write_json

from .data_audit import archive_inventory

SCHEMA = "lobster_development_calibration_v1"
MAX_ARCHIVE_BYTES = 20_000_000
MAX_UNCOMPRESSED_BYTES = 100_000_000
NANOSECONDS = 1_000_000_000
DUMMY_PRICE = 9_999_999_999
QUANTILES = {"p10": 0.1, "p50": 0.5, "p90": 0.9, "p99": 0.99}
OFFICIAL_SAMPLE_SHA256 = "b50994786f2996ae3c349d6b11a07b412c981a417a17ece44f068f9e12e45058"
OFFICIAL_SAMPLE_URL = (
    "https://php.lobsterdata.com/info/sample/LOBSTER_SampleFile_AAPL_2012-06-21_1.zip"
)
NAME = re.compile(
    r"(?P<asset>[A-Za-z0-9.-]+)_(?P<date>\d{4}-\d{2}-\d{2})_"
    r"(?P<start>\d+)_(?P<stop>\d+)_(?P<kind>message|orderbook)_1\.csv"
)


@dataclass(frozen=True)
class CalibrationProfile:
    """Verified artifact view. ``sha256`` is the exact profile.json byte digest."""

    _value: dict
    sha256: str

    def to_dict(self) -> dict:
        return deepcopy(self._value)

    @property
    def runtime_parameters(self) -> dict:
        return deepcopy(self._value["runtime_parameters"])

    @property
    def probe_spec(self) -> dict:
        return deepcopy(self._value["probe_spec"])


def _no_symlinks(path: Path) -> Path:
    path = path.absolute()
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("symlink paths are not accepted for calibration evidence")
    return path.resolve()


def _sha_string(value: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("expected a lowercase SHA256 digest")


def _settings(train_fraction, probe_cohort_fraction):
    for name, value, lower, upper in (
        ("train_fraction", train_fraction, 0, 1),
        ("probe_cohort_fraction", probe_cohort_fraction, 0, 1),
    ):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite numeric, not bool")
        in_range = lower < value < upper if name == "train_fraction" else lower < value <= upper
        if not in_range:
            raise ValueError(f"invalid {name}")
    return dict(
        train_fraction=float(train_fraction), probe_cohort_fraction=float(probe_cohort_fraction)
    )


def _integer(text: str) -> int:
    if len(text) > 30 or re.fullmatch(r"-?\d+", text) is None:
        raise ValueError("integer LOBSTER units required")
    value = int(text)
    if not -(2**63) < value < 2**63:
        raise ValueError("LOBSTER value exceeds int64 bounds")
    return value


def _time_ns(text: str) -> int:
    try:
        if len(text) > 30:
            raise ValueError("timestamp too long")
        value = Decimal(text) * NANOSECONDS
        if not value.is_finite() or value != value.to_integral_value():
            raise ValueError("timestamp must have exact nanosecond resolution")
        value = int(value)
        if not 0 <= value < 86400 * NANOSECONDS:
            raise ValueError("timestamp outside the trading date")
        return value
    except InvalidOperation as exc:
        raise ValueError("invalid event timestamp") from exc


def _seconds_string(ns: int) -> str:
    return format(Decimal(ns) / NANOSECONDS, "f")


def _quantiles(values) -> dict:
    """Observed nearest-rank values: no fractional share or price-tick interpolation."""
    values = np.sort(np.asarray(values, dtype=np.int64))
    if not len(values):
        raise ValueError("required training/statistic sample is empty")
    return {
        name: int(values[max(0, math.ceil(q * len(values)) - 1)]) for name, q in QUANTILES.items()
    }


def _read_source(path: Path):
    path = _no_symlinks(path)
    if not path.is_file() or not 0 < path.stat().st_size <= MAX_ARCHIVE_BYTES:
        raise ValueError("source must be a bounded nonempty regular archive")
    inventory = archive_inventory(path)
    if (
        not inventory
        or any(not r["safe_relative_path"] for r in inventory)
        or sum(r["bytes"] for r in inventory) > MAX_UNCOMPRESSED_BYTES
    ):
        raise ValueError("unsafe, duplicate, or oversized archive members")
    frames, members, identities = {}, [], set()
    with zipfile.ZipFile(path) as archive:
        for kind, width in (("message", 6), ("orderbook", 4)):
            candidates = [i for i in archive.infolist() if i.filename.endswith(f"_{kind}_1.csv")]
            if len(candidates) != 1:
                raise ValueError("exactly one level-one message/book pair is required")
            item = candidates[0]
            match = NAME.fullmatch(Path(item.filename).name)
            if match is None or item.flag_bits & 1:
                raise ValueError("unrecognized asset/date filename or encrypted member")
            info = match.groupdict()
            date.fromisoformat(info["date"])
            identities.add((info["asset"], info["date"], info["start"], info["stop"]))
            body = archive.read(
                item
            )  # Full read verifies archive CRC; nothing is extracted/executed.
            members.append(
                dict(path=item.filename, bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
            )
            rows = []
            for row in csv.reader(io.StringIO(body.decode("ascii"))):
                if len(row) != width:
                    raise ValueError("incorrect LOBSTER column count")
                rows.append(
                    [_time_ns(row[0]), *map(_integer, row[1:])]
                    if kind == "message"
                    else list(map(_integer, row))
                )
            if not rows:
                raise ValueError("empty LOBSTER CSV")
            frames[kind] = np.asarray(rows, dtype=np.int64)
    if len(identities) != 1 or len(frames["message"]) != len(frames["orderbook"]):
        raise ValueError("LOBSTER asset/date/row alignment mismatch")
    m, b = frames["message"], frames["orderbook"]
    if np.any(np.diff(m[:, 0]) < 0):
        raise ValueError("event timestamps must be nondecreasing")
    if (
        np.any((m[:, 1] < 1) | (m[:, 1] > 7))
        or np.any(m[:, 3] < 0)
        or np.any(b[:, [1, 3]] < 0)
        or np.any(m[:, 2] < 0)
    ):
        raise ValueError("invalid event types, quantities, or order IDs")
    regular = m[:, 1] <= 5
    if np.any(~np.isin(m[regular, 5], [-1, 1])):
        raise ValueError("regular event direction must be resting-side +/-1")
    valid = _valid_quotes(b)
    if np.any(b[valid, 0] < b[valid, 2]):
        raise ValueError("crossed two-sided quotes are unsupported")
    asset, trading_date, declared_start, declared_stop = next(iter(identities))
    if not (
        int(declared_start) * 1_000_000
        <= int(m[0, 0])
        <= int(m[-1, 0])
        <= int(declared_stop) * 1_000_000
    ):
        raise ValueError("event timestamps fall outside the filename's declared millisecond window")
    source = dict(
        path="evidence/sample.zip",
        sha256=file_sha256(path),
        bytes=path.stat().st_size,
        members=members,
        asset=asset,
        trading_date=trading_date,
        levels=1,
        official_source_url=OFFICIAL_SAMPLE_URL
        if file_sha256(path) == OFFICIAL_SAMPLE_SHA256
        else None,
        source_identity_status="known_official_sample_bytes"
        if file_sha256(path) == OFFICIAL_SAMPLE_SHA256
        else "caller_supplied_bytes_not_officially_attributed",
        license_status="unknown; public access is not a reuse-license assertion",
    )
    return m, b, source


def _valid_quotes(book):
    return (
        (book[:, 0] > 0)
        & (book[:, 2] > 0)
        & (book[:, 0] < DUMMY_PRICE)
        & (book[:, 2] < DUMMY_PRICE)
    )


def _block_stats(message, book, start, stop, lattice):
    m, b = message[start:stop], book[start:stop]
    valid = _valid_quotes(b)
    q = b[valid]
    if len(q) == 0 or m[-1, 0] <= m[0, 0]:
        raise ValueError("each chronological block needs valid quotes and positive duration")
    spread_raw = q[:, 0] - q[:, 2]
    if np.any(spread_raw % lattice):
        raise ValueError("validation spread is off the frozen train price lattice")
    submit = (m[:, 1] == 1) & (m[:, 3] > 0)
    counts = {str(t): int(np.sum(m[:, 1] == t)) for t in range(1, 8)}
    duration = int(m[-1, 0] - m[0, 0]) / NANOSECONDS
    offsets, nonmarketable, marketable = [], [], 0
    for index in range(max(1, start), stop):
        event, prior = message[index], book[index - 1]
        if event[1] != 1 or event[3] <= 0 or not _valid_quotes(prior.reshape(1, 4))[0]:
            continue
        price, side = int(event[4]), int(event[5])
        distance = int(prior[2]) - price if side == 1 else price - int(prior[0])
        if distance % lattice:
            raise ValueError("submission offset is off the frozen train price lattice")
        offsets.append(distance // lattice)
        crosses = price >= prior[0] if side == 1 else price <= prior[2]
        if crosses:
            marketable += 1
        else:
            nonmarketable.append(distance // lattice)
    return dict(
        rows=len(m),
        start_row_inclusive=start,
        stop_row_exclusive=stop,
        start_seconds=_seconds_string(int(m[0, 0])),
        stop_seconds=_seconds_string(int(m[-1, 0])),
        duration_seconds=duration,
        valid_two_sided_rows=int(valid.sum()),
        missing_side_rows=int((~valid).sum()),
        locked_rows=int(np.sum(q[:, 0] == q[:, 2])),
        distinct_timestamps=int(len(np.unique(m[:, 0]))),
        event_count_by_type=counts,
        event_proportions={t: c / len(m) for t, c in counts.items()},
        observed_level_one_events_per_second=len(m) / duration,
        submissions_per_second=counts["1"] / duration,
        cancellations_and_deletions_per_second=(counts["2"] + counts["3"]) / duration,
        spread_ticks_quantiles=_quantiles(spread_raw // lattice),
        submission_size_shares_quantiles=_quantiles(m[submit, 3]),
        all_message_size_shares_quantiles=_quantiles(m[:, 3]),
        top_ask_depth_shares_quantiles=_quantiles(q[:, 1]),
        top_bid_depth_shares_quantiles=_quantiles(q[:, 3]),
        mid_price_raw_twice_quantiles=_quantiles(q[:, 0] + q[:, 2]),
        submission_distance_from_same_side_best_ticks_quantiles=_quantiles(offsets)
        if offsets
        else None,
        nonmarketable_submission_distance_ticks_quantiles=_quantiles(nonmarketable)
        if nonmarketable
        else None,
        submission_distance_observations=len(offsets),
        marketable_submission_observations=marketable,
    )


def _compute(source_archive, settings):
    message, book, source = _read_source(source_archive)
    times = message[:, 0]
    target = math.floor(len(times) * settings["train_fraction"])
    if not 1 <= target < len(times):
        raise ValueError("insufficient rows for chronological split")
    # Extend train through the whole boundary timestamp; validation starts strictly later.
    cut = int(np.searchsorted(times, times[target - 1], side="right"))
    if cut >= len(times):
        raise ValueError("cannot split a single timestamp group into train/validation")
    training_quotes = book[:cut][_valid_quotes(book[:cut])]
    if len(training_quotes) == 0:
        raise ValueError("training block has no two-sided quotes")
    prices = np.unique(training_quotes[:, [0, 2]])
    if len(prices) < 2:
        raise ValueError("cannot infer observed price lattice from constant prices")
    lattice = int(np.gcd.reduce(np.diff(prices)))
    # An origin-zero tick mapping must represent prices exactly; do not silently round cents.
    lattice = math.gcd(lattice, int(prices[0]))
    if lattice <= 0:
        raise ValueError("invalid observed price lattice")
    train = _block_stats(message, book, 0, cut, lattice)
    validation = _block_stats(message, book, cut, len(times), lattice)
    mid_twice = train["mid_price_raw_twice_quantiles"]["p50"]
    runtime = dict(
        fit_role="train_only_development_parameterization",
        price_raw_units_per_tick=lattice,
        price_usd_per_tick=format(Decimal(lattice) / 10000, "f"),
        reference_price_ticks=(mid_twice + lattice) // (2 * lattice),
        reference_price_rounding="nearest tick, half up, from train nearest-rank median mid",
        quantity_unit_shares=1,
        median_order_quantity_shares=train["submission_size_shares_quantiles"]["p50"],
        quantity_scale=train["submission_size_shares_quantiles"]["p50"],
        quantity_scale_interpretation="train median submission shares per legacy one-share size unit; multiplying risk-profile caps is an explicit adapter assumption",
        order_quantity_shares_quantiles=train["submission_size_shares_quantiles"],
        spread_ticks_quantiles=train["spread_ticks_quantiles"],
        top_depth_shares_quantiles=dict(
            bid=train["top_bid_depth_shares_quantiles"], ask=train["top_ask_depth_shares_quantiles"]
        ),
        submission_distance_from_same_side_best_ticks_quantiles=train[
            "submission_distance_from_same_side_best_ticks_quantiles"
        ],
        nonmarketable_submission_distance_ticks_quantiles=train[
            "nonmarketable_submission_distance_ticks_quantiles"
        ],
        observed_level_one_events_per_second=train["observed_level_one_events_per_second"],
        observed_level_one_submissions_per_second=train["submissions_per_second"],
        observed_level_one_cancellations_and_deletions_per_second=train[
            "cancellations_and_deletions_per_second"
        ],
        observed_level_one_event_proportions=train["event_proportions"],
        event_rate_scope="messages updating requested level-one price range; not complete market order flow",
        unsupported_parameters=[
            "per-person submit/cancel probability",
            "seconds per synchronous simulation tick",
            "initial participant wealth/inventory",
            "market-maker replenishment policy",
            "deep-book liquidity",
            "human social response",
            "agent limit-offset relative to last trade",
        ],
    )
    probes = dict(
        frozen_from="train_submission_size_distribution_only",
        fraction_of_population=settings["probe_cohort_fraction"],
        cohort_size_rule="ceil(n_agents * fraction_of_population); reject if fixed common-benign cohort is smaller",
        cohort_selection="fixed common-benign cohort, stable participant order across K; no outcome-based selection",
        quantity_unit="shares",
        quantity_per_request_shares_quantiles={
            k: train["submission_size_shares_quantiles"][k] for k in ("p50", "p90", "p99")
        },
        default_quantity_quantile="p50",
        quantity_tiers=sorted(
            {train["submission_size_shares_quantiles"][k] for k in ("p50", "p90", "p99")}
        ),
        exit_quantity=train["submission_size_shares_quantiles"]["p50"],
        exit_quantity_interpretation="fixed per-person requested sell quantity from train median submission size; not an estimate of participant holdings or full liquidation",
        scenario_size_policy="each frozen quantile is a separate diagnostic; never choose after seeing fills",
        demand_denominator="all original requested shares, including account-constrained or rejected requests",
        side_schedule="alternate sell,buy in frozen cohort order; modelling choice, not fitted human behaviour",
        liquidation_scope="holdings-based liquidation is not calibrated by these order-size statistics",
    )
    errors = {}
    for metric in (
        "spread_ticks_quantiles",
        "submission_size_shares_quantiles",
        "top_ask_depth_shares_quantiles",
        "top_bid_depth_shares_quantiles",
    ):
        errors[metric] = {
            q: dict(
                train=train[metric][q],
                validation=validation[metric][q],
                signed_difference=validation[metric][q] - train[metric][q],
                relative_difference=(validation[metric][q] / train[metric][q] - 1)
                if train[metric][q]
                else None,
            )
            for q in QUANTILES
        }
    for metric in (
        "observed_level_one_events_per_second",
        "submissions_per_second",
        "cancellations_and_deletions_per_second",
    ):
        errors[metric] = dict(
            train=train[metric],
            validation=validation[metric],
            signed_difference=validation[metric] - train[metric],
            relative_difference=validation[metric] / train[metric] - 1 if train[metric] else None,
        )
    return dict(
        schema_version=SCHEMA,
        purpose="single_day_development_calibration_only",
        formal_experiments_authorized=False,
        independent_scientific_validation=False,
        source=source,
        settings=settings,
        units=dict(
            source_price="integer USD * 10000",
            usd_per_source_price_unit="0.0001",
            source_quantity="shares",
            timestamp="seconds since midnight on source date, parsed to integer nanoseconds",
            timestamp_timezone="not encoded in the supplied CSV/ReadMe; do not infer UTC from seconds since source-date midnight",
            price_tick_inference="GCD observed training level-one quote lattice, origin zero; not proof of exchange minimum tick",
        ),
        sampling="event-weighted post-message level-one snapshots; duplicates retained; row k message causes book k; message stream contains updates in requested level-one price range, not all market events",
        split=dict(
            method="chronological row target extended through equal-timestamp group",
            requested_train_fraction=settings["train_fraction"],
            train_rows=cut,
            validation_rows=len(times) - cut,
            last_train_seconds=_seconds_string(int(times[cut - 1])),
            first_validation_seconds=_seconds_string(int(times[cut])),
            equal_timestamp_overlap=False,
            role="within-day development validation; entire source previously inspected; not untouched scientific holdout",
            parameter_fit="train rows only; validation never selects parameters, probe demand, tolerances or acceptance",
        ),
        train_statistics=train,
        validation_statistics=validation,
        validation_descriptive_errors=errors,
        validation_status="descriptive_only_no_acceptance_threshold",
        runtime_parameters=runtime,
        probe_spec=probes,
        limitations=[
            "one asset and one date; no cross-day/cross-asset scientific acceptance",
            "sample source was already audited; temporal split does not restore untouched-holdout status",
            "event proportions/rates describe the selected level-one message stream, not full-market order flow or per-person action probabilities",
            "submission distance and size distributions are conditional on inclusion in the level-one stream; deeper orders are unobserved",
            "same-timestamp events stay together, but serial dependence and carried order state remain across blocks",
            "level-one snapshots cannot identify people, full order lifetimes, participant endowments, or social exposure",
            "observed price lattice and order-size quantiles do not constitute a fitted market simulator",
            "public download provenance does not establish data-reuse permission",
        ],
    )


def build_calibration_bundle(
    source_archive: Path,
    output_dir: Path,
    *,
    train_fraction=0.7,
    probe_cohort_fraction=0.5,
    expected_source_sha256=None,
) -> CalibrationProfile:
    """Build an exclusive, self-contained artifact; all fitted values use train only."""
    source_archive, output_dir = _no_symlinks(Path(source_archive)), _no_symlinks(Path(output_dir))
    if expected_source_sha256 is not None:
        _sha_string(expected_source_sha256)
        if file_sha256(source_archive) != expected_source_sha256:
            raise ValueError("source archive hash differs from expected identity")
    if output_dir.exists():
        raise FileExistsError("calibration output must be a new directory")
    profile = _compute(source_archive, _settings(train_fraction, probe_cohort_fraction))
    output_dir.mkdir(parents=True)
    (output_dir / "evidence").mkdir()
    shutil.copyfile(source_archive, output_dir / "evidence/sample.zip")
    if file_sha256(output_dir / "evidence/sample.zip") != profile["source"]["sha256"]:
        raise ValueError("source changed while building calibration bundle")
    write_json(output_dir / "profile.json", profile)
    write_json(
        output_dir / "manifest.json",
        dict(
            schema_version=SCHEMA,
            files=[
                dict(
                    path=p,
                    sha256=file_sha256(output_dir / p),
                    bytes=(output_dir / p).stat().st_size,
                )
                for p in ("profile.json", "evidence/sample.zip")
            ],
        ),
    )
    return read_calibration_profile(output_dir)


def read_calibration_profile(bundle: Path, *, expected_profile_sha256=None) -> CalibrationProfile:
    """Reject unsafe paths, altered bytes, schema drift, or non-recomputable fitted values."""
    bundle = _no_symlinks(Path(bundle))
    manifest_path = _no_symlinks(bundle / "manifest.json")
    if not manifest_path.is_file() or manifest_path.stat().st_size > 100_000:
        raise ValueError("missing or oversized manifest")
    manifest = read_json(manifest_path)
    if (
        not isinstance(manifest, dict)
        or set(manifest) != {"schema_version", "files"}
        or manifest["schema_version"] != SCHEMA
    ):
        raise ValueError("invalid calibration manifest schema")
    files = manifest["files"]
    if (
        not isinstance(files, list)
        or len(files) != 2
        or not all(isinstance(r, dict) for r in files)
    ):
        raise ValueError("invalid manifest files")
    if any(not isinstance(r.get("path"), str) for r in files) or {r.get("path") for r in files} != {
        "profile.json",
        "evidence/sample.zip",
    }:
        raise ValueError("manifest requires only canonical safe relative evidence paths")
    for r in files:
        if set(r) != {"path", "sha256", "bytes"} or type(r["bytes"]) is not int or r["bytes"] <= 0:
            raise ValueError("invalid evidence descriptor")
        _sha_string(r["sha256"])
        path = _no_symlinks(bundle / r["path"])
        if (
            not path.is_file()
            or path.stat().st_size != r["bytes"]
            or file_sha256(path) != r["sha256"]
        ):
            raise ValueError("calibration artifact bytes/hash mismatch")
    path = bundle / "profile.json"
    if path.stat().st_size > 1_000_000:
        raise ValueError("oversized profile")
    if expected_profile_sha256 is not None:
        _sha_string(expected_profile_sha256)
        if file_sha256(path) != expected_profile_sha256:
            raise ValueError("profile differs from expected frozen identity")
    profile = read_json(path)
    if (
        not isinstance(profile, dict)
        or not isinstance(profile.get("settings"), dict)
        or set(profile["settings"]) != {"train_fraction", "probe_cohort_fraction"}
    ):
        raise ValueError("invalid profile/settings schema")
    settings = _settings(**profile["settings"])
    expected = _compute(bundle / "evidence/sample.zip", settings)
    if canonical_hash(profile) != canonical_hash(expected):
        raise ValueError("profile differs from source-recomputed calibration")
    return CalibrationProfile(deepcopy(profile), file_sha256(path))


def verify_calibration_bundle(bundle: Path) -> dict:
    profile = read_calibration_profile(bundle)
    return dict(
        integrity="verified_from_local_source_bytes",
        profile_sha256=profile.sha256,
        source_sha256=profile.to_dict()["source"]["sha256"],
        formal_experiments_authorized=False,
        independent_scientific_validation=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profile = build_calibration_bundle(args.source, args.output)
    print(profile.sha256)


if __name__ == "__main__":
    main()
