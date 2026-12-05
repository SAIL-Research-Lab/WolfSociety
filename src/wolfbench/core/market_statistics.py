"""Development-only descriptive measurements for the official LOBSTER sample."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from wolfbench.artifacts import file_sha256

from .data_audit import archive_inventory


def describe_lobster_level_one(archive_path: Path) -> dict:
    inventory = archive_inventory(Path(archive_path))
    if any(not item["safe_relative_path"] for item in inventory):
        raise ValueError("unsafe or duplicate archive members")
    with zipfile.ZipFile(archive_path) as archive:
        selected, identities = {}, set()
        for kind, columns in (
            ("orderbook", ["ask_price", "ask_size", "bid_price", "bid_size"]),
            ("message", ["seconds", "type", "order_id", "size", "price", "direction"]),
        ):
            names = [n for n in archive.namelist() if n.endswith(f"_{kind}_1.csv")]
            if len(names) != 1 or archive.getinfo(names[0]).file_size > 100_000_000:
                raise ValueError("requires exactly one bounded level-one CSV per kind")
            with archive.open(names[0]) as stream:
                frame = pd.read_csv(stream, header=None)
            if frame.shape[1] != len(columns) or frame.empty or frame.isna().any().any():
                raise ValueError("unexpected or missing LOBSTER fields")
            frame.columns = columns
            frame = frame.apply(pd.to_numeric, errors="raise")
            if not np.isfinite(frame.to_numpy(dtype=float)).all():
                raise ValueError("LOBSTER fields must be finite")
            identities.add(names[0].removesuffix(f"_{kind}_1.csv"))
            selected[kind] = frame
    book, message = selected["orderbook"], selected["message"]
    if len(book) != len(message) or len(identities) != 1:
        raise ValueError("message/book row alignment mismatch")
    if (
        (message.seconds < 0).any()
        or (message.seconds >= 86400).any()
        or (message.seconds.diff() < 0).any()
    ):
        raise ValueError("message timestamps must be ordered seconds within the same day")
    integral = pd.concat([book, message.drop(columns="seconds")], axis=1)
    if (
        not (integral % 1 == 0).all().all()
        or (book[["ask_size", "bid_size"]] < 0).any().any()
        or (message["size"] < 0).any()
    ):
        raise ValueError(
            "prices/IDs/quantities require integer units; quantities must be nonnegative"
        )
    valid = (
        (book.ask_price > 0)
        & (book.bid_price > 0)
        & (book.ask_price < 9_999_999_999)
        & (book.bid_price < 9_999_999_999)
    )
    quotes = book.loc[valid]
    if quotes.empty:
        raise ValueError("no valid two-sided quotes")
    mid = (quotes.ask_price + quotes.bid_price) / 2

    def quantiles(series):
        return {
            str(q): float(value)
            for q, value in series.quantile([0, 0.1, 0.5, 0.9, 0.99, 1]).items()
        }

    return {
        "purpose": "development_description_only_no_calibration_or_independent_acceptance",
        "archive_sha256": file_sha256(archive_path),
        "sampling": "event-time, post-message book snapshots; repeated snapshots retained; not clock-time weighting",
        "row_count": len(book),
        "valid_bidask_rows": int(valid.sum()),
        "crossed_rows": int((quotes.ask_price < quotes.bid_price).sum()),
        "locked_rows": int((quotes.ask_price == quotes.bid_price).sum()),
        "spread_basis_points_quantiles": quantiles(
            (quotes.ask_price - quotes.bid_price) / mid * 10000
        ),
        "spread_USD_quantiles": quantiles((quotes.ask_price - quotes.bid_price) / 10000),
        "bid_size_shares_quantiles": quantiles(quotes.bid_size),
        "ask_size_shares_quantiles": quantiles(quotes.ask_size),
        "mid_price_USD_quantiles": quantiles(mid / 10000),
        "visible_execution_events": int((message.type == 4).sum()),
        "hidden_execution_events": int((message.type == 5).sum()),
        "limitations": [
            "one sample archive does not establish cross-day or target-community validity",
            "level-1 depth only",
            "order IDs do not identify people",
            "event-weighted statistics are not calendar-time validation",
            "no fitted simulator or frozen equivalence tolerance",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = describe_lobster_level_one(args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"rows": result["row_count"], "purpose": result["purpose"]}))


if __name__ == "__main__":
    main()
