"""Fixed day-three forecasting rules and paired out-of-sample comparisons.

Only the public population size and the exchange's pre-policy market observations
enter a model. Social information, treatment status and seller labels never do.
"""

from collections import defaultdict
from math import log1p
from statistics import mean

import numpy as np

from .matrix import BRIDGE, BRIDGE_SEEDS

_BASE = (
    "log_depth",
    "volatility",
    "imbalance",
    "bid_hhi",
    "buyer_hhi",
    "log_volume",
    "seller_share",
    "pair_coverage",
    "overlap",
    "overlap_thin",
)
_GEOMETRY = _BASE + ("curvature", "curvature_thin")
COLUMNS = {
    "mean": (),
    "depth": ("log_depth",),
    "simple": _BASE,
    "curvature": _GEOMETRY,
    "flow": _GEOMETRY + ("flow_change",),
}
PENALTY = 0.25
TARGETS = ("risk", "gain")
COMPARISONS = (("simple", "curvature"), ("curvature", "flow"))


def _inputs(n, market):
    depth = market["exchange_bid_quantity"] / n
    result = {
        "log_depth": log1p(depth),
        "volatility": market["observed_volatility"],
        "log_volume": log1p(market["traded_quantity"] / n),
        "seller_share": market["seller_count"] / n,
        **{k: market[k] for k in ("imbalance", "bid_hhi", "buyer_hhi", "pair_coverage")},
    }
    for name in ("overlap", "curvature"):
        x = market[name]
        result[name] = x
        result[name + "_thin"] = None if x is None else x / (1 + depth)
    c, f = market["curvature"], market["flow_curvature"]
    result["flow_change"] = None if c is None or f is None else f - c
    return result


def _column_values(row, columns):
    inputs = _inputs(row["retail"], row["features"])
    return [inputs[k] for k in columns]


def _fit(rows, labels, columns):
    # Fit only on observed labels. Centering at the training mean imputes
    # missing inputs to zero on the standardized scale. Never drop a test row.
    if not rows:
        raise ValueError("no observed training labels")
    y = np.asarray(labels, dtype=float)
    x = np.array([_column_values(r, columns) for r in rows], dtype=float)
    valid = ~np.isnan(x)
    counts = valid.sum(axis=0)
    center = np.nansum(x, axis=0) / np.maximum(counts, 1)
    xc = np.where(valid, x - center, 0.0)
    scale = xc.std(axis=0)
    scale[scale < 1e-12] = 0
    z = xc / np.where(scale == 0, 1, scale)
    offset = float(y.mean())
    coefs = np.linalg.solve(z.T @ z + len(y) * PENALTY * np.eye(len(columns)), z.T @ (y - offset))
    return {
        "n": len(rows),
        "intercept": offset,
        "constant_target": bool(np.ptp(y) < 1e-12),
        "columns": list(columns),
        "observed": counts.tolist(),
        "center": center.tolist(),
        "scale": scale.tolist(),
        "coefficients": coefs.tolist(),
    }


def fit_models(candidates, labels):
    models = {name: {} for name in COLUMNS}
    for target in TARGETS:
        ids = [i for i in sorted(candidates) if labels[i][target] is not None]
        rows = [candidates[i] for i in ids]
        values = [labels[i][target] for i in ids]
        for name, columns in COLUMNS.items():
            models[name][target] = _fit(rows, values, columns)
    return models


def _predict(row, model, columns, target):
    if model["columns"] != list(columns):
        raise ValueError("forecast columns differ from the frozen protocol")
    value = model["intercept"]
    for x, mu, sd, w in zip(
        _column_values(row, columns),
        model["center"],
        model["scale"],
        model["coefficients"],
        strict=True,
    ):
        if x is not None and sd:
            value += (x - mu) * w / sd
    if not np.isfinite(value):
        raise ValueError("nonfinite forecast")
    return min(1.0, max(0.0 if target == "risk" else -1.0, value))


def predict(models, row):
    return {
        name: {target: _predict(row, models[name][target], columns, target) for target in TARGETS}
        for name, columns in COLUMNS.items()
    }


def _contrast(stage, errors):
    # Positive means the more complex model reduced absolute prediction error.
    by_seed = defaultdict(list)
    for seed, change in errors:
        by_seed[seed].append(change)
    results = {str(s): mean(ds) if None not in ds else None for s, ds in sorted(by_seed.items())}
    ds = list(results.values())
    report = {"by_seed": results, "mean_reduction": None, "bootstrap_95": None}
    if not results or None in ds:
        return {**report, "status": "incomplete"}
    report["mean_reduction"] = mean(ds)
    if stage != BRIDGE:
        return {**report, "status": "descriptive"}
    if set(by_seed) != set(BRIDGE_SEEDS):
        raise ValueError("R requires all forty planned seeds")
    x = np.array([results[str(s)] for s in BRIDGE_SEEDS]).reshape(-1, 2).T
    if (np.ptp(x, axis=1) < 1e-12).any():
        return {**report, "status": "degenerate_stratum"}
    draws = np.random.default_rng(41730).integers(x.shape[1], size=(2, 5000, x.shape[1]))
    means = x[np.arange(2)[:, None, None], draws].mean(axis=(0, 2))
    return {
        **report,
        "status": "pointwise",
        "bootstrap_95": np.quantile(means, [0.025, 0.975]).tolist(),
    }


def forecast_scores(stage, rows, labels):
    report = {}
    for target in TARGETS:
        metrics = {}
        changes = defaultdict(list)
        for row in rows:
            y = labels[row["candidate_id"]][target]
            pred = row["predictions"]
            for a, b in COMPARISONS:
                reduction = (
                    None if y is None else abs(pred[a][target] - y) - abs(pred[b][target] - y)
                )
                changes[f"{a}_minus_{b}"].append((row["seed"], reduction))
        for name in COLUMNS:
            residuals = [
                r["predictions"][name][target] - labels[r["candidate_id"]][target]
                for r in rows
                if labels[r["candidate_id"]][target] is not None
            ]
            metrics[name] = {
                "planned": len(rows),
                "observed": len(residuals),
                "mae": mean(map(abs, residuals)) if len(residuals) == len(rows) else None,
                "bias": mean(residuals) if len(residuals) == len(rows) else None,
            }
        report[target] = {
            "metrics": metrics,
            "comparisons": {k: _contrast(stage, v) for k, v in changes.items()},
        }
    return report
