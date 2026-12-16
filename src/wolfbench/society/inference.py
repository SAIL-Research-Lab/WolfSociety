"""Day-four contrasts for the frozen paired communication replication.

Only call replication_summary on pairs from independently verified batches.
Missing-outcome bounds target the finite planned seeds. Pointwise intervals
assume independent seeds within the two fixed capacity strata. No estimate
here certifies a causal mechanism or a human-population effect.
"""

from functools import lru_cache
from math import exp, lgamma, pi, sqrt

import numpy as np

from .matrix import BRIDGE, BRIDGE_SEEDS, CAPACITIES, ROUTES
from .policy import POLICY_NAMES

_N = len(BRIDGE_SEEDS) // 2
_CAPACITY = {s: CAPACITIES[i % 2] for i, s in enumerate(BRIDGE_SEEDS)}
_BLOCKED = (("blocked", "treated", 1), ("blocked", "clean", -1))
_OPEN = (("open", "treated", 1), ("open", "clean", -1))
_CONTRASTS = {
    "blocked_effect": _BLOCKED,
    "open_effect": _OPEN,
    "blocked_minus_open": _BLOCKED + tuple((r, a, -s) for r, a, s in _OPEN),
    "clean_isolation_cost": (("blocked", "clean", 1), ("open", "clean", -1)),
}
_BOOTSTRAP_SEED = 41730
_RESAMPLES = 5000


@lru_cache(maxsize=1)
def _critical_grid():
    """Invert the Student t density on the design's Welch df range [19, 38].

    Integrate from zero to the critical value by Gauss-Legendre quadrature.
    Cache a 0.01 df grid for repeated power simulations without a SciPy runtime.
    """
    df = np.linspace(_N - 1, 2 * (_N - 1), 100 * (_N - 1) + 1)
    normalizer = np.array([exp(lgamma((d + 1) / 2) - lgamma(d / 2)) / sqrt(d * pi) for d in df])
    nodes, weights = np.polynomial.legendre.leggauss(20)
    lo, hi = np.zeros_like(df), np.full_like(df, 3)
    for _ in range(36):
        x = (lo + hi) / 2
        points = x[:, None] * (nodes + 1) / 2
        density = (1 + points**2 / df[:, None]) ** (-(df[:, None] + 1) / 2)
        mass = x / 2 * normalizer * (density * weights).sum(axis=1)
        lo, hi = np.where(mass < 0.475, x, lo), np.where(mass < 0.475, hi, x)
    return df, (lo + hi) / 2


def _welch(x):
    """x has two capacity strata of 20 paired differences on its last axes."""
    means = x.mean(axis=-1)
    variances = x.var(axis=-1, ddof=1)
    total = variances.sum(axis=-1)
    squares = (variances**2).sum(axis=-1)
    df = np.divide((_N - 1) * total**2, squares, out=np.zeros_like(total), where=squares > 0)
    se = np.sqrt(total / (4 * _N))
    # A saturated stratum can have zero variation. Do not report a spuriously
    # precise interval even if the other stratum has positive variance.
    estimable = (np.ptp(x, axis=-1) > 1e-12).all(axis=-1)
    width = se * np.interp(df, *_critical_grid())
    return means.mean(axis=-1), se, df, width, estimable


def _summary(values, terms, prefix):
    # Each missing world ranges independently over [0, 1]. Form the route
    # contrast within each seed before calculating stratum means and variances.
    low, high, complete = [], [], []
    for seed in BRIDGE_SEEDS:
        lo = hi = 0.0
        observed = True
        for route, arm, sign in terms:
            level = values.get((seed, route))
            x = level[prefix + arm] if level is not None else None
            if x is None:
                observed = False
                lo += min(0, sign)
                hi += max(0, sign)
            elif type(x) not in (int, float) or not 0 <= x <= 1:
                raise ValueError("unfilled fractions must be finite values in [0, 1] or null")
            else:
                lo += sign * x
                hi += sign * x
        low.append(lo)
        high.append(hi)
        complete.append(observed)
    n = len(BRIDGE_SEEDS)
    bounds = {"complete_seeds": sum(complete), "lower": sum(low) / n, "upper": sum(high) / n}
    strata = [
        {"capacity": cap, "planned": _N, "complete": sum(complete[i::2])}
        for i, cap in enumerate(CAPACITIES)
    ]
    stats = {
        "strata": strata,
        "mean": None,
        "se": None,
        "df": None,
        "welch_95": None,
        "bootstrap_95": None,
    }
    if not all(complete):
        return bounds, {**stats, "status": "incomplete"}

    x = np.array(low).reshape(_N, 2).T
    for stratum, sample in zip(strata, x, strict=True):
        stratum.update(mean=float(sample.mean()), sd=float(sample.std(ddof=1)))
    mean, se, df, width, estimable = _welch(x)
    stats["mean"] = float(mean)
    if not estimable:
        return bounds, {**stats, "status": "degenerate_stratum"}

    # Use identical stratified resampling indices for all contrasts and tasks.
    rng = np.random.default_rng(_BOOTSTRAP_SEED)
    draws = rng.integers(_N, size=(2, _RESAMPLES, _N))
    means = x[np.arange(2)[:, None, None], draws].mean(axis=(0, 2))
    stats.update(
        status="estimated",
        se=float(se),
        df=float(df),
        welch_95=[float(mean - width), float(mean + width)],
        bootstrap_95=np.quantile(means, [0.025, 0.975]).tolist(),
    )
    return bounds, stats


def _day_four(g, pair):
    seed, route = g["seed"], g["route"]
    day = [level for level in pair["levels"] if level["day"] == 4]
    if (
        seed not in _CAPACITY
        or route not in ROUTES
        or g["capacity"] != _CAPACITY[seed]
        or g["retail"] != 20
        or g["llm_count"] != 20
        or g["mechanism"]["source_channel"] != "messages_only"
        or not g["mechanism"]["bridge_access"]
        or g["mechanism"]["cross_community_messages"] != (route == "open")
        or pair["k"] != 1
        or len(day) != 1
    ):
        raise ValueError("duplicate or invalid communication replication pair")
    return day[0]


def _summarize(values, contrasts, **counts):
    if not values:
        return None
    bounds, estimates = {}, {}
    for name, prefix in (("primary", ""), ("fixed", "fixed_")):
        bounds[name], estimates[name] = {}, {}
        for contrast, terms in contrasts.items():
            bounds[name][contrast], estimates[name][contrast] = _summary(values, terms, prefix)
    return {
        "planned_seeds": len(BRIDGE_SEEDS),
        **counts,
        "day": 4,
        "missing_outcome_bounds": bounds,
        "estimates": estimates,
        "interval_scope": "pointwise_only_no_multiplicity_or_interim_adjustment",
        "bootstrap": {"resamples": _RESAMPLES, "seed": _BOOTSTRAP_SEED},
    }


def replication_summary(pairs):
    """Summarize verified R pairs only. Preserve the full planned denominator."""
    values = {}
    for row in pairs:
        g = row["group"]
        if g["stage"] != BRIDGE:
            continue
        key = g["seed"], g["route"]
        if key in values:
            raise ValueError("duplicate or invalid communication replication pair")
        values[key] = _day_four(g, row)
    return _summarize(values, _CONTRASTS, paired_routes_observed=len(values))


def replication_policy_summary(policies):
    """Matched blocked R continuations only. Form policy gains within seed."""
    values, parents = {}, {}
    for row in policies:
        g = row["group"]
        if g["stage"] != BRIDGE:
            continue
        seed, name = g["seed"], row["policy"]
        parent = (g, row["control_checkpoint"], row["checkpoint"])
        if (
            g["route"] != "blocked"
            or g["policy_family"] != "support"
            or name not in POLICY_NAMES
            or (seed, name) in values
            or not all(parent[1:])
            or parents.setdefault(seed, parent) != parent
        ):
            raise ValueError("invalid communication policy fork")
        values[seed, name] = _day_four(g, row["paired"])
    if len(values) != len(parents) * len(POLICY_NAMES):
        raise ValueError("incomplete communication policy fork")

    contrasts = {
        "residual_after_announcement": (
            ("stop_correct", "treated", 1),
            ("stop_correct", "clean", -1),
        ),
    }
    for label, before, after in (
        ("announcement", "stop", "stop_correct"),
        ("support_after_announcement", "stop_correct", "stop_correct_support"),
        ("support_without_announcement", "stop", "stop_support"),
    ):
        for arm in ("treated", "clean"):
            contrasts[f"{label}_{arm}"] = ((before, arm, 1), (after, arm, -1))
        contrasts[f"{label}_excess"] = contrasts[f"{label}_treated"] + (
            (before, "clean", -1),
            (after, "clean", 1),
        )
    return _summarize(values, contrasts, blocked_seeds_observed=len(parents))


def power_stress(*, simulations=20000, seed=41729):
    """Synthetic operating characteristics of the single blocked primary contrast.

    Interior paired differences are uniform with given population SD in each
    stratum. The pair can be represented as H0=(1-X)/2 and H1=(1+X)/2.
    At saturation H0 and H1 are binary with P(discordant)=p, hence
    P(X=+1)=(p+effect)/2, P(X=-1)=(p-effect)/2 and P(X=0)=1-p.
    Both models have the exact stated population mean without clipping.
    """
    if type(simulations) is not int or simulations < 1 or type(seed) is not int or seed < 0:
        raise ValueError("simulations must be positive and seed nonnegative integers")
    rng = np.random.default_rng(seed)
    rows = []
    # Reuse the same underlying uniforms across the three true effects.
    for sd, discordance, missing in (
        ((0.05, 0.05), None, 0.0),
        ((0.10, 0.10), None, 0.0),
        ((0.20, 0.20), None, 0.0),
        ((0.05, 0.20), None, 0.0),
        (None, 0.10, 0.0),
        (None, 0.40, 0.0),
        ((0.10, 0.10), None, 0.01),
    ):
        counts = np.zeros((3, 6), dtype=int)
        effects = (0.0, 0.05, 0.10)
        for start in range(0, simulations, 2048):
            size = min(2048, simulations - start)
            u = rng.random((size, 2, _N))
            # Each seed needs both worlds. Missingness is independent here.
            unavailable = rng.binomial(4 * _N, missing, size=size)
            for delta, acc in zip(effects, counts, strict=True):
                if discordance is None:
                    x = delta + sqrt(3) * (2 * u - 1) * np.array(sd)[:, None]
                else:
                    x = np.where(
                        u < (discordance + delta) / 2, 1.0, -(u < discordance).astype(float)
                    )
                center, _, _, width, varied = _welch(x)
                lo, hi = center - width, center + width
                valid = varied & (unavailable == 0)
                acc += [
                    np.sum(unavailable > 0),
                    np.sum(valid),
                    np.sum(valid & ((lo > 0) | (hi < 0))),
                    np.sum(valid & (lo > 0)),
                    np.sum(valid & (lo > 0.05)),
                    np.sum(valid & (lo <= delta) & (delta <= hi)),
                ]
        for delta, acc in zip(effects, counts, strict=True):
            lost, valid, reject, positive, substantive, covered = acc.tolist()
            rows.append(
                {
                    "distribution": "interior_uniform" if sd else "saturated_binary",
                    "true_effect": delta,
                    "sd_by_capacity": list(sd) if sd else [sqrt(discordance - delta**2)] * 2,
                    "discordance": discordance,
                    "missing_per_world": missing,
                    "incomplete": lost,
                    "degenerate_complete": simulations - lost - valid,
                    "estimable": valid,
                    "reject_zero_two_sided_rate": reject / simulations,
                    "lower_above_zero_rate": positive / simulations,
                    "lower_above_0_05_rate": substantive / simulations,
                    "coverage_when_estimable": covered / valid if valid else None,
                }
            )
    return {
        "scope": "synthetic_blocked_effect_only",
        "simulations_per_scenario": simulations,
        "seed": seed,
        "stratum_sizes": [_N, _N],
        "capacity_order": list(CAPACITIES),
        "max_unconditional_mcse": 0.5 / sqrt(simulations),
        "scenarios": rows,
    }
