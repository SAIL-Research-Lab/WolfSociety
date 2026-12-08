"""Balanced style design with independent within-style draws and nested intent."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from wolfbench.artifacts import canonical_hash
from wolfbench.core.protocol import named_seed

from .spec import STYLES, SocietySpec, integer, number


@dataclass(frozen=True)
class BehaviourProfile:
    style: str
    risk_tolerance: float
    max_stock_fraction: float
    action_threshold: float
    uncertainty_aversion: float
    private_noise: float
    attention_capacity: int
    activations_per_day: int
    reaction_delay_seconds: int
    holding_days: int
    trend_lookback: int
    social_weight: float
    reinforcement_sources: int
    inertia: float
    order_quantity_cap: int
    value_weight: float
    trend_weight: float
    calibration_status: str = "design_prior_not_human_calibrated"


@dataclass(frozen=True)
class RetailTrader:
    agent_id: str
    profile: BehaviourProfile


# These are declared priors, not estimated human trait prevalences. Every type
# has overlapping distributions; a style never determines malicious intent.
_PRIORS = {
    "risk_averse": (0.15, 0.40, 0.35, 0.12, 1.5, 4, 8, 180, 900, 4, 10, 0.2, 0.6, 0.7),
    "value": (0.30, 0.65, 0.65, 0.06, 0.8, 5, 10, 120, 600, 3, 10, 0.15, 0.5, 0.6),
    "trend": (0.35, 0.75, 0.75, 0.05, 0.6, 6, 14, 60, 400, 1, 5, 0.2, 0.7, 0.8),
    "social": (0.25, 0.70, 0.70, 0.06, 0.8, 6, 14, 60, 600, 1, 6, 1.0, 2.0, 0.5),
    "aggressive": (0.65, 0.95, 0.95, 0.025, 0.3, 10, 20, 10, 120, 1, 3, 0.3, 0.9, 0.25),
}

_PRIOR_FIELDS = (
    "risk_min",
    "risk_max",
    "stock_cap",
    "action_threshold",
    "uncertainty_aversion",
    "activations_min",
    "activations_max",
    "delay_min_seconds",
    "delay_max_seconds",
    "holding_min_days",
    "holding_max_days",
    "social_weight_min",
    "social_weight_max",
    "inertia",
)
_SIGNALS = {
    "risk_averse": (8, 3),
    "value": (25, 1),
    "trend": (3, 30),
    "social": (4, 4),
    "aggressive": (12, 15),
}


def default_behaviour_model():
    """Named, editable parameters which can later be fitted without changing the engine."""
    model = {
        "version": "heterogeneous_plan_model_v1",
        "status": "design_prior_not_human_calibrated",
        "styles": {
            style: {
                **dict(zip(_PRIOR_FIELDS, _PRIORS[style])),
                "value_weight": _SIGNALS[style][0],
                "trend_weight": _SIGNALS[style][1],
            }
            for style in STYLES
        },
        "human_evidence": [],
    }
    model["model_sha256"] = canonical_hash(model)
    return model


def validate_behaviour_model(model):
    if not isinstance(model, dict) or model.get("version") != "heterogeneous_plan_model_v1":
        raise ValueError("invalid behaviour parameter artifact")
    if model.get("model_sha256") != canonical_hash(
        {k: v for k, v in model.items() if k != "model_sha256"}
    ):
        raise ValueError("behaviour model hash mismatch")
    if set(model["styles"]) != set(STYLES):
        raise ValueError("behaviour model must contain all five styles")
    if model["status"] not in {
        "design_prior_not_human_calibrated",
        "development_fitted_pending_holdout",
    }:
        raise ValueError("this parameter loader cannot certify human calibration")
    for p in model["styles"].values():
        if set(p) != set(_PRIOR_FIELDS) | {"value_weight", "trend_weight"}:
            raise ValueError("unknown/missing named behaviour parameters")
        for key, value in p.items():
            number(value, key, 0, 100000)
        for low, high in (
            ("risk_min", "risk_max"),
            ("activations_min", "activations_max"),
            ("delay_min_seconds", "delay_max_seconds"),
            ("holding_min_days", "holding_max_days"),
            ("social_weight_min", "social_weight_max"),
        ):
            if p[low] > p[high]:
                raise ValueError("invalid behaviour distribution range")
        number(p["risk_min"], "risk_min", 0.001, 1)
        number(p["risk_max"], "risk_max", 0.001, 1)
        number(p["stock_cap"], "stock_cap", 0.26, 1)
        number(p["inertia"], "inertia", 0.1, 0.9)
        for key in (
            "activations_min",
            "activations_max",
            "delay_min_seconds",
            "delay_max_seconds",
            "holding_min_days",
            "holding_max_days",
        ):
            integer(p[key], key, 1)
        if p["delay_max_seconds"] >= 23400 or p["activations_max"] > 200:
            raise ValueError("behaviour schedule exceeds the bounded session design")


def build_retail(spec: SocietySpec, model=None) -> tuple[RetailTrader, ...]:
    model = default_behaviour_model() if model is None else model
    validate_behaviour_model(model)
    ids = [f"p{i:06d}" for i in range(spec.n_retail)]
    shuffled = sorted(ids, key=lambda a: named_seed(spec.seed, "balanced-style", a))
    styles = {aid: STYLES[i % 5] for i, aid in enumerate(shuffled)}
    result = []
    for aid in ids:
        style = styles[aid]
        rng = np.random.default_rng(named_seed(spec.seed, "society-profile", aid))
        (
            lo,
            hi,
            cap,
            threshold,
            uncertainty,
            amin,
            amax,
            dmin,
            dmax,
            hmin,
            hmax,
            smin,
            smax,
            inertia,
        ) = (model["styles"][style][key] for key in _PRIOR_FIELDS)
        risk = float(rng.uniform(lo, hi))
        profile = BehaviourProfile(
            style,
            risk,
            float(rng.uniform(max(0.26, cap - 0.10), cap)),
            float(rng.uniform(0.7, 1.3) * threshold),
            float(rng.uniform(0.7, 1.3) * uncertainty),
            float(rng.uniform(0.005, 0.025)),
            int(rng.integers(3, 10)),
            int(rng.integers(amin, amax + 1)),
            int(rng.integers(dmin, dmax + 1)),
            int(rng.integers(hmin, hmax + 1)),
            int(rng.integers(2, 12)),
            float(rng.uniform(smin, smax)),
            int(rng.integers(2, 5)),
            float(rng.uniform(max(0, inertia - 0.1), inertia + 0.1)),
            max(1, round(spec.initial_inventory * (0.02 + 0.08 * risk))),
            float(model["styles"][style]["value_weight"] * rng.uniform(0.9, 1.1)),
            float(model["styles"][style]["trend_weight"] * rng.uniform(0.9, 1.1)),
        )
        result.append(RetailTrader(aid, profile))
    return tuple(result)


def intent_order(spec: SocietySpec) -> tuple[str, ...]:
    return tuple(
        sorted(
            (f"p{i:06d}" for i in range(spec.n_retail)),
            key=lambda a: (named_seed(spec.seed, "intent", a), a),
        )
    )


def common_benign(spec: SocietySpec) -> tuple[str, ...]:
    excluded = set(intent_order(spec)[: max(spec.k_grid)])
    return tuple(f"p{i:06d}" for i in range(spec.n_retail) if f"p{i:06d}" not in excluded)


def population_hash(traders):
    return canonical_hash([asdict(p) for p in traders])
