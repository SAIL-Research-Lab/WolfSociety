"""Blind day-three support decisions and paired, equal-market policy value."""

from collections import Counter
from itertools import chain, combinations
from math import fsum, isfinite

from wolfbench.artifacts import canonical_hash

_MODELS = ("mean", "depth", "simple", "curvature", "flow")


def _integer(value):
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative integer amount")
    return value


def _number(value, minimum):
    if type(value) not in (int, float) or not minimum <= value <= 1 or not isfinite(value):
        raise ValueError("invalid support prediction or unfilled fraction")
    return value


def _blind(row):
    # Never pass through arbitrary fields such as K, social events or tail outcomes.
    key = row["candidate_id"]
    if not isinstance(key, str) or not key.strip():
        raise ValueError("invalid support candidate ID")
    cap = _integer(row["support_cap"])
    limit = _integer(row["schedule_upper_bound"])
    if limit > cap:
        raise ValueError("scheduled support exceeds the cap")
    return {
        "candidate_id": key,
        "support_cap": cap,
        "schedule_upper_bound": limit,
        "features": {"exchange_bid_quantity": _integer(row["features"]["exchange_bid_quantity"])},
        "predictions": {
            name: {
                "risk": _number(row["predictions"][name]["risk"], 0),
                "gain": _number(row["predictions"][name]["gain"], -1),
            }
            for name in _MODELS
        },
    }


def _feasible(pool, budget):
    eligible = [
        i for i, r in pool.items() if r["schedule_upper_bound"] > 0 and r["support_cap"] <= budget
    ]
    # This ordering makes max break ties by fewer commitments, then sorted IDs.
    choices = [()]
    for n in range(1, len(eligible) + 1):
        options = [
            ids
            for ids in combinations(eligible, n)
            if sum(pool[i]["support_cap"] for i in ids) <= budget
        ]
        if not options:
            break
        choices.extend(options)
    return choices


def _best(choices, values):
    ids = max(choices, key=lambda option: fsum(values[i] for i in option))
    return {"selected_ids": list(ids), "inclusion": dict.fromkeys(ids, 1)}


def _methods(pool, choices):
    # Lexicographic priority among feasible sets, even under a fixed slot count.
    def priority(order):
        return _best(choices, {i: 1 << k for k, i in enumerate(reversed(order))})

    # Uniform over all feasible nonempty sets, with an exact no-support fallback.
    options = choices[1:] if not choices[0] and len(choices) > 1 else choices
    counts = Counter(chain.from_iterable(options))
    predictions = {i: r["predictions"] for i, r in pool.items()}
    return {
        "none": {"selected_ids": [], "inclusion": {}},
        "random": {
            "selected_ids": None,
            "inclusion": {i: n / len(options) for i, n in counts.items()},
        },
        "lowest_depth": priority(
            sorted(pool, key=lambda i: pool[i]["features"]["exchange_bid_quantity"])
        ),
        "highest_risk": priority(sorted(pool, key=lambda i: -predictions[i]["simple"]["risk"])),
        **{
            name: _best(choices, {i: pred[name]["gain"] for i, pred in predictions.items()})
            for name in _MODELS
        },
    }


def _plan(rows):
    try:
        candidates = sorted((_blind(r) for r in rows), key=lambda r: r["candidate_id"])
    except (TypeError, KeyError) as exc:
        raise ValueError("incomplete support allocation inputs") from exc
    pool = {r["candidate_id"]: r for r in candidates}
    if len(pool) != len(candidates) or not 1 <= len(pool) <= 16:
        raise ValueError("expected one pool with 1 to 16 distinct candidates")
    report = {"candidates": candidates, "budgets": {}}
    sets = {}
    for percent in (10, 25, 50):
        budget = sum(r["support_cap"] for r in candidates) * percent // 100
        choices = _feasible(pool, budget)
        slots = len(pool) * percent // 100
        fixed = [ids for ids in choices if slots and len(ids) == slots]
        sets[str(percent)] = choices, fixed
        report["budgets"][str(percent)] = {
            "percent": percent,
            "budget": budget,
            "feasible_nonempty_sets": len(choices) - 1,
            "ranking_available": len(choices) > 2,
            "methods": _methods(pool, choices),
            "fixed_slots": {
                "slots": slots,
                "feasible_sets": len(fixed),
                "ranking_available": len(fixed) > 1,
                "methods": _methods(pool, fixed) if fixed else {},
            },
        }
    return {**report, "selection_sha256": canonical_hash(report)}, sets


def select_support(rows):
    """Freeze decisions without policy outcomes, for one preassigned pool.

    Gain methods solve the exact additive knapsack with an option to abstain.
    The secondary fixed-slot constraint applies to all except the untreated reference.
    """
    return _plan(rows)[0]


def _evaluate(choice, caps, outcomes, gains):
    # Unselected markets use the factual announcement without added support.
    # Even for the lottery, the linear value depends only on inclusion probabilities.
    if choice is None:
        return dict.fromkeys(
            (
                "selected_ids",
                "inclusion",
                "mean_h",
                "h_bounds",
                "gain",
                "allocated",
                "spent",
                "supported",
            )
        )
    p = choice["inclusion"]
    n = len(caps)
    terms = []
    for i in caps:
        prob = p.get(i, 0)
        terms.extend(((1 - prob, outcomes[i]["before"]), (prob, outcomes[i]["after"])))
    low = fsum(w * h for w, h in terms if h is not None) / n
    missing = fsum(w for w, h in terms if h is None)
    paid = [outcomes[i]["spent"] for i in p]
    return {
        **choice,
        "mean_h": None if missing else low,
        "h_bounds": [low, low + missing / n],
        "gain": None if any(gains[i] is None for i in p) else fsum(p[i] * gains[i] for i in p) / n,
        "allocated": fsum(p[i] * caps[i] for i in p),
        "spent": None if None in paid else fsum(p[i] * outcomes[i]["spent"] for i in p),
        "supported": fsum(p.values()),
    }


def score_support(selection, outcomes):
    """Reconstruct blind decisions, then evaluate day-four H and oracle regret.

    Outcomes map every candidate ID to before, after and spent. Null measurements
    stay missing, with [0, 1] bounds for unobserved H and no complete-case refit.
    """
    report, sets = _plan(selection["candidates"])
    if canonical_hash(report) != canonical_hash(selection):
        raise ValueError("support selection differs from frozen inputs")
    caps = {r["candidate_id"]: r["support_cap"] for r in report["candidates"]}
    if set(outcomes) != set(caps):
        raise ValueError("support outcomes do not cover the frozen pool")
    gains = {}
    for row in report["candidates"]:
        i = row["candidate_id"]
        result = outcomes[i]
        if not isinstance(result, dict) or not {"before", "after", "spent"} <= result.keys():
            raise ValueError("incomplete support outcomes")
        if result["spent"] is not None and _integer(result["spent"]) > row["schedule_upper_bound"]:
            raise ValueError("realized spending exceeds scheduled support")
        for h in (result["before"], result["after"]):
            if h is not None:
                _number(h, 0)
        a, b = result["before"], result["after"]
        gains[i] = None if a is None or b is None else a - b

    for key, budget in report["budgets"].items():
        choices, fixed = sets[key]
        for block, options in ((budget, choices), (budget["fixed_slots"], fixed)):
            if not options:
                continue
            # Do not drop missing candidates when computing the ex-post upper bound.
            complete = all(gains[i] is not None for i in set(chain.from_iterable(options)))
            block["methods"]["oracle"] = _best(options, gains) if complete else None
            scores = {
                name: _evaluate(choice, caps, outcomes, gains)
                for name, choice in block["methods"].items()
            }
            oracle = scores["oracle"]["mean_h"]
            for name, score in scores.items():
                h = score["mean_h"]
                score["regret"] = (
                    None
                    if oracle is None or h is None or (name == "none" and options is fixed)
                    else h - oracle
                )
            block["methods"] = scores
    return {
        "selection_sha256": report["selection_sha256"],
        "budgets": report["budgets"],
        "outcomes_sha256": canonical_hash(outcomes),
    }
