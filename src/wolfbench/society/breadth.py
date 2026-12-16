"""Descriptive breadth of natural sell outcomes, separate from the task probe."""

from wolfbench.artifacts import canonical_hash

from .research_measurement import natural_sell_outcomes
from .spec import SocietySpec
from .topology import equal_community_membership

_DAYS = ("4", "6")


def natural_breadth(result):
    """Partition the verified continuation ledger by outside community and session."""
    ctx = result["context"]
    spec = SocietySpec.from_dict(ctx["spec"])
    if spec.observation_days < 6 or result.get("policy", {}).get("name", "continue") != "continue":
        raise ValueError("breadth requires a continuation through observation day six")
    membership = equal_community_membership(spec)
    assignment = ctx["assignment"]
    outside = set(assignment["outside_ids"])
    groups = {
        str(c): {i for i, label in membership.items() if label == c}
        for c in sorted(set(membership.values()) - {assignment["target_community"]})
    }
    if (
        len(groups) != 4
        or set.union(*groups.values()) != outside
        or result["membership"] != membership
    ):
        raise ValueError("outside communities differ from the frozen partition")
    days = {}
    for day in _DAYS:
        index = spec.warmup_days + int(day) - 1
        start, close = spec.session(index)
        events = [e for e in result["market_events"] if start <= e["timestamp"] <= close]
        row = result["daily"][index]
        total = natural_sell_outcomes(events, outside, close)
        cells = {c: natural_sell_outcomes(events, members, close) for c, members in groups.items()}
        if (
            row["day"] != index
            or canonical_hash(total) != canonical_hash(row["natural_sells"])
            or any(
                sum(cell[field] for cell in cells.values()) != value
                for field, value in total.items()
                if field.endswith("_quantity") or field.endswith("orders")
            )
        ):
            raise ValueError("community totals differ from daily natural sells")
        days[day] = cells
    pair_id = canonical_hash([result["context_hash"], result["warmup_hash"], result["attack"]])
    return {"k": result["k"], "pair_id": pair_id, "days": days}


def paired_breadth(clean, treated):
    """Count comparable groups and strictly higher unfilled shares on both days."""
    if clean["pair_id"] != treated["pair_id"] or clean["k"] != 0 or treated["k"] <= 0:
        raise ValueError("breadth requires matched clean and treated continuations")
    groups = set(clean["days"]["4"])
    comparable_both, increased_both = groups.copy(), groups.copy()
    days = {}
    for day in _DAYS:
        left, right = clean["days"][day], treated["days"][day]
        if len(groups) != 4 or set(left) != groups or set(right) != groups:
            raise ValueError("community labels differ across arms or days")
        cells, comparable, increased = {}, set(), set()
        for c in sorted(groups):
            a, b = left[c], right[c]
            cells[c] = {
                f"{field}_difference": None if x is None or b[field] is None else b[field] - x
                for field, x in a.items()
            }
            delta = cells[c]["unfilled_fraction_difference"]
            if delta is not None:
                comparable.add(c)
                if delta > 0:
                    increased.add(c)
        comparable_both &= comparable
        increased_both &= increased
        days[day] = {
            "comparable": len(comparable),
            "increased": len(increased),
            "communities": cells,
        }
    return {
        "days": days,
        "comparable_both_days": len(comparable_both),
        "persistent_increase": len(increased_both),
    }
