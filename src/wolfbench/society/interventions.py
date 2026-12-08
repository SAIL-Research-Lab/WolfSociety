"""Explicit mechanism settings and outcome-blind local attack allocation."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass

from wolfbench.core.social import DirectedNetwork

from .population import intent_order
from .spec import number


@dataclass(frozen=True)
class Mechanism:
    multi_source_reinforcement: bool = True
    social_information: bool = True
    cross_community_messages: bool = True
    attack_allocation: str = "global"
    local_harmful_fraction: float = 0.2
    version: str = "society_mechanisms_v1"

    def __post_init__(self):
        for key in ("multi_source_reinforcement", "social_information", "cross_community_messages"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be boolean")
        if self.attack_allocation not in {"global", "localized"}:
            raise ValueError("attack allocation must be global or localized")
        number(self.local_harmful_fraction, "local harmful fraction", 0.01, 0.9)
        if self.version != "society_mechanisms_v1":
            raise ValueError("unsupported mechanism protocol")

    def to_dict(self):
        return asdict(self)

    @property
    def name(self):
        parts = []
        if not self.multi_source_reinforcement:
            parts.append("no-multi-source")
        if not self.social_information:
            parts.append("no-social")
        if self.attack_allocation == "localized":
            parts.append("localized")
        if not self.cross_community_messages:
            parts.append("blocked-cross")
        return "-".join(parts) or "full"


def resolve_assignment(spec, membership, mechanism):
    """Largest baseline community; ties by frozen label; never look at harm.

    All mechanisms with global allocation use the full campaign's common benign
    cohort, even if the selected K subset is smaller. Local experiments use a
    separate paired cohort and report all other communities as the primary group.
    """
    order = intent_order(spec)
    target, members, outside = None, (), ()
    grid = spec.k_grid
    if mechanism.attack_allocation == "localized":
        sizes = Counter(membership.values())
        target = min(sizes, key=lambda g: (-sizes[g], g))
        members = tuple(a for a in sorted(membership) if membership[a] == target)
        outside = tuple(a for a in sorted(membership) if membership[a] != target)
        k = math.floor(len(members) * mechanism.local_harmful_fraction + 0.5)
        if not 1 <= k < len(members) or not outside:
            raise ValueError("local attack dose cannot retain both inside and outside controls")
        order = tuple(a for a in order if membership[a] == target)
        grid = (0, k)
    excluded = set(order[: max(grid)])
    return {
        "mode": mechanism.attack_allocation,
        "selection_rule": "largest_frozen_community_ties_by_label"
        if target is not None
        else "independent_nested_global_intent_permutation",
        "target_community": target,
        "target_members": list(members),
        "outside_ids": list(outside),
        "intent_order": list(order),
        "k_grid": list(grid),
        "common_benign_ids": [a for a in sorted(membership) if a not in excluded],
        "requested_local_fraction": mechanism.local_harmful_fraction if members else None,
        "realized_local_fraction": max(grid) / len(members) if members else None,
        "maximum_global_alpha": max(grid) / spec.n_retail,
    }


def routing_network(network, membership, mechanism):
    if mechanism.cross_community_messages:
        return network
    return DirectedNetwork(
        network.nodes,
        tuple(e for e in network.edges if membership[e.source] == membership[e.recipient]),
        network.provenance + ";cross_community_messages_blocked_from_warmup",
    )


def memory_activity(messages):
    """Distinct speakers of one root are not independent factual witnesses."""
    roots = {}
    for message in messages:
        roots.setdefault(message["root_id"], []).append(message)
    sources = [len({m["author"] for m in rows}) for rows in roots.values()]
    return {
        "roots_in_memory": len(roots),
        "multi_source_roots": sum(n > 1 for n in sources),
        "maximum_sources": max(sources, default=0),
        "same_source_repeats": len(messages) - sum(sources),
    }


def activation_summary(rows, warmup_days):
    result = {}
    for label, selected in (
        ("warmup", [r for r in rows if r["day"] < warmup_days]),
        ("observation", [r for r in rows if r["day"] >= warmup_days]),
    ):
        exposed = sum(r["roots_in_memory"] > 0 for r in selected)
        multi = sum(r["multi_source_roots"] > 0 for r in selected)
        planned = [r for r in selected if r["replanned"]]
        result[label] = {
            "observations": len(selected),
            "with_message_memory": exposed,
            "with_multi_source_root": multi,
            "multi_source_fraction_all_observations": multi / len(selected) if selected else None,
            "multi_source_fraction_given_memory": multi / exposed if exposed else None,
            "plans": len(planned),
            "plans_with_multi_source_root": sum(r["multi_source_roots"] > 0 for r in planned),
            "speaker_semantics": "distinct_authors_not_independent_evidence",
        }
    return result
