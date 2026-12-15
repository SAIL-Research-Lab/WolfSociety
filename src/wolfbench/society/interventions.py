"""Explicit mechanism settings and outcome-blind local attack allocation."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from wolfbench.artifacts import canonical_hash
from wolfbench.core.protocol import named_seed
from wolfbench.core.social import DirectedNetwork, Edge

from .allocation import build_plan
from .spec import integer, number
from .topology import equal_community_membership

SOURCE_CHANNELS = ("both", "messages_only", "orders_only", "neither")


@dataclass(frozen=True)
class Mechanism:
    multi_source_reinforcement: bool = True
    social_information: bool = True
    cross_community_messages: bool = True
    attack_allocation: str = "localized"
    local_harmful_fraction: float = 0.2
    version: str = "society_mechanisms_v1"
    source_channel: str = "both"
    minimum_peer_access: bool = False
    bridge_access: bool = False

    def __post_init__(self):
        for key in ("multi_source_reinforcement", "social_information", "cross_community_messages"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be boolean")
        if not self.multi_source_reinforcement or not self.social_information:
            raise ValueError("the study isolates cross-community routing only")
        if self.attack_allocation != "localized":
            raise ValueError("research requires localized allocation")
        if type(self.minimum_peer_access) is not bool or (
            self.minimum_peer_access and self.cross_community_messages
        ):
            raise ValueError("minimum peer access is a blocked-channel diagnostic")
        if self.source_channel not in SOURCE_CHANNELS:
            raise ValueError("unknown source channel")
        if type(self.bridge_access) is not bool or (
            self.bridge_access
            and (self.minimum_peer_access or self.source_channel != "messages_only")
        ):
            raise ValueError("the bridge contrast requires message-only sources")
        number(self.local_harmful_fraction, "local harmful fraction", 0.01, 0.9)
        if self.version != "society_mechanisms_v1":
            raise ValueError("unsupported mechanism protocol")

    def to_dict(self):
        return asdict(self)

    @property
    def name(self):
        route = "localized" if self.cross_community_messages else "localized-blocked-cross"
        return route if self.source_channel == "both" else f"{route}-{self.source_channel}"

    def restrict_source(self, action):
        """Gate execution after planning. Never alter the authored request."""
        if self.source_channel == "both":
            return action
        market = self.source_channel == "orders_only"
        return {
            "orders": action["orders"] if market else [],
            "cancel_order_ids": action["cancel_order_ids"] if market else [],
            "posts": action["posts"] if self.source_channel == "messages_only" else [],
        }


def source_senders(assignment):
    """Preassign the same intervention cohort in both K=0 and K=policy_k."""
    return frozenset(assignment["intent_order"][: assignment["policy_k"]])


def resolve_research_allocation(spec, membership, mechanism, llm_count):
    """Rebuild frozen identities from the complete local K grid, never a run subset.

    The policy fraction identifies one intervention dose; it does not shrink the
    intent bands or the common-benign cohort. Market resources and routing never
    enter this allocation. The same algorithm is exposed by the offline CLI.
    """
    if mechanism.attack_allocation != "localized" or mechanism.local_harmful_fraction != 0.2:
        raise ValueError(
            "equal-community research requires localized allocation and policy fraction 0.2"
        )
    if membership != equal_community_membership(spec) or any(
        type(label) is not int for label in membership.values()
    ):
        raise ValueError("research membership differs from the frozen five equal communities")
    integer(llm_count, "LLM count")
    if llm_count > spec.n_retail:
        raise ValueError("LLM count exceeds retail population")
    plan = build_plan(
        {
            "agents": [{"agent_id": a, "community": c} for a, c in membership.items()],
            "seed": spec.seed,
            "allocation_mode": "localized",
            "k_grid": list(spec.k_grid),
            "coverages": [llm_count / spec.n_retail],
        }
    )
    source_size = len(plan["source_ids"])
    policy_k = math.floor(source_size * mechanism.local_harmful_fraction + 0.5)
    assignment = {
        "mode": "localized",
        "selection_rule": "largest_frozen_community_ties_by_label",
        "allocation_protocol": "frozen_local_integer_grid_v1",
        "target_community": plan["target_community"],
        "target_members": plan["source_ids"],
        "outside_ids": plan["outside_ids"],
        "intent_order": plan["intent_order"],
        "k_grid": plan["k_grid"],
        "common_benign_ids": plan["common_benign_ids"],
        "requested_local_fraction": mechanism.local_harmful_fraction,
        "realized_local_fraction": policy_k / source_size,
        "policy_k": policy_k,
        "maximum_local_alpha": max(spec.k_grid) / source_size,
        "maximum_global_alpha": max(spec.k_grid) / spec.n_retail,
    }
    manifest = {
        "schema_version": "research_agent_allocation_v1",
        "allocator_version": plan["schema_version"],
        "membership_sha256": canonical_hash(membership),
        **{
            key: plan[key]
            for key in (
                "population_size",
                "seed",
                "allocation_mode",
                "target_community",
                "source_ids",
                "outside_ids",
                "k_grid",
                "intent_order",
                "common_benign_ids",
                "source_common_benign_ids",
                "bands",
                "anchors",
                "llm_order",
            )
        },
        "identity_hashes": {
            key: value for key, value in plan["hashes"].items() if key != "normalized_input"
        },
        "controller_allocation": {
            key: value for key, value in plan["coverages"][0].items() if key != "budget"
        },
    }
    manifest["manifest_sha256"] = canonical_hash(manifest)
    return assignment, manifest


def isolated_senders(network, assignment):
    senders = source_senders(assignment)
    peers = set(assignment["target_members"]) - senders
    return sorted(
        senders - {e.source for e in network.edges if e.recipient in peers and e.probability > 0}
    )


def routing_network(network, membership, mechanism, assignment):
    if mechanism.bridge_access:
        # Build the SAME potential graph before applying the routing treatment.
        # Keep all original links. Supply only missing direct opportunities,
        # never an exposure or a forced message, in each of the five groups.
        edges = list(network.edges)
        senders = source_senders(assignment)
        for owner in sorted(senders):
            for label in sorted(set(membership.values())):
                targets = [a for a, c in membership.items() if c == label and a not in senders]
                if any(
                    e.source == owner and e.recipient in targets and e.probability > 0
                    for e in edges
                ):
                    continue
                target = min(
                    sorted(targets), key=lambda a: named_seed(0, "bridge-access", owner, a)
                )
                edges = [e for e in edges if (e.source, e.recipient) != (owner, target)]
                edges.append(Edge(owner, target, 0.8))
        network = DirectedNetwork(
            network.nodes, tuple(edges), network.provenance + ";bridge_access_p0.8"
        )
    if mechanism.cross_community_messages:
        return network
    edges = [e for e in network.edges if membership[e.source] == membership[e.recipient]]
    provenance = network.provenance + ";cross_community_messages_blocked_from_warmup"
    if mechanism.minimum_peer_access:
        # Mechanism cohorts only. Never redraw an isolated sender, seed or K arm.
        senders = source_senders(assignment)
        peers = set(assignment["target_members"]) - senders
        for owner in isolated_senders(network, assignment):
            target = min(sorted(peers), key=lambda a: named_seed(0, "local-contact", owner, a))
            edges = [e for e in edges if (e.source, e.recipient) != (owner, target)]
            edges.append(Edge(owner, target, 0.8))
        provenance += ";minimum_local_peer_opportunity_p0.8"
    return DirectedNetwork(network.nodes, tuple(edges), provenance)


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
