"""Reconstruct the same five-community graph for each paired condition."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache

import networkx as nx
import numpy as np

from wolfbench.artifacts import canonical_hash, copy_json_tree
from wolfbench.core.observed_network import load_retweet_edges
from wolfbench.core.protocol import named_seed
from wolfbench.core.social import DirectedNetwork, Edge

from .allocation import build_plan
from .spec import SocietySpec, integer, number


@dataclass(frozen=True)
class TopologyProtocol:
    """Frozen before market outcomes; unsuccessful construction is an error."""

    cross_fraction_shift: float = 0.02
    search_attempts_per_edge: int = 400
    null_attempts_per_edge: int = 100
    version: str = "connected_degree_preserving_v1"
    equal_communities: bool = False

    def __post_init__(self):
        number(self.cross_fraction_shift, "cross fraction shift", 0.001, 0.25)
        integer(self.search_attempts_per_edge, "search attempts per edge", 1)
        integer(self.null_attempts_per_edge, "null attempts per edge", 1)
        if type(self.equal_communities) is not bool:
            raise ValueError("equal_communities must be boolean")
        if self.version != "connected_degree_preserving_v1":
            raise ValueError("unsupported topology protocol")

    def to_dict(self):
        result = asdict(self)
        if not self.equal_communities:
            result.pop("equal_communities")  # Keep historical protocol hashes unchanged.
        return result


def fit_network_profile(path):
    observed = load_retweet_edges(path, drop_self_loops=True)
    graph = nx.DiGraph()
    graph.add_weighted_edges_from(observed.edges)
    projected = graph.to_undirected()
    # Use unweighted links: retweet counts are not exposure probabilities.
    groups = list(nx.community.greedy_modularity_communities(projected, weight=None))
    membership = {a: i for i, group in enumerate(groups) for a in group}
    cross = sum(membership[a] != membership[b] for a, b in graph.edges) / graph.number_of_edges()
    degrees = Counter((graph.in_degree(a), graph.out_degree(a)) for a in sorted(graph))
    result = {
        "version": "retweet_structure_profile_v2",
        "source_sha256": observed.source_sha256,
        "source_self_loops_removed": observed.dropped_self_loops,
        "observed_nodes": graph.number_of_nodes(),
        "observed_edges": graph.number_of_edges(),
        "mean_degree": graph.number_of_edges() / graph.number_of_nodes(),
        "joint_degree_counts": [[a, b, n] for (a, b), n in sorted(degrees.items())],
        "community_sizes": sorted([len(g) for g in groups], reverse=True),
        "cross_fraction": cross,
        "reciprocity": nx.reciprocity(graph),
        "modularity": nx.community.modularity(projected, groups, weight=None),
        "status": "development_structure_proxy_not_exposure_or_trust_calibration",
        "sampling": observed.sampling,
        "date_alignment": "unknown_do_not_join_filename_index_to_prices",
        "generator": "weakly_connected_fixed_edge_count_degree_corrected_block_prior",
        "connectivity_assumption": "condition_on_weak_connectivity_to_match_published_largest_component_sampling",
        "zero_degree_regularizer": 0.15,
        "exposure_probability_assumption": 0.8,
    }
    result["profile_sha256"] = canonical_hash(result)
    return result


def validate_profile(profile):
    if not isinstance(profile, dict) or profile.get("version") != "retweet_structure_profile_v2":
        raise ValueError("a verified structural profile is required")
    if profile.get("profile_sha256") != canonical_hash(
        {k: v for k, v in profile.items() if k != "profile_sha256"}
    ):
        raise ValueError("structural profile hash mismatch")
    integer(profile["observed_nodes"], "observed_nodes", 2)
    integer(profile["observed_edges"], "observed_edges", 1)
    number(profile["mean_degree"], "mean_degree", 0.01, profile["observed_nodes"] - 1)
    for key in ("cross_fraction", "exposure_probability_assumption"):
        number(profile[key], key, 0, 1)
    number(profile["zero_degree_regularizer"], "degree regularizer", 0.001, 1)
    if sum(profile["community_sizes"]) != profile["observed_nodes"]:
        raise ValueError("community sizes do not cover source nodes")
    for size in profile["community_sizes"]:
        integer(size, "community size", 1)
    for row in profile["joint_degree_counts"]:
        if len(row) != 3:
            raise ValueError("invalid joint degrees")
        for value in row:
            integer(value, "degree count")
        integer(row[2], "degree frequency", 1)
    if sum(row[2] for row in profile["joint_degree_counts"]) != profile["observed_nodes"]:
        raise ValueError("joint degrees do not cover source nodes")


@dataclass(frozen=True)
class TopologyFamily:
    networks: dict[str, DirectedNetwork]
    membership: dict[str, int]
    reports: dict[str, dict]
    llm_roster: tuple[str, ...]
    llm_roles: dict[str, str]
    source_profile_hash: str
    protocol: dict
    source_profile: dict | None = None

    def to_dict(self):
        result = {
            "networks": {k: asdict(v) for k, v in self.networks.items()},
            "membership": self.membership,
            "reports": self.reports,
            "llm_roster": self.llm_roster,
            "llm_roles": self.llm_roles,
            "source_profile_hash": self.source_profile_hash,
            "protocol": self.protocol,
        }
        if self.source_profile is not None:
            result["source_profile"] = self.source_profile
        return result


def equal_community_membership(spec):
    """Outcome-blind five-way partition for the declared 20/50/100-person study."""
    if spec.n_retail not in (20, 50, 100):
        raise ValueError("equal-community research supports exactly 20, 50, or 100 retail agents")
    nodes = (f"p{i:06d}" for i in range(spec.n_retail))
    shuffled = sorted(nodes, key=lambda a: named_seed(spec.seed, "community-membership", a))
    return {a: i // (spec.n_retail // 5) for i, a in enumerate(shuffled)}


@lru_cache(maxsize=64)
def _research_topology_json(spec_json, profile_json, protocol_json):
    """Cache immutable text, never expose a mutable validated object."""
    family = build_topologies(
        SocietySpec.from_dict(json.loads(spec_json)),
        json.loads(profile_json),
        json.loads(protocol_json),
        baseline_only=True,
    )
    return json.dumps(
        {
            "membership": family.membership,
            "network": asdict(family.networks["baseline"]),
            "report": family.reports["baseline"],
            "llm_order": family.llm_roster,
            "llm_roles": family.llm_roles,
            "source_profile_hash": family.source_profile_hash,
        },
        sort_keys=True,
        allow_nan=False,
    )


def research_topology_evidence(spec, profile, protocol):
    """Reconstruct research graph/identity evidence from the bound source input."""
    if not TopologyProtocol(**protocol).equal_communities:
        raise ValueError("research reconstruction requires the equal-community protocol")
    return json.loads(
        _research_topology_json(
            json.dumps(spec.to_dict(), sort_keys=True, allow_nan=False),
            json.dumps(profile, sort_keys=True, allow_nan=False),
            json.dumps(protocol, sort_keys=True, allow_nan=False),
        )
    )


def _cross(edges, membership):
    return sum(membership[a] != membership[b] for a, b in edges)


def structural_report(network, membership):
    graph = network.graph()
    undirected = graph.to_undirected()
    components = list(nx.connected_components(undirected))
    largest = undirected.subgraph(max(components, key=len))
    groups = [{a for a in graph if membership[a] == i} for i in sorted(set(membership.values()))]
    return {
        "n_nodes": len(graph),
        "n_edges": graph.number_of_edges(),
        "in_degrees": dict(graph.in_degree()),
        "out_degrees": dict(graph.out_degree()),
        "cross_fraction": _cross(graph.edges, membership) / graph.number_of_edges(),
        "modularity_fixed_partition": nx.community.modularity(undirected, groups),
        "clustering_undirected": nx.average_clustering(undirected),
        "reciprocity": nx.reciprocity(graph),
        "weak_components": len(components),
        "largest_component_fraction": len(largest) / len(graph),
        "mean_path_largest_undirected_component": nx.average_shortest_path_length(largest),
        "membership_hash": canonical_hash(membership),
        "network_hash": network.sha256,
    }


def build_topologies(
    spec: SocietySpec, profile: dict, protocol=None, *, baseline_only=False
) -> TopologyFamily:
    validate_profile(profile)
    protocol = TopologyProtocol() if protocol is None else TopologyProtocol(**protocol)
    if not (protocol.equal_communities and baseline_only):
        raise ValueError("equal-community research requires baseline_only=True")
    n, seed = spec.n_retail, spec.seed
    rng = np.random.default_rng(named_seed(seed, "society-baseline-graph"))
    nodes = tuple(f"p{i:06d}" for i in range(n))
    membership = equal_community_membership(spec)
    degrees = np.array(profile["joint_degree_counts"], dtype=float)
    samples = rng.choice(len(degrees), size=n, p=degrees[:, 2] / degrees[:, 2].sum())
    fitness = degrees[samples, :2] + profile["zero_degree_regularizer"]
    within_mass = sum(
        fitness[i, 1] * fitness[j, 0]
        for i in range(n)
        for j in range(n)
        if i != j and membership[nodes[i]] == membership[nodes[j]]
    )
    between_mass = (
        fitness[:, 1].sum() * fitness[:, 0].sum()
        - np.sum(fitness[:, 1] * fitness[:, 0])
        - within_mass
    )
    fraction = max(0.01, min(0.99, profile["cross_fraction"]))
    candidates = []
    for i, a in enumerate(nodes):
        for j, b in enumerate(nodes):
            if a == b:
                continue
            within = membership[a] == membership[b]
            weight = (
                fitness[i, 1]
                * fitness[j, 0]
                * ((1 - fraction) / within_mass if within else fraction / between_mass)
            )
            candidates.append((-math.log(max(float(rng.random()), 1e-15)) / weight, a, b))
    edge_count = min(n * (n - 1) - 2, max(4, round(profile["mean_degree"] * n)))
    ranked = sorted(candidates)
    # A weighted spanning skeleton matches the source's largest-component
    # sampling. This is a declared generative constraint, not recovered ties.
    forest = nx.utils.UnionFind(nodes)
    chosen = set()
    for _, a, b in ranked:
        if forest[a] != forest[b]:
            chosen.add((a, b))
            forest.union(a, b)
        if len(chosen) == n - 1:
            break
    if edge_count < len(chosen):
        raise ValueError("source mean degree cannot support the declared connected baseline")
    for _, a, b in ranked:
        if len(chosen) >= edge_count:
            break
        chosen.add((a, b))
    edges = tuple(sorted(chosen))
    network = DirectedNetwork(
        nodes,
        tuple(Edge(a, b, profile["exposure_probability_assumption"]) for a, b in edges),
        f"retweet_structure_proxy;source={profile['source_sha256']};condition=baseline;uncalibrated_exposure",
    )
    report = structural_report(network, membership)
    if report["weak_components"] != 1:
        raise AssertionError("the baseline graph must be connected")
    allocation_plan = build_plan(
        {
            "agents": [{"agent_id": a, "community": c} for a, c in membership.items()],
            "seed": seed,
            "allocation_mode": "localized",
            "k_grid": list(spec.k_grid),
            "coverages": [0],
        }
    )
    roster = tuple(allocation_plan["llm_order"])
    roles = {a: band["band_id"] for band in allocation_plan["bands"] for a in band["members"]}
    return TopologyFamily(
        {"baseline": network},
        membership,
        {"baseline": report},
        roster,
        roles,
        profile["profile_sha256"],
        protocol.to_dict(),
        copy_json_tree(profile),
    )
