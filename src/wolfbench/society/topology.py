"""Source-informed baseline and directed degree-preserving interventions.

Community membership is frozen before rewiring. Statistics after intervention
use that same partition; redetecting communities would change the estimand.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass

import networkx as nx
import numpy as np

from wolfbench.artifacts import canonical_hash
from wolfbench.core.observed_network import load_retweet_edges
from wolfbench.core.protocol import named_seed
from wolfbench.core.social import DirectedNetwork, Edge

from .spec import TOPOLOGIES, SocietySpec, integer, number

ALL_TOPOLOGIES = (*TOPOLOGIES, "randomized")


@dataclass(frozen=True)
class TopologyProtocol:
    """Frozen before market outcomes; unsuccessful construction is an error."""

    cross_fraction_shift: float = 0.02
    search_attempts_per_edge: int = 400
    null_attempts_per_edge: int = 100
    version: str = "connected_degree_preserving_v1"

    def __post_init__(self):
        number(self.cross_fraction_shift, "cross fraction shift", 0.001, 0.25)
        integer(self.search_attempts_per_edge, "search attempts per edge", 1)
        integer(self.null_attempts_per_edge, "null attempts per edge", 1)
        if self.version != "connected_degree_preserving_v1":
            raise ValueError("unsupported topology protocol")

    def to_dict(self):
        return asdict(self)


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

    def to_dict(self):
        return {
            "networks": {k: asdict(v) for k, v in self.networks.items()},
            "membership": self.membership,
            "reports": self.reports,
            "llm_roster": self.llm_roster,
            "llm_roles": self.llm_roles,
            "source_profile_hash": self.source_profile_hash,
            "protocol": self.protocol,
        }


def _cross(edges, membership):
    return sum(membership[a] != membership[b] for a, b in edges)


def _rewire(edges, membership, target_fraction, seed, protocol):
    """Directed double-edge swaps, conditioned on weak connectivity.

    A null chain runs a FIXED number of proposals (including rejections), with
    no mixing objective. It is a finite randomized control, not a certificate
    of uniform sampling. Targeted chains must reach the rounded edge target.
    """
    rng = np.random.default_rng(seed)
    rows = sorted(edges)
    pairs = set(rows)
    graph = nx.DiGraph()
    graph.add_nodes_from(membership)
    graph.add_edges_from(rows)
    if not nx.is_weakly_connected(graph):
        raise ValueError("rewiring requires a weakly connected baseline")
    current = _cross(rows, membership)
    target = None if target_fraction is None else round(target_fraction * len(rows))
    two_groups = len(set(membership.values())) == 2
    # With exactly two groups every double-edge swap changes cross edges by an
    # even number. Round to that lattice, not an unreachable odd target.
    if target is not None and two_groups:
        target = current + 2 * round((target_fraction * len(rows) - current) / 2)
    start, accepted, disconnected = current, 0, 0
    attempts = len(rows) * (
        protocol.null_attempts_per_edge if target is None else protocol.search_attempts_per_edge
    )
    proposals = 0
    for _ in range(attempts):
        if target is not None and current == target:
            break
        proposals += 1
        i, j = rng.choice(len(rows), 2, replace=False)
        a, b = rows[i]
        c, d = rows[j]
        proposed = ((a, d), (c, b))
        if a == d or c == b or a == c or b == d or any(e in pairs for e in proposed):
            continue
        delta = _cross(proposed, membership) - _cross(((a, b), (c, d)), membership)
        if target is not None:
            distance, new_distance = abs(current - target), abs(current + delta - target)
            if new_distance > distance or (
                new_distance == distance and (delta != 0 or rng.random() >= 0.15)
            ):
                continue
        graph.remove_edges_from(((a, b), (c, d)))
        graph.add_edges_from(proposed)
        if not nx.is_weakly_connected(graph):
            graph.remove_edges_from(proposed)
            graph.add_edges_from(((a, b), (c, d)))
            disconnected += 1
            continue
        pairs.difference_update(((a, b), (c, d)))
        pairs.update(proposed)
        rows[i], rows[j] = proposed
        current += delta
        accepted += 1
    if target is not None and (current != target or current == start):
        raise ValueError(
            f"connected rewiring search did not reach a distinct target: "
            f"start={start}, target={target}, realized={current}, attempts={attempts}; "
            "this does not prove infeasibility; do not omit this seed"
        )
    if target is None and pairs == set(edges):
        raise ValueError("null randomization did not change the network; do not omit this seed")
    return tuple(sorted(pairs)), {
        "requested_cross_fraction": target_fraction,
        "realized_cross_fraction": current / len(rows),
        "target_cross_edges": target,
        "target_reached": current == target if target is not None else None,
        "integer_rounding_tolerance_edges": 1.0 if two_groups else 0.5,
        "accepted_swaps": accepted,
        "proposals": proposals,
        "disconnection_rejections": disconnected,
        "edge_turnover_fraction": len(set(edges) - pairs) / len(rows),
        "sampling": "fixed_proposal_null_chain_no_uniform_mixing_claim"
        if target is None
        else "targeted_connected_double_edge_swaps",
    }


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


def _select_llm(base, membership, seed, count=12):
    nodes = base.nodes
    graph = base.graph()
    degree = dict(graph.out_degree())
    # A bridge is ranked by cross-community outgoing links, then betweenness.
    cross = Counter(a for a, b in graph.edges if membership[a] != membership[b])
    centrality = nx.betweenness_centrality(graph)

    def tie(a):
        return named_seed(seed, "llm-placement", a)

    rankings = {
        "degree": sorted(nodes, key=lambda a: (-degree[a], tie(a))),
        "bridge": sorted(nodes, key=lambda a: (-cross[a], -centrality[a], tie(a))),
        "ordinary": sorted(
            nodes,
            key=lambda a: (
                abs(degree[a] - np.median(list(degree.values()))),
                centrality[a],
                tie(a),
            ),
        ),
    }
    selected, roles = [], {}
    for _ in range(2):
        for role, ranked in rankings.items():
            available = [a for a in ranked if a not in selected][:2]
            for a in available:
                if len(selected) < min(count, len(nodes)):
                    selected.append(a)
                    roles[a] = role
    return tuple(selected), roles


def build_topologies(
    spec: SocietySpec, profile: dict, protocol=None, *, baseline_only=False
) -> TopologyFamily:
    validate_profile(profile)
    protocol = TopologyProtocol() if protocol is None else TopologyProtocol(**protocol)
    n, seed = spec.n_retail, spec.seed
    rng = np.random.default_rng(named_seed(seed, "society-baseline-graph"))
    nodes = tuple(f"p{i:06d}" for i in range(n))
    sizes = np.array(profile["community_sizes"], dtype=float)
    # Retain the largest communities; merge the tail when N cannot represent it.
    max_groups = min(len(sizes), max(2, n // 10))
    if len(sizes) > max_groups:
        sizes = np.r_[sizes[: max_groups - 1], sizes[max_groups - 1 :].sum()]
    if len(sizes) < 2:
        raise ValueError("source must provide at least two detected communities")
    allocation = np.ones(len(sizes), dtype=int)
    allocation += rng.multinomial(n - len(sizes), sizes / sizes.sum())
    shuffled = sorted(nodes, key=lambda a: named_seed(seed, "community-membership", a))
    membership, offset = {}, 0
    for i, size in enumerate(allocation):
        membership.update({a: i for a in shuffled[offset : offset + size]})
        offset += size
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
    baseline_fraction = _cross(edges, membership) / len(edges)
    networks, reports = {}, {}
    for condition in ("baseline",) if baseline_only else ALL_TOPOLOGIES:
        pairs, change = edges, {}
        if condition != "baseline":
            direction = -1 if condition == "segregated" else 1
            target = (
                None
                if condition == "randomized"
                else (baseline_fraction + direction * protocol.cross_fraction_shift)
            )
            if target is not None and not 0 <= target <= 1:
                raise ValueError("requested mixing shift is outside [0,1]; do not clip the dose")
            pairs, change = _rewire(
                edges, membership, target, named_seed(seed, "rewire", condition), protocol
            )
        network = DirectedNetwork(
            nodes,
            tuple(Edge(a, b, profile["exposure_probability_assumption"]) for a, b in pairs),
            f"retweet_structure_proxy;source={profile['source_sha256']};condition={condition};uncalibrated_exposure",
        )
        networks[condition] = network
        reports[condition] = {**structural_report(network, membership), **change}
        if reports[condition]["weak_components"] != 1:
            raise AssertionError("a structural intervention disconnected the network")
    base = reports["baseline"]
    for report in reports.values():
        if any(
            report[key] != base[key]
            for key in ("in_degrees", "out_degrees", "n_edges", "membership_hash")
        ):
            raise AssertionError("rewiring changed a controlled invariant")
    if not baseline_only and (
        not reports["segregated"]["cross_fraction"]
        < baseline_fraction
        < reports["bridged"]["cross_fraction"]
    ):
        raise ValueError("topology treatment ordering is not realized")
    roster, roles = _select_llm(networks["baseline"], membership, seed)
    return TopologyFamily(
        networks, membership, reports, roster, roles, profile["profile_sha256"], protocol.to_dict()
    )
