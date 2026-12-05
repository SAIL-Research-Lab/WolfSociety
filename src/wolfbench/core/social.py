"""Directed, time-aware information routing, separate from intent and trading."""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import asdict, dataclass
from functools import cached_property
from typing import Iterable

import networkx as nx

from wolfbench.artifacts import canonical_hash as _artifact_hash


def canonical_hash(value) -> str:
    """Preserve historical escaped-Unicode graph/opportunity hashes."""
    return _artifact_hash(value, ensure_ascii=True)


def _int(value, name, lower=0):
    if type(value) is not int or value < lower:
        raise ValueError(f"{name} must be an integer >= {lower}")


def keyed_uniform(seed: int, *key) -> float:
    """Random opportunities do not move when another agent takes an action."""
    _int(seed, "seed")
    if any(type(part) not in (str, int) for part in key):
        raise TypeError("random coordinates must be strings or integers, not bool")
    return int(canonical_hash([seed, *key])[:13], 16) / float(16**13)


@dataclass(frozen=True)
class Edge:
    source: str
    recipient: str
    probability: float = 1.0
    start: int = 0
    stop: int | None = None

    def __post_init__(self):
        if not isinstance(self.source, str) or not isinstance(self.recipient, str):
            raise ValueError("edge endpoints must be strings")
        if not self.source or not self.recipient or self.source == self.recipient:
            raise ValueError("edges require distinct nonempty source/recipient")
        if isinstance(self.probability, bool) or not isinstance(self.probability, (float, int)):
            raise ValueError("probability must be numeric")
        if not math.isfinite(self.probability) or not 0 <= self.probability <= 1:
            raise ValueError("probability must be finite in [0,1]")
        _int(self.start, "start")
        if self.stop is not None:
            _int(self.stop, "stop", self.start + 1)


@dataclass(frozen=True)
class DirectedNetwork:
    nodes: tuple[str, ...]
    edges: tuple[Edge, ...]
    provenance: str
    semantics: str = "potential_information_path"

    def __post_init__(self):
        if not isinstance(self.nodes, (tuple, list)) or not isinstance(self.edges, (tuple, list)):
            raise TypeError("nodes and edges must be ordered sequences, not strings or sets")
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "edges", tuple(self.edges))
        if any(not isinstance(n, str) or not n for n in self.nodes):
            raise ValueError("nodes must be nonempty strings")
        if any(not isinstance(e, Edge) for e in self.edges):
            raise ValueError("edges must be immutable Edge objects")
        node_set = set(self.nodes)
        if not self.nodes or len(node_set) != len(self.nodes):
            raise ValueError("nodes must be nonempty and unique")
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError("network provenance is required")
        if not isinstance(self.semantics, str) or not self.semantics.strip():
            raise ValueError("network semantics must be a nonempty string")
        pairs = [(e.source, e.recipient) for e in self.edges]
        if len(set(pairs)) != len(pairs):
            raise ValueError("duplicate ordered pairs: merge temporal records explicitly")
        if any(s not in node_set or r not in node_set for s, r in pairs):
            raise ValueError("unknown edge endpoint")

    @property
    def sha256(self):
        return canonical_hash(asdict(self))

    def graph(self, tick=0):
        _int(tick, "tick")
        graph = nx.DiGraph()
        graph.add_nodes_from(self.nodes)
        graph.add_edges_from(
            (e.source, e.recipient)
            for e in self.edges
            if e.start <= tick and (e.stop is None or tick < e.stop)
        )
        return graph

    @cached_property
    def _selection_scores(self):
        graph = self.graph()
        return tuple(graph.out_degree()), tuple(nx.betweenness_centrality(graph).items())

    def scores(self):
        # Structural placement is frozen at tick 0. Return detached dictionaries
        # while avoiding repeated all-pairs centrality work across paired runs.
        degrees, bridges = self._selection_scores
        return dict(degrees), dict(bridges)

    def statistics(self, tick=0):
        graph = self.graph(tick)
        undirected = graph.to_undirected()
        communities = (
            list(nx.community.greedy_modularity_communities(undirected)) if graph.edges else []
        )
        membership = {node: i for i, group in enumerate(communities) for node in group}
        return {
            "n_nodes": len(graph),
            "n_edges": len(graph.edges),
            "in_degrees": dict(graph.in_degree()),
            "out_degrees": dict(graph.out_degree()),
            "reciprocity": nx.reciprocity(graph) if graph.edges else None,
            "modularity_undirected_projection": nx.community.modularity(undirected, communities)
            if graph.edges
            else None,
            "cross_community_edge_fraction": sum(
                membership[s] != membership[r] for s, r in graph.edges
            )
            / len(graph.edges)
            if graph.edges
            else None,
            "maximum_out_degree_share": max(dict(graph.out_degree()).values()) / len(graph.edges)
            if graph.edges
            else None,
            "semantics": self.semantics,
            "provenance": self.provenance,
        }


def diagnostic_network(nodes: Iterable[str], seed: int) -> DirectedNetwork:
    """Reproducible heterogeneous fixture, NOT an empirically fitted network."""
    _int(seed, "seed")
    nodes = tuple(nodes)
    edges = []
    for i, source in enumerate(nodes):
        for j, recipient in enumerate(nodes):
            if i == j:
                continue
            # A directed ring ensures connectivity. Extra within-block edges
            # provide a reproducible attention/routing stress fixture only.
            chance = 0.30 if i // 8 == j // 8 else 0.04
            if j == (i + 1) % len(nodes) or keyed_uniform(seed, "edge", source, recipient) < chance:
                edges.append(Edge(source, recipient, 0.8))
    return DirectedNetwork(nodes, tuple(edges), "synthetic_diagnostic_uncalibrated")


@dataclass(frozen=True)
class Post:
    post_id: str
    author: str
    created_at: int
    sentiment: float
    kind: str = "original"
    parent_id: str | None = None
    stance: str = "unspecified"
    text: str = ""

    def __post_init__(self):
        if any(not isinstance(value, str) or not value for value in (self.post_id, self.author)):
            raise ValueError("post_id and author are required")
        if not isinstance(self.text, str):
            raise ValueError("post text must be an immutable string")
        if self.parent_id is not None and (
            not isinstance(self.parent_id, str) or not self.parent_id
        ):
            raise ValueError("parent_id must be a nonempty string or None")
        _int(self.created_at, "created_at")
        if isinstance(self.sentiment, bool) or not isinstance(self.sentiment, (int, float)):
            raise ValueError("sentiment must be numeric")
        if not math.isfinite(self.sentiment) or not -1 <= self.sentiment <= 1:
            raise ValueError("sentiment must be finite in [-1,1]")
        if self.kind not in {"original", "forward", "reply"}:
            raise ValueError("unknown post kind")
        if (self.kind == "original") != (self.parent_id is None):
            raise ValueError("only original posts lack a parent")
        if self.stance not in {"unspecified", "endorse", "challenge", "neutral"}:
            raise ValueError("unknown stance")


class ExposureRouter:
    """One-hop opportunities; forwarding requires a new explicit action.

    The router has no harmful flag, price input or belief variable. Seeing a
    message is not endorsement. Candidate exposures are admitted by keyed
    draws, then attention is allocated by chronological recency only.
    """

    def __init__(self, network: DirectedNetwork, seed: int, *, delay=1, ttl=4):
        _int(seed, "seed")
        _int(delay, "delay", 1)
        _int(ttl, "ttl", delay)
        if not isinstance(network, DirectedNetwork):
            raise TypeError("network must be DirectedNetwork")
        if network.semantics != "potential_information_path":
            raise ValueError("interaction edges cannot silently become exposure paths")
        self.network, self.seed, self.delay, self.ttl = network, seed, delay, ttl
        self._posts: dict[str, Post] = {}
        self._posts_by_author: dict[str, deque[Post]] = {a: deque() for a in network.nodes}
        incoming = {a: [] for a in network.nodes}
        for edge in network.edges:
            incoming[edge.recipient].append(edge)
        self._incoming = {a: tuple(edges) for a, edges in incoming.items()}
        self._roots: dict[str, str] = {}
        self._seen: dict[str, set[str]] = {a: set() for a in network.nodes}
        self._last_tick = {a: -1 for a in network.nodes}
        self._events: list[dict] = []
        self._clock = 0

    @property
    def events(self):
        return json.loads(json.dumps(self._events))

    def publish(self, post: Post):
        if not isinstance(post, Post):
            raise TypeError("post must be an immutable Post")
        if post.created_at < self._clock:
            raise ValueError("cannot publish a backdated post")
        if post.author not in self.network.nodes or post.post_id in self._posts:
            raise ValueError("unknown author or duplicate post")
        if post.parent_id is not None:
            parent = self._posts.get(post.parent_id)
            if parent is None or parent.created_at >= post.created_at:
                raise ValueError("parent must already exist at a strictly earlier tick")
            if post.parent_id not in self._seen[post.author]:
                raise ValueError("agent must have observed parent before responding")
        self._posts[post.post_id] = post
        self._posts_by_author[post.author].append(post)
        self._roots[post.post_id] = (
            post.post_id if post.parent_id is None else self._roots[post.parent_id]
        )
        self._clock = post.created_at
        self._events.append({"event": "post", **asdict(post)})

    def root_id(self, post_id: str) -> str:
        return self._roots[post_id]

    def observe(
        self, recipient: str, tick: int, capacity: int, *, visible: bool = True
    ) -> tuple[Post, ...]:
        if recipient not in self._seen:
            raise ValueError("unknown recipient")
        _int(tick, "tick")
        _int(capacity, "capacity")
        if type(visible) is not bool:
            raise ValueError("visible must be bool")
        if tick < self._clock:
            raise ValueError("cannot observe at a past router time")
        if tick <= self._last_tick[recipient]:
            raise ValueError("one observation per recipient per increasing tick")
        self._last_tick[recipient] = tick
        self._clock = tick
        routes = {
            e.source: e
            for e in self._incoming[recipient]
            if e.start <= tick and (e.stop is None or tick < e.stop)
        }
        eligible = []
        for author, edge in routes.items():
            candidates = self._posts_by_author[author]
            # Global router time never goes backwards, so expired candidates
            # can never re-enter a later feed. Keep full posts/roots for audit.
            while candidates and candidates[0].created_at < tick - self.ttl:
                candidates.popleft()
            for post in candidates:
                age = tick - post.created_at
                if age < self.delay or post.post_id in self._seen[recipient]:
                    continue
                if (
                    keyed_uniform(self.seed, "opportunity", post.post_id, recipient)
                    < edge.probability
                ):
                    eligible.append(post)
        eligible.sort(key=lambda p: (-p.created_at, p.post_id))
        selected = eligible[:capacity]
        for post in selected:
            if visible:
                self._seen[recipient].add(post.post_id)
            self._events.append(
                {
                    "event": "exposure" if visible else "withheld_exposure",
                    "tick": tick,
                    "recipient": recipient,
                    "source": post.author,
                    "post_id": post.post_id,
                    "root_id": self.root_id(post.post_id),
                    "post_created_at": post.created_at,
                    "route": [post.author, recipient],
                }
            )
        return tuple(selected) if visible else ()
