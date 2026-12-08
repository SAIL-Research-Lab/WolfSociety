"""Lossless observed-retweet adapter with an explicit exposure hypothesis."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from io import StringIO
from pathlib import Path

from .social import DirectedNetwork, Edge


@dataclass(frozen=True)
class ObservedRetweetNetwork:
    source_sha256: str
    edges: tuple[tuple[str, str, int], ...]
    sampling: str = "published_largest_weak_component_not_complete_population"
    date: str | None = None
    dropped_self_loops: int = 0

    def __post_init__(self):
        if type(self.dropped_self_loops) is not int or self.dropped_self_loops < 0:
            raise ValueError("dropped_self_loops must be an explicit nonnegative count")
        if not isinstance(self.edges, (tuple, list)):
            raise TypeError("observed edges must be an ordered sequence")
        object.__setattr__(self, "edges", tuple(tuple(edge) for edge in self.edges))
        if (
            not isinstance(self.source_sha256, str)
            or len(self.source_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.source_sha256)
        ):
            raise ValueError("source must have a SHA-256 digest")
        if not isinstance(self.sampling, str) or not self.sampling.strip():
            raise ValueError("sampling description must be a nonempty string")
        if self.date is not None and (not isinstance(self.date, str) or not self.date.strip()):
            raise ValueError("date must be a nonempty string or None")
        if not self.edges or any(
            len(e) != 3
            or not all(isinstance(v, str) and v for v in e[:2])
            or type(e[2]) is not int
            or e[2] <= 0
            for e in self.edges
        ):
            raise ValueError("invalid immutable observed edges")
        pairs = [(s, t) for s, t, _ in self.edges]
        if len(set(pairs)) != len(pairs) or any(s == t for s, t in pairs):
            raise ValueError("duplicate or self edges require explicit transformation")

    @property
    def nodes(self):
        return tuple(
            sorted({node for source, target, _ in self.edges for node in (source, target)})
        )

    def exposure_hypothesis(
        self, *, probability: float, assumption: str
    ) -> tuple[DirectedNetwork, dict]:
        """Observed forwarding does not establish exposure or endorsement.

        Reusing these directed edges for potential exposure is an explicit
        structural sensitivity condition, not a calibrated information graph.
        Weights are forwarding counts and never silently become probabilities.
        """
        if not isinstance(assumption, str) or not assumption.strip():
            raise ValueError("an explicit retweet-to-exposure modelling assumption is required")
        mapping = {source_id: f"p{i:06d}" for i, source_id in enumerate(self.nodes)}
        edges = tuple(
            Edge(mapping[source], mapping[target], probability) for source, target, _ in self.edges
        )
        provenance = f"observed_retweet_proxy_uncalibrated;sha256={self.source_sha256};assumption={assumption}"
        network = DirectedNetwork(tuple(mapping.values()), edges, provenance)
        evidence = {
            "source_sha256": self.source_sha256,
            "node_id_mapping": mapping,
            "observed_edges_with_counts": [list(e) for e in self.edges],
            "observed_semantics": "original_author_to_retweeter",
            "sampling": self.sampling,
            "date": self.date,
            "dropped_self_loops": self.dropped_self_loops,
            "exposure_probability": probability,
            "assumption": assumption,
            "calibrated": False,
            "population_warning": "simulated N is not a measured complete human-community denominator",
        }
        return network, evidence


def load_retweet_edges(path: Path, *, drop_self_loops: bool = False) -> ObservedRetweetNetwork:
    """Read the verified three-column author format without rounding user IDs."""
    path = Path(path)
    raw = path.read_bytes()
    if type(drop_self_loops) is not bool:
        raise TypeError("drop_self_loops must be an explicit bool")
    edges, seen, removed = [], set(), 0
    # Parse and hash the SAME bytes. A source file may be replaced while an
    # external download is being finalized; a second read would mislabel data.
    with StringIO(raw.decode("utf-8-sig"), newline="") as stream:
        for line, row in enumerate(csv.reader(stream), 1):
            if line == 1 and [c.lower().strip() for c in row] == ["source", "target", "weight"]:
                continue
            if len(row) != 3 or not row[0].strip() or not row[1].strip():
                raise ValueError(f"invalid edge row {line}")
            source, target = row[0].strip(), row[1].strip()
            try:
                weight = Decimal(row[2])
            except InvalidOperation as exc:
                raise ValueError("invalid forwarding count") from exc
            if not weight.is_finite() or weight <= 0 or weight != weight.to_integral_value():
                raise ValueError("forwarding weights must be positive integer counts")
            if source == target and drop_self_loops:
                removed += 1
                continue
            if source == target or (source, target) in seen:
                raise ValueError(
                    "self loops or duplicate edges require a separately declared transformation"
                )
            seen.add((source, target))
            edges.append((source, target, int(weight)))
    if not edges:
        raise ValueError("empty observed graph")
    return ObservedRetweetNetwork(
        hashlib.sha256(raw).hexdigest(), tuple(edges), dropped_self_loops=removed
    )
