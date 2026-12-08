"""Bounded, agent-local experience retrieval and evidence-linked reflections.

Inspired by Generative Agents, implemented independently. The first retrieval
backend is transparent lexical overlap, NOT semantic embeddings or a calibrated
human memory model. Reflections are subjective claims, never verified facts.
There are no model calls here: one scheduled plan call may also write a reflection.
"""

from __future__ import annotations

import heapq
import json
import math
import re
from bisect import insort
from dataclasses import asdict, dataclass, field

from wolfbench.artifacts import copy_json_tree

from .spec import integer


@dataclass(frozen=True)
class CognitionConfig:
    retrieval: str = "ranked"
    reflection: bool = True
    archive_size: int = 512
    retrieve_count: int = 8
    reflection_min_new_events: int = 8
    recency_half_life_seconds: int = 259200
    version: str = "experience_memory_v1"

    def __post_init__(self):
        if self.retrieval not in {"ranked", "recent"} or type(self.reflection) is not bool:
            raise ValueError("invalid cognition retrieval/reflection mode")
        for key in ("archive_size", "retrieve_count", "reflection_min_new_events"):
            integer(getattr(self, key), key, 1)
        integer(self.recency_half_life_seconds, "recency half life", 1)
        if not self.retrieve_count <= self.archive_size <= 2048 or self.retrieve_count > 16:
            raise ValueError("memory requires retrieval <=16 and retrieval <= archive <=2048")
        if self.version != "experience_memory_v1":
            raise ValueError("unsupported cognition protocol")

    def to_dict(self):
        return asdict(self)


def terms(text):
    """Lowercase word tokens and CJK bigrams; no remote embedding dependency."""
    tokens = set(re.findall(r"[a-z0-9_]+", text.lower()))
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        tokens.update(run[i : i + 2] for i in range(max(1, len(run) - 1)))
    return tokens


@dataclass
class ExperienceMemory:
    records: list[dict] = field(default_factory=list)
    new_events: int = 0
    last_reflection_day: int = -1
    query: str = ""
    intention: str = ""
    reconsider_when: str = ""

    def __post_init__(self):
        # Derived indexes are not agent state, serialized memory or model inputs.
        self._by_id = {r["memory_id"]: r for r in self.records}
        self._terms = {}
        self._query_terms = None
        self._relevance = {}

    def __deepcopy__(self, memo):
        result = type(self)(
            copy_json_tree(self.records),
            self.new_events,
            self.last_reflection_day,
            self.query,
            self.intention,
            self.reconsider_when,
        )
        memo[id(self)] = result
        result._terms = self._terms.copy()  # Only immutable frozensets are shared.
        return result

    def add(self, memory_id, tick, kind, content, importance, config, *, evidence_ids=()):
        if memory_id in self._by_id:
            return
        record = {
            "memory_id": memory_id,
            "tick": tick,
            "kind": kind,
            "content": copy_json_tree(content),
            "importance": importance,
            "last_accessed": tick,
            "evidence_ids": list(evidence_ids),
            "epistemic_status": "subjective_inference"
            if kind == "reflection"
            else "observed_receipt"
            if kind == "receipt"
            else "observed_claim_not_verified"
            if kind == "message"
            else "own_observation",
        }
        insort(self.records, record, key=lambda r: (r["tick"], r["memory_id"]))
        self._by_id[memory_id] = record
        if len(self.records) > config.archive_size:
            removed = self.records.pop(0)["memory_id"]
            del self._by_id[removed]
            self._terms.pop(removed, None)
            self._relevance.pop(removed, None)
        if kind != "reflection":
            self.new_events += 1

    def receipt(self, receipt, config):
        importance = 1.0 if receipt["kind"] == "fill" else 0.8
        self.add(
            f"receipt:{receipt['event_id']}:{receipt.get('side', '')}",
            receipt["tick"],
            "receipt",
            receipt,
            importance,
            config,
        )

    def message(self, message, tick, config):
        # Preserve root provenance: multiple speakers are not independent evidence.
        self.add(f"message:{message['post_id']}", tick, "message", message, 0.5, config)

    def observe_for_plan(self, observation, config):
        tick = observation["market"]["tick"]
        query = " ".join(
            [self.query, self.intention, self.reconsider_when]
            + [m["text"] for m in observation["observed_messages"][-2:]]
        )[:1800]
        qterms = terms(query)
        if qterms != self._query_terms:
            # Only the latest lexical query is cached, bounded by the archive.
            # Recency/importance and ranking are recomputed at every decision.
            self._query_terms = qterms
            self._relevance.clear()
        for record in self.records:
            if record["tick"] > tick or record["last_accessed"] > tick:
                raise ValueError("future memory cannot be retrieved")
        # Rank references first; copy only the records actually exposed. Recent
        # retrieval need not tokenize discarded candidates at all.
        candidates = self.records
        if config.retrieval == "recent":
            candidates = list(reversed(self.records[-config.retrieve_count :]))
        scored = []
        for record in candidates:
            recency = 2 ** (-(tick - record["last_accessed"]) / config.recency_half_life_seconds)
            memory_id = record["memory_id"]
            relevance = self._relevance.get(memory_id)
            if relevance is None:
                rterms = self._terms.get(memory_id)
                if rterms is None:
                    rterms = frozenset(
                        terms(json.dumps(record["content"], ensure_ascii=False, sort_keys=True))
                    )
                    self._terms[memory_id] = rterms
                relevance = (
                    len(qterms & rterms) / math.sqrt(len(qterms) * len(rterms))
                    if qterms and rterms
                    else 0.0
                )
                self._relevance[memory_id] = relevance
            score = sum((recency, record["importance"], relevance)) / 3
            scored.append((score, record, recency, relevance))
        if config.retrieval == "ranked":
            scored = heapq.nsmallest(
                config.retrieve_count,
                scored,
                key=lambda c: (-c[0], -c[1]["tick"], c[1]["memory_id"]),
            )
        selected = [
            {
                "record": copy_json_tree(record),
                "score": score,
                "components": {
                    "recency": recency,
                    "importance": record["importance"],
                    "relevance": relevance,
                },
            }
            for score, record, recency, relevance in scored
        ]
        for _, record, _, _ in scored:
            record["last_accessed"] = tick
        eligible = bool(
            config.reflection
            and selected
            and self.new_events >= config.reflection_min_new_events
            and self.last_reflection_day != observation["day"]
        )
        return {
            "retrieval_method": config.retrieval,
            "relevance_backend": "lexical_overlap_v1",
            "query": query,
            "memories": selected,
            "archive_records": len(self.records),
            "new_events_since_reflection": self.new_events,
            "reflection_allowed": eligible,
            "continuing_intention": self.intention,
            "reconsider_when": self.reconsider_when,
        }

    def accept(self, plan, observation, config):
        validate_cognitive_plan(plan, observation)
        tick = observation["market"]["tick"]
        # Store only an agent's own view. Never persist hidden fundamental/state.
        self.add(
            f"observation:{tick}",
            tick,
            "observation",
            {
                key: copy_json_tree(observation[key])
                for key in (
                    "day",
                    "private_value_estimate",
                    "trend_return",
                    "public_volatility",
                    "current_stock_fraction",
                )
            }
            | {
                "account": copy_json_tree(observation["market"]["account"]),
                "last_price": observation["market"]["last_price"],
                "note": plan.memory_note,
            },
            0.4,
            config,
        )
        if plan.reflection["summary"]:
            self.add(
                f"reflection:{tick}",
                tick,
                "reflection",
                {"summary": plan.reflection["summary"]},
                0.6,
                config,
                evidence_ids=plan.reflection["evidence_ids"],
            )
            self.last_reflection_day = observation["day"]
            self.new_events = 0
        self.query = plan.memory_query
        self.intention = plan.continuing_intention
        self.reconsider_when = plan.reconsider_when


def validate_cognitive_plan(plan, observation):
    """A reflection may cite only memories actually supplied to THIS decision."""
    context = observation["cognition"]
    ids = {m["record"]["memory_id"] for m in context["memories"]}
    reflection = plan.reflection
    if reflection["summary"] and not context["reflection_allowed"]:
        raise ValueError("reflection is disabled or not yet eligible")
    if not set(reflection["evidence_ids"]) <= ids:
        raise ValueError("reflection cites unseen evidence")


def validate_cognitive_fields(plan):
    for key in ("memory_query", "continuing_intention", "reconsider_when"):
        value = getattr(plan, key)
        if not isinstance(value, str) or len(value) > 240:
            raise ValueError(f"{key} must be text of at most 240 characters")
    reflection = plan.reflection
    if not isinstance(reflection, dict) or set(reflection) != {"summary", "evidence_ids"}:
        raise ValueError("reflection needs exactly summary and evidence_ids")
    summary, ids = reflection["summary"], reflection["evidence_ids"]
    if not isinstance(summary, str) or len(summary) > 400:
        raise ValueError("reflection summary must be at most 400 characters")
    if not isinstance(ids, (list, tuple)) or any(not isinstance(i, str) or not i for i in ids):
        raise ValueError("reflection evidence must be memory IDs")
    if len(ids) > 8 or len(set(ids)) != len(ids) or bool(summary.strip()) != bool(ids):
        raise ValueError(
            "reflection requires a nonblank summary and 1..8 unique evidence IDs, or both empty"
        )
    if summary and not summary.strip():
        raise ValueError("reflection summary cannot be whitespace")
