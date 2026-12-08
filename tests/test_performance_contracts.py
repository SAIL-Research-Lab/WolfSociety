"""Fast paths must preserve value semantics, isolation and strict validation."""

import copy
import gzip
import json
from dataclasses import asdict

import pytest

from wolfbench.artifacts import copy_json_tree, write_json_gzip
from wolfbench.core.evaluation import replay_accounts
from wolfbench.core.market import LimitOrderBook
from wolfbench.llm.backend import DecisionRequest, MockBackend, _compiled_validator
from wolfbench.society.cognition import CognitionConfig, ExperienceMemory


def test_json_tree_detaches_nested_values_and_rejects_unknown_objects():
    value = {"receipt": [{"order": {"quantity": 3}}], "tuple": ({"x": [1]},)}
    detached = copy_json_tree(value)
    assert detached == copy.deepcopy(value)
    detached["receipt"][0]["order"]["quantity"] = 7
    detached["tuple"][0]["x"].append(2)
    assert value["receipt"][0]["order"]["quantity"] == 3
    assert value["tuple"][0]["x"] == [1]
    with pytest.raises(TypeError):
        copy_json_tree({"mutable_non_json": {1, 2}})


def test_fast_book_clone_does_not_share_historical_or_live_mutable_state():
    book = LimitOrderBook(
        {"a": {"cash": 1000, "inventory": 10}, "b": {"cash": 1000, "inventory": 10}}, 10
    )
    book.submit("a", "sell", 3, 10, timestamp=1)
    book.submit("b", "buy", 1, 10, timestamp=2)
    before = book.snapshot(), book.events, book.trades
    clone = copy.deepcopy(book)
    assert clone.snapshot() == before[0]
    clone.submit("b", "buy", 1, 10, timestamp=3)
    clone._events[1]["order"]["quantity"] = 99
    clone._trades[0]["quantity"] = 99
    clone._initial_accounts["a"].cash = 1
    assert (book.snapshot(), book.events, book.trades) == before
    book.assert_invariants()


@pytest.mark.parametrize("owner,field", [("buyer", "cash"), ("seller", "inventory")])
def test_replay_checks_every_debit_before_a_later_trade_can_restore_it(owner, field):
    initial = {name: {"cash": 100, "inventory": 10} for name in ("buyer", "seller", "idle")}
    book = LimitOrderBook(initial, 10)
    book.submit("seller", "sell", 1, 10, timestamp=1)
    book.submit("buyer", "buy", 1, 10, timestamp=2)
    book.submit("buyer", "sell", 1, 10, timestamp=3)
    book.submit("seller", "buy", 1, 10, timestamp=4)
    assert replay_accounts(initial, book.events) == initial
    initial[owner][field] = 0
    # Final balances would be valid: the audit must reject the first trade.
    with pytest.raises(ValueError, match="negative reconstructed resources"):
        replay_accounts(initial, book.events)
    initial[owner][field] = 100
    initial["idle"][field] = -1
    with pytest.raises(ValueError, match="invalid initial account resources"):
        replay_accounts(initial, book.events)


def test_retrieval_cache_is_bounded_and_copies_only_agent_values():
    config = CognitionConfig(archive_size=8, retrieve_count=3)
    memory = ExperienceMemory(query="liquidity")
    for i in range(40):
        memory.add(str(i), i, "receipt", {"note": "liquidity", "nested": {"value": i}}, 0.5, config)
        context = memory.observe_for_plan(
            {"market": {"tick": i}, "day": 0, "observed_messages": []}, config
        )
        assert len(memory._terms) <= 8
        assert set(memory._by_id) == {r["memory_id"] for r in memory.records}
    serialized = asdict(memory)
    assert "_terms" not in serialized and "_by_id" not in serialized
    context["memories"][0]["record"]["content"]["nested"]["value"] = -1
    assert all(r["content"]["nested"]["value"] >= 0 for r in memory.records)
    branch = copy.deepcopy(memory)
    branch.records[0]["content"]["nested"]["value"] = -2
    assert memory.records[0]["content"]["nested"]["value"] >= 0
    assert asdict(ExperienceMemory(**serialized)) == serialized


def test_validator_cache_tracks_schema_contents_and_never_caches_responses(monkeypatch):
    import wolfbench.llm.backend as backend_module

    _compiled_validator.cache_clear()
    schema = {
        "type": "object",
        "properties": {"x": {"type": "integer", "const": 1}},
        "required": ["x"],
        "additionalProperties": False,
    }
    calls = []

    def respond(request, schema):
        calls.append(request.request_id)
        return {"x": schema["properties"]["x"]["const"]}

    def forbid_pool(*args, **kwargs):
        raise AssertionError("one synchronous request must not construct a thread pool")

    monkeypatch.setattr(backend_module, "ThreadPoolExecutor", forbid_pool)
    with MockBackend(responder=respond) as backend:
        request = DecisionRequest("same-id", "system", "user", 1)
        assert backend.generate_batch([request], schema) == [{"x": 1}]
        assert backend.generate_batch([request], schema) == [{"x": 1}]
        schema["properties"]["x"]["const"] = 2
        assert backend.generate_batch([request], schema) == [{"x": 2}]
        assert backend.cache_hits == 0 and len(calls) == 3
    assert _compiled_validator.cache_info().misses == 2
    assert _compiled_validator.cache_info().hits == 1
    with pytest.raises(Exception):
        _compiled_validator(
            json.dumps({"type": "object", "$ref": "https://invalid.example/schema"})
        )


def test_fast_artifact_compression_is_lossless_deterministic_and_strict(tmp_path):
    value = {"中文": [0.1, {"message": "repeat" * 100}], "empty": None}
    a, b = tmp_path / "a.gz", tmp_path / "b.gz"
    write_json_gzip(a, value)
    write_json_gzip(b, value)
    assert a.read_bytes() == b.read_bytes()
    assert json.loads(gzip.decompress(a.read_bytes())) == value
    with pytest.raises(FileExistsError):
        write_json_gzip(a, value)
    with pytest.raises(ValueError):
        write_json_gzip(tmp_path / "invalid.gz", {"x": float("nan")})
