"""Fast paths must preserve value semantics, isolation and strict validation."""

import copy
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import pytest
import zstandard

from wolfbench.artifacts import (
    copy_json_tree,
    read_json,
    write_json,
    write_json_gzip,
    write_json_zstd,
)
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
        assert len(memory._relevance) <= 8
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


@pytest.mark.parametrize(
    "writer,suffix", [(write_json, ".json"), (write_json_gzip, ".gz"), (write_json_zstd, ".zst")]
)
def test_current_and_historical_artifacts_read_back_exactly(tmp_path, writer, suffix):
    value = {"中文": [1e-300, -0.0, 9007199254740993, {"nested": [True, None]}]}
    a, b = tmp_path / ("a" + suffix), tmp_path / ("b" + suffix)
    writer(a, value)
    writer(b, value)
    assert a.read_bytes() == b.read_bytes()
    assert read_json(a) == value
    assert json.dumps(read_json(a), sort_keys=True) == json.dumps(value, sort_keys=True)
    with pytest.raises(FileExistsError):
        writer(a, value)
    invalid = tmp_path / ("invalid" + suffix)
    with pytest.raises(ValueError):
        writer(invalid, {"x": float("nan")})
    assert not invalid.exists()


@pytest.mark.parametrize("damage", ["truncate", "checksum", "trailing", "second_frame"])
def test_zstandard_artifact_corruption_is_rejected(tmp_path, damage):
    path = tmp_path / "corrupt.json.zst"
    write_json_zstd(path, {"receipt": ["exact evidence", 3]})
    data = path.read_bytes()
    if damage == "truncate":
        data = data[:-1]
    elif damage == "checksum":
        data = data[:-1] + bytes([data[-1] ^ 1])
    elif damage == "trailing":
        data += b"ignored evidence"
    else:
        data += data
    path.write_bytes(data)
    with pytest.raises(zstandard.ZstdError):
        read_json(path)


@pytest.mark.parametrize("payload", [b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":1e999}'])
def test_compressed_json_still_rejects_ambiguous_and_nonfinite_evidence(tmp_path, payload):
    path = tmp_path / "invalid.json.zst"
    path.write_bytes(zstandard.ZstdCompressor(write_checksum=True).compress(payload))
    with pytest.raises(ValueError):
        read_json(path)


def test_memory_query_changes_and_reused_evicted_ids_do_not_reuse_relevance():
    config = CognitionConfig(archive_size=2, retrieve_count=1)
    memory = ExperienceMemory(query="liquidity")
    memory.add("a", 1, "message", "liquidity", 0.5, config)
    memory.add("b", 2, "message", "correction", 0.5, config)

    def retrieve(tick):
        return memory.observe_for_plan(
            {"market": {"tick": tick}, "day": 0, "observed_messages": []}, config
        )["memories"][0]

    assert retrieve(3)["record"]["memory_id"] == "a"
    memory.query = "correction"
    assert retrieve(4)["record"]["memory_id"] == "b"
    memory.add("c", 5, "message", "unrelated", 0.5, config)
    memory.add("a", 6, "message", "correction", 0.5, config)
    selected = retrieve(7)
    assert selected["record"]["memory_id"] == "a"
    assert selected["components"]["relevance"] == 1


@pytest.mark.parametrize(
    "value",
    [
        [],
        (None, True, -0.0, 1e-300),
        [{"text": '转发\n"\\', "values": [i, 0.1]} for i in range(300)],
        {"empty": [], "plans": [{"number": i} for i in range(300)], "metadata": {"a": 1}},
        {1: "non-string key"},
        42,
    ],
)
def test_streamed_json_preserves_the_exact_standard_encoder_bytes(tmp_path, value):
    path = tmp_path / "stream.json.zst"
    write_json_zstd(path, value)
    packed = path.read_bytes()
    assert zstandard.get_frame_parameters(packed).has_checksum
    decoder = zstandard.ZstdDecompressor().decompressobj()
    assert decoder.decompress(packed) == json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
    assert decoder.eof and not decoder.unused_data


def test_failed_stream_never_publishes_a_partial_evidence_file(tmp_path):
    path = tmp_path / "late-error.json.zst"
    with pytest.raises(ValueError):
        write_json_zstd(path, [0] * 300 + [float("nan")])
    assert list(tmp_path.iterdir()) == []


def test_concurrent_writers_cannot_overwrite_evidence(tmp_path):
    path = tmp_path / "shared.json.zst"

    def write(marker):
        try:
            write_json_zstd(path, {"owner": marker, "events": [marker] * 300})
            return marker
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = [v for v in pool.map(write, (1, 2)) if v is not None]
    assert len(winners) == 1
    assert read_json(path) == {"owner": winners[0], "events": [winners[0]] * 300}
    assert list(tmp_path.iterdir()) == [path]
