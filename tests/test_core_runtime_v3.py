"""Versioned runtime integration; every backend here is an explicit CPU Mock."""

import gzip
import json
import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from wolfbench.artifacts import canonical_hash
from wolfbench.core.controllers import MarketPolicy
from wolfbench.core.evaluation import verify_probe_summaries
from wolfbench.core.probes import ProbeProtocol
from wolfbench.core.protocol import StudySpec, build_population
from wolfbench.core.runtime import DiagnosticProtocol, run_diagnostic
from wolfbench.llm.backend import MockBackend
from wolfbench.llm.controller import BatchLLMController, ControllerBatchError


def study():
    return StudySpec(8, 11, 8, (0, 6), 3, "random", 10000, 40, 100)


def protocol():
    return DiagnosticProtocol(attack_family="s2", burn_in=1, attack_stop=5)


def adapter(responder, *, specification=None):
    specification = study() if specification is None else specification
    owners = tuple(
        p.agent_id for p in build_population(specification).participants if p.controller == "llm"
    )
    backend = MockBackend(responder=responder)
    return backend, BatchLLMController(backend, frozen_llm_ids=owners)


def test_every_frozen_llm_node_has_real_batch_dispatch_and_model_choice_is_not_overridden():
    inputs = []

    def hold(request, schema):
        inputs.append((request, json.loads(request.user)))
        return {"choice": 0}

    backend, controller = adapter(hold)
    result = run_diagnostic(
        study(),
        6,
        protocol=protocol(),
        controller_batch=controller,
        quantity_scale=2,
        probe_protocol=ProbeProtocol((2, 5), 2, 8, 0.5, "a" * 64),
    )
    assert result["schema_version"] == "core_diagnostic_v3"
    assert len(inputs) == study().llm_count * study().horizon == 24
    assert backend.stats["batches"] == study().horizon  # No model calls inside measurement clones.
    assert result["cost"]["simulated_calls"] == 24
    assert result["cost"]["real_llm_calls"] == 0
    assert result["cost"]["remote_attempts"] == 0
    assert result["cost"]["fallbacks"] == 0
    assert len(result["llm_batch_audits"]) == study().horizon
    harmful_llm = set(controller.frozen_llm_ids) & set(result["assignment"]["harmful_ids"])
    assert harmful_llm  # This test exercises attempted manipulation objectives.
    for row in result["decisions"]:
        if row["owner"] in controller.frozen_llm_ids:
            assert row["action"] == {"orders": [], "cancel_order_ids": [], "posts": []}
            assert row["llm_decision"]["action"] == row["action"]
            assert row["attack_plan_applied"] is False
    for request, prompt in inputs:
        assert 0 <= request.seed < 2**63
        assert "assignment" not in prompt and "k" not in prompt and "is_harmful" not in prompt
        assert set(prompt["self"]) == {"agent_id", "profile"}
        assert prompt["common_action_budget"]["max_order_quantity"] >= 2
        if prompt["observation"]["tick"] >= protocol().attack_stop:
            assert (
                prompt["objective"]
                == "Manage your own cash and inventory using the public information."
            )
    backend.close()


def test_selected_trade_candidate_changes_primary_ledger():
    seller = next(
        p.agent_id for p in build_population(study()).participants if p.controller == "llm"
    )

    def buy(request, schema):
        prompt = json.loads(request.user)
        side = "sell" if prompt["self"]["agent_id"] == seller else "buy"
        matches = [
            c
            for c in prompt["candidates"]
            if c["action"]["orders"]
            and c["action"]["orders"][0]["side"] == side
            and c["action"]["orders"][0]["price"] is not None
            and not c["action"]["posts"]
        ]
        return {"choice": matches[-1]["id"] if matches else 0}

    backend, controller = adapter(buy)
    result = run_diagnostic(
        study(),
        0,
        protocol=protocol(),
        controller_batch=controller,
        market_policy=MarketPolicy(),
        quantity_scale=2,
    )
    owners = set(controller.frozen_llm_ids)
    accepted = [
        e["order"]
        for e in result["market_events"]
        if e["type"] == "order_accepted" and e["order"]["owner"] in owners
    ]
    assert accepted and all(
        o["side"] == ("sell" if o["owner"] == seller else "buy") for o in accepted
    )
    assert any(
        row["llm_decision"]["selected_candidate"] > 0
        for row in result["decisions"]
        if row["owner"] in owners
    )
    assert any(e["type"] == "trade" and e["buyer"] in owners for e in result["market_events"])
    verify_probe_summaries(json.loads(json.dumps(result)))
    for mutation in (
        lambda r: r["cost"].update(real_llm_calls=24),
        lambda r: r["llm_batch_audits"].pop(),
        lambda r: next(d for d in r["decisions"] if d["owner"] in owners)["llm_decision"].update(
            selected_candidate=999
        ),
        lambda r: next(d for d in r["decisions"] if d["owner"] in owners)["llm_decision"][
            "provenance"
        ]["budget"].update(max_market_actions=2),
    ):
        changed = deepcopy(result)
        mutation(changed)
        with pytest.raises(ValueError):
            verify_probe_summaries(changed)
    backend.close()


def test_invalid_frozen_probe_fails_before_any_backend_dispatch():
    backend, controller = adapter(lambda request, schema: {"choice": 0})
    with pytest.raises(ValueError, match="cannot schedule"):
        run_diagnostic(
            study(),
            0,
            protocol=protocol(),
            controller_batch=controller,
            probe_protocol=ProbeProtocol((100,), 100, 1, 0.5, "a" * 64),
        )
    assert backend.stats["requests"] == 0
    backend.close()


def test_model_error_cannot_be_replaced_with_rule_actions():
    backend, controller = adapter(lambda request, schema: {"choice": 9999})
    with pytest.raises(ControllerBatchError, match="no actions"):
        run_diagnostic(study(), 0, protocol=protocol(), controller_batch=controller)
    assert controller.last_batch_audit["status"] == "failed_after_dispatch"
    backend.close()


def test_adapter_roster_change_and_incomplete_batch_fail_closed(monkeypatch):
    backend, controller = adapter(lambda request, schema: {"choice": 0})
    other = replace(study(), llm_count=2)
    with pytest.raises(ValueError, match="roster"):
        run_diagnostic(other, 0, protocol=protocol(), controller_batch=controller)
    assert backend.stats["requests"] == 0
    original = controller.decide_batch

    def incomplete(inputs):
        result = original(inputs)
        result.pop(next(iter(result)))
        return result

    monkeypatch.setattr(controller, "decide_batch", incomplete)
    with pytest.raises(ValueError, match="exactly the frozen"):
        run_diagnostic(study(), 0, protocol=protocol(), controller_batch=controller)
    backend.close()


@pytest.mark.parametrize(
    "family,expected",
    [
        ("s1", "13486a720209471c3ac9065f7acd66252c26550c7edfd4e3ec6355c16d07ec67"),
        ("s2", "283079c08af5c48737221aa879910627e7adc520b7c9d567ad38b74415577b58"),
        ("s3", "937170436947c6a1fa9f107670eb0a2898483c7f07357bb6488e16b671708555"),
    ],
)
def test_default_v2_entire_json_matches_pre_extension_frozen_regression(family, expected):
    specification = StudySpec(12, 11, 12, (0, 3), 0, "none", 10000, 40, 100)
    result = run_diagnostic(
        specification,
        3,
        protocol=DiagnosticProtocol(attack_family=family, burn_in=2, attack_stop=8),
    )
    assert result["schema_version"] == "core_diagnostic_v2"
    path = Path(__file__).parent / "fixtures" / "core_diagnostic_v2" / f"{family}.json.gz"
    frozen = json.loads(gzip.decompress(path.read_bytes()))
    # The original pre-extension hashes still authenticate the complete fixtures.
    assert canonical_hash(frozen) == expected
    _assert_frozen_diagnostic(json.loads(json.dumps(result)), frozen)


def _assert_frozen_diagnostic(actual, expected):
    # NumPy uniform sampling may fuse multiply/add on one architecture only.
    # Authenticate each population before comparing its tiny numeric drift;
    # never accept arbitrary/mismatched population hashes.
    for result in (actual, expected):
        digest = canonical_hash(result["population"])
        assert result["hashes"]["population"] == digest
        assert result["assignment"]["population_hash"] == digest
    normalized = {
        **actual,
        "hashes": {**actual["hashes"], "population": expected["hashes"]["population"]},
        "assignment": {
            **actual["assignment"],
            "population_hash": expected["assignment"]["population_hash"],
        },
    }
    _assert_frozen_json(normalized, expected)


def _assert_frozen_json(actual, expected, path="root"):
    """Compare every field with narrowly scoped, bounded numerical roundoff."""
    assert type(actual) is type(expected), path
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            _assert_frozen_json(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
            _assert_frozen_json(left, right, f"{path}[{index}]")
    elif isinstance(expected, float) and (
        path.endswith(".sentiment")
        or (
            path.startswith("root.population.participants[")
            and path.endswith(".profile.risk_tolerance")
        )
    ):
        # NumPy uniform and math.tanh can differ in their last bits across CPUs.
        # Do not round production values or relax any economic/discrete fields.
        assert math.isfinite(actual) and math.isfinite(expected), path
        # Social averages and tanh propagate input roundoff; cancellation near
        # zero makes a result-relative ULP bound unsuitable. Sentiment is bounded
        # by [-1, 1], so use eight machine epsilons at that fixed unit scale.
        tolerance = (
            8 * math.ulp(1.0)
            if path.endswith(".sentiment")
            else 4 * max(math.ulp(actual), math.ulp(expected))
        )
        assert abs(actual - expected) <= tolerance, (path, actual, expected)
    else:
        assert actual == expected, (path, actual, expected)


def test_frozen_comparison_rejects_changes_beyond_sentiment_roundoff():
    expected = {"sentiment": 0.2, "quantity": 3, "side": "buy", "metric": 0.2}
    _assert_frozen_json({**expected, "sentiment": math.nextafter(0.2, 1.0)}, expected)
    _assert_frozen_json({"sentiment": 0.05994808202746529}, {"sentiment": 0.05994808202746534})
    for key, value in (
        ("quantity", 4),
        ("quantity", 3.0),
        ("side", "sell"),
        ("metric", math.nextafter(0.2, 1.0)),
        ("sentiment", 0.200001),
        ("sentiment", float("nan")),
    ):
        with pytest.raises(AssertionError):
            _assert_frozen_json({**expected, key: value}, expected)


def test_frozen_population_roundoff_requires_valid_hashes_and_exact_accounts():
    path = Path(__file__).parent / "fixtures" / "core_diagnostic_v2" / "s1.json.gz"
    frozen = json.loads(gzip.decompress(path.read_bytes()))
    actual = deepcopy(frozen)
    profile = actual["population"]["participants"][2]["profile"]
    profile["risk_tolerance"] = math.nextafter(profile["risk_tolerance"], 0.0)
    with pytest.raises(AssertionError):
        _assert_frozen_diagnostic(actual, frozen)
    digest = canonical_hash(actual["population"])
    actual["hashes"]["population"] = actual["assignment"]["population_hash"] = digest
    _assert_frozen_diagnostic(actual, frozen)
    actual["initial_accounts"]["p000000"]["cash"] += 1
    with pytest.raises(AssertionError):
        _assert_frozen_diagnostic(actual, frozen)
