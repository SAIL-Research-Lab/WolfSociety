"""Causal memory, evidence integrity and paired cognitive interventions."""

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from wolfbench.artifacts import canonical_hash, read_json
from wolfbench.llm.backend import MockBackend
from wolfbench.society.autonomy import CognitivePlan, DecisionProtocol
from wolfbench.society.cognition import CognitionConfig, ExperienceMemory
from wolfbench.society.design import autonomy_pilot_bundle, cognition_pilot_plan, validate_bundle
from wolfbench.society.interventions import Mechanism
from wolfbench.society.llm import PlanController, RequestBudget, experience_fixture
from wolfbench.society.runner import analyze_checks, run_checks
from wolfbench.society.runtime import SocietyWorld
from wolfbench.society.topology import build_topologies
from wolfbench.society.validation import verify_result


@pytest.fixture(scope="module")
def inputs():
    return autonomy_pilot_bundle(
        read_json(Path(__file__).parents[1] / "examples/stock_society_inputs.json")
    )


@pytest.fixture(scope="module")
def cognitive_world(inputs, tmp_path_factory):
    spec = validate_bundle(inputs)
    family = build_topologies(
        spec, inputs["network_profile"], inputs["topology_protocol"], baseline_only=True
    )
    protocol = DecisionProtocol(mode="autonomous", strategy_guidance="open", cognition={})
    budget = RequestBudget(tmp_path_factory.mktemp("cognition") / "mock.db", kind="mock")
    payloads = []

    def responder(request, schema):
        payloads.append(json.loads(request.user))
        return experience_fixture(request, schema)

    backend = MockBackend(responder=responder)
    controller = PlanController(backend, budget, decision_protocol=protocol.to_dict())
    world = SocietyWorld(
        spec,
        family,
        llm_count=spec.n_retail,
        controller_identity=controller.identity,
        decision_protocol=protocol.to_dict(),
    )
    world.warmup(controller=controller)
    results = [world.branch(k, controller=controller) for k in (0, 4)]
    backend.close()
    return world, results, payloads, budget.used


def test_retrieval_relevance_can_recover_older_experience_and_is_bounded():
    config = CognitionConfig(archive_size=3, retrieve_count=1)
    memory = ExperienceMemory(query="liquidity correction")
    memory.add("older", 1, "message", "liquidity correction", 0.5, config)
    memory.add("newer", 2, "message", "football weather", 0.5, config)
    obs = {"market": {"tick": 10}, "day": 0, "observed_messages": []}
    ranked = deepcopy(memory).observe_for_plan(obs, config)
    recent = deepcopy(memory).observe_for_plan(obs, replace(config, retrieval="recent"))
    assert ranked["memories"][0]["record"]["memory_id"] == "older"
    assert recent["memories"][0]["record"]["memory_id"] == "newer"
    for i in range(3, 12):
        memory.add(str(i), i, "message", "bounded", 0.5, config)
    assert [r["memory_id"] for r in memory.records] == ["9", "10", "11"]


def test_actual_experience_reflection_and_planning_are_auditable(cognitive_world):
    world, results, payloads, used = cognitive_world
    assert used <= 20 * 2 * (1 + 2 * 6)
    for result in results:
        check = verify_result(result)["autonomy"]
        assert check["cognition_provenance_checked"] and check["reflections"] > 0
        assert not check["reflection_truth_or_human_validity_checked"]
        assert result["warmup_hash"] == world.state_hash()
        assert result["cost"]["real_requests"] == 0
        seen = {}
        for row in result["plans"]:
            obs = row["observation"]["cognition"]
            assert len(obs["memories"]) <= 8
            if row["plan"]["reflection"]["summary"]:
                key = row["owner"], row["day"]
                assert key not in seen
                seen[key] = True
            assert all(m["record"]["tick"] <= row["tick"] for m in obs["memories"])
        kinds = {
            m["record"]["kind"]
            for row in result["plans"]
            for m in row["observation"]["cognition"]["memories"]
        }
        assert kinds >= {"receipt", "message", "reflection", "observation"}
    assert all("phase" not in p for p in payloads)


@pytest.mark.parametrize(
    "tamper",
    [
        "foreign_evidence",
        "memory_text",
        "future_memory",
        "query",
        "eligibility",
        "source_root",
        "intention",
    ],
)
def test_saved_memory_tampering_fails_independent_replay(cognitive_world, tamper):
    result = deepcopy(cognitive_world[1][1])
    row = next(r for r in result["plans"] if r["plan"]["reflection"]["summary"])
    context = row["observation"]["cognition"]
    if tamper == "foreign_evidence":
        row["plan"]["reflection"]["evidence_ids"] = ["receipt:other-participant"]
    elif tamper == "memory_text":
        context["memories"][0]["record"]["content"] = {"summary": "invented"}
    elif tamper == "future_memory":
        context["memories"][0]["record"]["tick"] = row["tick"] + 1
    elif tamper == "query":
        context["query"] = "not from my previous plan or actual exposures"
    elif tamper == "eligibility":
        context["reflection_allowed"] = False
    elif tamper == "intention":
        context["continuing_intention"] = "not authored by me"
    else:
        row = next(
            r
            for r in result["plans"]
            if any(
                m["record"]["kind"] == "message" for m in r["observation"]["cognition"]["memories"]
            )
        )
        memory = next(
            m
            for m in row["observation"]["cognition"]["memories"]
            if m["record"]["kind"] == "message"
        )
        memory["record"]["content"]["root_id"] = "invented-root"
    with pytest.raises(ValueError):
        verify_result(result)


@pytest.mark.parametrize("reflection", [False, True])
def test_no_social_and_no_reflection_are_enforced(inputs, tmp_path, reflection):
    spec = validate_bundle(inputs)
    family = build_topologies(
        spec, inputs["network_profile"], inputs["topology_protocol"], baseline_only=True
    )
    protocol = DecisionProtocol(
        mode="autonomous", strategy_guidance="open", cognition={"reflection": reflection}
    )
    backend = MockBackend(responder=experience_fixture)
    controller = PlanController(
        backend,
        RequestBudget(tmp_path / "mock.db", kind="mock"),
        decision_protocol=protocol.to_dict(),
    )
    world = SocietyWorld(
        spec,
        family,
        llm_count=6,
        controller_identity=controller.identity,
        decision_protocol=protocol.to_dict(),
        mechanism=Mechanism(social_information=False).to_dict(),
    ).warmup(controller=controller)
    result = world.branch(4, controller=controller)
    backend.close()
    verify_result(result)
    for row in result["plans"]:
        context = row["observation"]["cognition"]
        assert not any(m["record"]["kind"] == "message" for m in context["memories"])
        if not reflection:
            assert not context["reflection_allowed"] and not row["plan"]["reflection"]["summary"]


def test_cognitive_protocol_and_fields_cannot_enable_unbounded_calls():
    assert "cognition" not in DecisionProtocol().to_dict()
    with pytest.raises(ValueError):
        DecisionProtocol(cognition={})
    with pytest.raises(ValueError):
        CognitionConfig(retrieve_count=17)
    with pytest.raises(ValueError):
        CognitivePlan(
            0.2,
            0,
            0,
            "none",
            "",
            "normal",
            0,
            reflection={"summary": "unsupported", "evidence_ids": []},
        )


def test_cognition_comparisons_use_own_clean_baselines(inputs, tmp_path):
    plan = cognition_pilot_plan(inputs, seeds=(101,))
    assert plan["worlds"] == 6 and plan["request_upper_bound"] == 1560
    assert cognition_pilot_plan(inputs)["request_upper_bound"] == 3120
    report = run_checks(
        inputs,
        plan["groups"],
        tmp_path / "batch",
        backend_config={"kind": "mock", "budget_path": str(tmp_path / "mock.db")},
    )
    assert report["engineering_passed"]
    analysis = analyze_checks(tmp_path / "batch", tmp_path / "analysis")
    contrasts = analysis["cognition_comparisons"]
    assert not contrasts["unmatched"] and len(contrasts["contrasts"]) == 4
    assert all(c["estimand"].startswith("(treated-own_clean)") for c in contrasts["contrasts"])
    identities = [g["decision_protocol"] for g in plan["groups"]]
    assert len({canonical_hash(i) for i in identities}) == 3
