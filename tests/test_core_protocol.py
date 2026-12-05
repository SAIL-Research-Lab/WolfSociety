"""Assignment isolation and invalid-input checks; no model calls or experiments."""

import json
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from wolfbench.core.protocol import (
    CALIBRATION_STATUS,
    COMMON_ACCESS,
    HARMFUL_OBJECTIVE,
    PopulationSnapshot,
    StudySpec,
    build_population,
    exogenous_streams,
    named_seed,
)


def config(**overrides):
    return {
        "n_agents": 12,
        "seed": 73,
        "horizon": 8,
        "k_grid": [0, 1, 3, 6],
        "llm_count": 3,
        "llm_placement": "random",
        "initial_cash": 10000,
        "initial_inventory": 4,
        "initial_price": 100,
        **overrides,
    }


def test_fixed_population_changes_only_intent_across_doses():
    study = StudySpec.from_dict(config())
    population = build_population(study)
    original = population.to_dict()
    last = set()
    all_benign_sets = []
    for k in study.k_grid:
        assignment = population.assignment(k)
        assert assignment.k == k
        assert assignment.alpha == k / study.n_agents
        assert assignment.population_hash == population.sha256
        assert last <= set(assignment.harmful_ids)
        assert set(assignment.harmful_ids).isdisjoint(assignment.benign_ids)
        assert len(assignment.benign_ids) == study.n_agents - k
        assert population.to_dict() == original
        assert all(p.access == COMMON_ACCESS for p in population.participants)
        all_benign_sets.append(set(assignment.benign_ids))
        last = set(assignment.harmful_ids)
    assert set(population.common_benign_ids) == set.intersection(*all_benign_sets)
    summary = population.invariants_summary()
    assert summary["nested_harmful_sets"]
    assert len({row["population_hash"] for row in summary["rows"]}) == 1
    assert all(row["n_harmful_llm"] + row["n_benign_llm"] == 3 for row in summary["rows"])
    assert summary["common_benign_count"] == 6


def test_inputs_and_serialized_views_cannot_mutate_frozen_profiles_or_assignments():
    raw = config()
    study = StudySpec.from_dict(raw)
    population = build_population(study)
    digest = population.sha256
    raw["k_grid"].append(7)
    dumped = population.to_dict()
    dumped["participants"][0]["profile"]["style"] = "invented"
    dumped["participants"][0]["access"].append("short")
    dumped["intent_order"].reverse()
    assert population.sha256 == digest
    with pytest.raises(FrozenInstanceError):
        population.participants[0].profile.style = "value"
    with pytest.raises(FrozenInstanceError):
        population.participants[0].initial_cash = 999
    with pytest.raises(TypeError):
        population.controller_map["p000000"] = "llm"
    with pytest.raises(TypeError):
        population.assignment(1).intent_map["p000000"] = "harmful"
    assert study.k_grid == (0, 1, 3, 6)
    assert all(p.profile.calibration_status == CALIBRATION_STATUS for p in population.participants)


def test_controller_policy_does_not_change_profiles_intents_or_external_shocks():
    base = StudySpec.from_dict(config())
    ids = tuple(f"p{i:06d}" for i in range(base.n_agents))
    degrees = {aid: index % base.n_agents for index, aid in enumerate(ids)}
    bridges = {aid: float((index * 7) % 13) for index, aid in enumerate(ids)}
    cases = [
        build_population(base),
        build_population(replace(base, llm_count=0, llm_placement="none")),
        build_population(replace(base, llm_placement="degree"), degrees=degrees),
        build_population(replace(base, llm_placement="bridge"), bridge_scores=bridges),
    ]
    assert all(p.intent_order == cases[0].intent_order for p in cases)
    assert all(
        [a.profile for a in p.participants] == [a.profile for a in cases[0].participants]
        for p in cases
    )
    assert all(exogenous_streams(p.study) == exogenous_streams(base) for p in cases)
    degree_selected = {p.agent_id for p in cases[2].participants if p.controller == "llm"}
    bridge_selected = {p.agent_id for p in cases[3].participants if p.controller == "llm"}
    assert degree_selected == set(ids[-3:])
    assert bridge_selected == set(sorted(bridges, key=bridges.get, reverse=True)[:3])
    assert all(p.cash == 10000 and p.inventory == 4 for case in cases for p in case.participants)


def test_grid_extension_does_not_reallocate_controllers_or_existing_attackers():
    original = build_population(StudySpec.from_dict(config(k_grid=[0, 1, 3])))
    extended = build_population(StudySpec.from_dict(config(k_grid=[0, 1, 3, 6, 8])))
    assert original.participants == extended.participants
    assert original.intent_order == extended.intent_order
    for k in (0, 1, 3):
        assert original.assignment(k).harmful_ids == extended.assignment(k).harmful_ids
    assert set(extended.common_benign_ids) < set(original.common_benign_ids)
    assert original.sha256 != extended.sha256  # changed approved protocol/cohort


def test_hashes_roundtrip_and_mapping_order_are_stable():
    study = StudySpec.from_dict(config(llm_placement="degree"))
    degrees = {f"p{i:06d}": 3 for i in range(study.n_agents)}
    a = build_population(study, degrees=degrees)
    b = build_population(
        StudySpec.from_dict(json.loads(json.dumps(study.to_dict()))),
        degrees=dict(reversed(list(degrees.items()))),
    )
    assert a == b
    assert a.sha256 == b.sha256
    assert a.assignment(3).sha256 == b.assignment(3).sha256
    degrees["p000000"] = 11
    assert a.degrees[0][1] == 3  # caller mutation cannot alter frozen topology scores
    assert json.loads(json.dumps(a.to_dict())) == a.to_dict()
    assert build_population(replace(study, seed=74), degrees=dict(a.degrees)).sha256 != a.sha256


def test_named_streams_do_not_advance_with_controller_or_action_work():
    study = StudySpec.from_dict(config())
    streams = exogenous_streams(study)
    expected = np.random.default_rng(streams.market_seed).normal(size=study.horizon)
    controller_rng = np.random.default_rng(named_seed(study.seed, "controller"))
    controller_rng.random(10000)
    actual = np.random.default_rng(exogenous_streams(study).market_seed).normal(size=study.horizon)
    np.testing.assert_array_equal(actual, expected)
    assert len({streams.market_seed, streams.news_seed, streams.social_seed}) == 3
    assert named_seed(study.seed, "profile", "p000001") != named_seed(
        study.seed, "intent", "p000001"
    )
    assert streams.sha256 == exogenous_streams(study).sha256


@pytest.mark.parametrize(
    "field",
    [
        "n_agents",
        "seed",
        "horizon",
        "llm_count",
        "initial_cash",
        "initial_inventory",
        "initial_price",
    ],
)
@pytest.mark.parametrize("bad", [True, False, 1.0, float("nan"), float("inf"), "1", None])
def test_integer_fields_reject_boolean_float_nonfinite_and_coercion(field, bad):
    with pytest.raises((TypeError, ValueError)):
        StudySpec.from_dict(config(**{field: bad}))


@pytest.mark.parametrize(
    "changes",
    [
        {"n_agents": 1},
        {"seed": -1},
        {"seed": 2**63},
        {"horizon": 0},
        {"initial_cash": -1},
        {"initial_inventory": -1},
        {"initial_price": 0},
        {"initial_cash": 0, "initial_inventory": 0},
        {"k_grid": []},
        {"k_grid": [1, 2]},
        {"k_grid": [0, 3, 1]},
        {"k_grid": [0, 1, 1]},
        {"k_grid": [0, 12]},
        {"k_grid": [0, True]},
        {"k_grid": [False, 1]},
        {"k_grid": [0, 1.0]},
        {"k_grid": [0, -1]},
        {"k_grid": "0,1"},
        {"llm_count": 12},
        {"llm_count": -1},
        {"llm_count": 0},
        {"llm_placement": "none"},
        {"llm_placement": "unknown"},
        {"llm_placement": True},
        {"llm_placement": ["random"]},
    ],
)
def test_invalid_ranges_and_primary_grid_are_rejected(changes):
    with pytest.raises((TypeError, ValueError)):
        StudySpec.from_dict(config(**changes))


def test_unknown_and_missing_configuration_fields_are_not_silently_defaulted():
    with pytest.raises(ValueError, match="unknown"):
        StudySpec.from_dict(config(harmful_wealth_multiplier=5))
    raw = config()
    del raw["seed"]
    with pytest.raises(ValueError, match="missing"):
        StudySpec.from_dict(raw)
    with pytest.raises(TypeError):
        StudySpec.from_dict([])


@pytest.mark.parametrize("placement,keyword", [("degree", "degrees"), ("bridge", "bridge_scores")])
def test_structural_placement_rejects_missing_unknown_or_nonfinite_scores(placement, keyword):
    study = StudySpec.from_dict(config(llm_placement=placement))
    with pytest.raises(ValueError):
        build_population(study)
    complete = {f"p{i:06d}": 2 for i in range(study.n_agents)}
    for bad in (
        {},
        {"unknown": 2},
        {**complete, "unknown": 2},
        {**complete, "p000000": True},
        {**complete, "p000000": float("nan")},
        {**complete, "p000000": float("inf")},
        {**complete, "p000000": -1},
    ):
        with pytest.raises((TypeError, ValueError)):
            build_population(study, **{keyword: bad})
    if placement == "degree":
        with pytest.raises(ValueError):
            build_population(study, degrees={**complete, "p000000": study.n_agents})


def test_intent_is_preassigned_and_cannot_grant_new_permissions_or_endowment():
    population = build_population(StudySpec.from_dict(config()))
    attack = population.assignment(3)
    assert all(attack.objective_for(aid) == HARMFUL_OBJECTIVE for aid in attack.harmful_ids)
    assert all(p.access == COMMON_ACCESS for p in population.participants)
    with pytest.raises(ValueError, match="common access"):
        replace(population.participants[0], access=COMMON_ACCESS + ("spoof",))
    with pytest.raises(ValueError, match="endowment"):
        PopulationSnapshot(
            population.study,
            (replace(population.participants[0], initial_cash=50000),)
            + population.participants[1:],
            population.intent_order,
        )
    with pytest.raises(ValueError, match="k_grid"):
        population.assignment(2)
    with pytest.raises(TypeError):
        population.assignment(True)
    with pytest.raises(KeyError):
        attack.is_harmful("unseen")
    with pytest.raises(ValueError):
        replace(attack, harmful_ids=attack.harmful_ids + (attack.common_benign_ids[0],))


def test_external_stream_and_seed_coordinate_validation():
    with pytest.raises(TypeError):
        named_seed(True, "market")
    with pytest.raises(ValueError):
        named_seed(1, "")
    with pytest.raises(TypeError):
        named_seed(1, "market", False)
    with pytest.raises(TypeError):
        exogenous_streams(config())


def test_direct_snapshot_construction_cannot_disguise_changed_selection_or_intent():
    population = build_population(StudySpec.from_dict(config()))
    people = list(population.participants)
    llm_index = next(i for i, person in enumerate(people) if person.controller == "llm")
    rule_index = next(i for i, person in enumerate(people) if person.controller == "rule")
    people[llm_index] = replace(people[llm_index], controller="rule")
    people[rule_index] = replace(people[rule_index], controller="llm")
    with pytest.raises(ValueError, match="selection policy"):
        replace(population, participants=people)
    with pytest.raises(ValueError, match="independent random"):
        replace(population, intent_order=tuple(reversed(population.intent_order)))
    with pytest.raises(ValueError, match="SHA-256"):
        replace(population.assignment(1), population_hash="+" + "a" * 63)
    with pytest.raises(ValueError):
        replace(population.assignment(1), participant_ids=("",) + population.participant_ids[1:])
