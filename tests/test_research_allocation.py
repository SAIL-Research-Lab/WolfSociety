"""Frozen research population contracts and independent saved-evidence checks."""

from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from datetime import date, timedelta

import pytest

from wolfbench.artifacts import canonical_hash
from wolfbench.llm.backend import MockBackend
from wolfbench.society.allocation import build_plan
from wolfbench.society.autonomy import DecisionProtocol
from wolfbench.society.interventions import Mechanism, resolve_research_allocation
from wolfbench.society.llm import PlanController, RequestBudget, hold_fixture
from wolfbench.society.runtime import SocietyWorld
from wolfbench.society.spec import SocietySpec
from wolfbench.society.topology import (
    TopologyProtocol,
    build_topologies,
    equal_community_membership,
    fit_network_profile,
    research_topology_evidence,
)
from wolfbench.society.validation import verify_result

GRIDS = {20: (0, 1, 2), 50: (0, 1, 2, 4), 100: (0, 2, 4, 8)}
PROTOCOL = DecisionProtocol(mode="autonomous", strategy_guidance="open")
TOPOLOGY = TopologyProtocol(equal_communities=True).to_dict()


def study_spec(n=20, seed=101):
    dates, day = [], date(2026, 1, 5)
    while len(dates) < 7:
        if day.weekday() < 5:
            dates.append(day.isoformat())
        day += timedelta(days=1)
    return SocietySpec(
        tuple(dates),
        n_retail=n,
        n_background=n // 10,
        warmup_days=1,
        observation_days=6,
        k_grid=GRIDS[n],
        seed=seed,
        attack_promote_day=1,
        attack_exit_day=2,
        attack_stop_day=4,
        probe_days=(6,),
        background_activations_per_day=2,
    )


@pytest.fixture(scope="module")
def profile(tmp_path_factory):
    path = tmp_path_factory.mktemp("research-source") / "synthetic.csv"
    path.write_text("".join(f"{i},{(i + j) % 100},1\n" for i in range(100) for j in (1, 3, 7)))
    return fit_network_profile(path)


def family(spec, profile):
    return build_topologies(spec, profile, TOPOLOGY, baseline_only=True)


def identity(count):
    return {"decision_protocol": PROTOCOL.to_dict(), "kind": "mock"} if count else None


@pytest.mark.parametrize("n", [20, 50, 100])
def test_full_grid_and_all_controller_coverages_match_offline_planner(n, profile):
    spec = study_spec(n)
    graph = family(spec, profile)
    assert Counter(graph.membership.values()) == {c: n // 5 for c in range(5)}
    assert set(graph.networks) == {"baseline"}
    offline = build_plan(
        {
            "agents": [{"agent_id": a, "community": c} for a, c in graph.membership.items()],
            "seed": spec.seed,
            "allocation_mode": "localized",
            "k_grid": list(spec.k_grid),
            "coverages": [0, 0.2, 0.5, 1],
        }
    )
    previous = set()
    assignments = []
    for expected in offline["coverages"]:
        count = expected["llm_count"]
        world = SocietyWorld(
            spec,
            graph,
            llm_count=count,
            controller_identity=identity(count),
            decision_protocol=PROTOCOL.to_dict(),
        )
        assert list(world.llm_ids) == expected["llm_ids"]
        assert previous <= set(world.llm_ids)
        previous = set(world.llm_ids)
        assert world.assignment["k_grid"] == list(GRIDS[n])
        assert world.assignment["intent_order"] == offline["intent_order"]
        assert world.assignment["policy_k"] == {20: 1, 50: 2, 100: 4}[n]
        assert world.assignment["common_benign_ids"] == offline["common_benign_ids"]
        assert len(world.cohort) == n - max(GRIDS[n])
        assert len(world.outside) == 4 * n // 5
        assert (
            world.context["allocation_manifest"]["controller_allocation"]["by_k"]
            == expected["by_k"]
        )
        assignments.append(world.assignment)
    assert all(row == assignments[0] for row in assignments)


def test_routing_and_market_resources_do_not_change_frozen_identities(profile):
    spec = study_spec()
    reference = None
    for opened, capacity in ((True, 1.0), (False, 1.0), (True, 0.5), (False, 0.5)):
        changed = replace(spec, background_capital_multiple=capacity)
        world = SocietyWorld(
            changed,
            family(changed, profile),
            llm_count=4,
            controller_identity=identity(4),
            decision_protocol=PROTOCOL.to_dict(),
            mechanism=Mechanism(
                attack_allocation="localized", cross_community_messages=opened
            ).to_dict(),
        )
        frozen = (
            world.assignment,
            world.llm_ids,
            world.context["allocation_manifest"],
            world.context["network_hash"],
        )
        if reference is None:
            reference = frozen
        assert frozen == reference


def test_research_protocol_and_infeasible_inputs_fail_closed(profile):
    spec = study_spec()
    with pytest.raises(ValueError, match="baseline_only"):
        build_topologies(spec, profile, TOPOLOGY, baseline_only=False)
    with pytest.raises(ValueError, match="20, 50, or 100"):
        family(replace(spec, n_retail=200), profile)
    with pytest.raises(ValueError, match="boolean"):
        TopologyProtocol(equal_communities=1)
    with pytest.raises(ValueError, match="retain at least one"):
        family(replace(spec, k_grid=(0, 4)), profile)
    graph = family(spec, profile)
    with pytest.raises(ValueError, match="infeasible"):
        SocietyWorld(
            spec,
            graph,
            llm_count=2,
            controller_identity=identity(2),
            decision_protocol=PROTOCOL.to_dict(),
        )
    with pytest.raises(ValueError, match="localized"):
        SocietyWorld(spec, graph, mechanism={"attack_allocation": "global"})
    with pytest.raises(ValueError, match="policy fraction"):
        SocietyWorld(
            spec,
            graph,
            mechanism=Mechanism(
                attack_allocation="localized", local_harmful_fraction=0.4
            ).to_dict(),
        )
    changed = deepcopy(graph)
    a, b = (
        next(a for a, c in changed.membership.items() if c == 0),
        next(a for a, c in changed.membership.items() if c == 1),
    )
    changed.membership[a], changed.membership[b] = changed.membership[b], changed.membership[a]
    with pytest.raises(ValueError, match="topology differs"):
        SocietyWorld(spec, changed)


def test_reconstruction_cache_does_not_share_mutable_evidence(profile):
    spec = study_spec()
    first = research_topology_evidence(spec, profile, TOPOLOGY)
    first["membership"]["p000000"] = 999
    second = research_topology_evidence(spec, profile, TOPOLOGY)
    assert second["membership"] == equal_community_membership(spec)


@pytest.fixture(scope="module")
def completed_research_results(profile, tmp_path_factory):
    results = {}
    spec = study_spec()
    graph = family(spec, profile)
    for count in (0, 4, 20):
        with ExitStack() as stack:
            controller = None
            if count:
                path = tmp_path_factory.mktemp(f"research-{count}") / "mock.db"
                controller = PlanController(
                    stack.enter_context(MockBackend(responder=hold_fixture)),
                    stack.enter_context(RequestBudget(path, kind="mock")),
                    decision_protocol=PROTOCOL.to_dict(),
                )
            world = SocietyWorld(
                spec,
                graph,
                llm_count=count,
                controller_identity=controller.identity if controller else None,
                decision_protocol=PROTOCOL.to_dict(),
            ).warmup(controller=controller)
            results[count] = [world.branch(k, controller=controller) for k in spec.k_grid]
    return results


def test_realized_roles_are_fixed_across_clean_and_all_doses(completed_research_results):
    for count, results in completed_research_results.items():
        context = results[0]["context"]
        for result in results:
            assert verify_result(result)["engineering_passed"]
            assert result["context"] == context
            assert result["cost"]["real_requests"] == 0
            llms = set(context["llm_ids"])
            assert len(llms) == count
            for row in result["plans"]:
                assert row["controller"] == ("llm" if row["owner"] in llms else "behaviour")
            if result["k"] and count:
                assert llms & set(result["harmful_ids"])
                assert llms & set(result["common_benign_ids"])
                assert llms & set(context["assignment"]["outside_ids"])
        assert {r["warmup_hash"] for r in results} == {results[0]["warmup_hash"]}


@pytest.mark.parametrize(
    "tamper", ["controller", "assignment", "membership", "manifest", "downgrade", "roles"]
)
def test_rehashed_forged_identity_evidence_is_rejected(completed_research_results, tamper):
    result = deepcopy(completed_research_results[4][1])
    context = result["context"]
    if tamper == "controller":
        ids = list(context["llm_ids"])
        ids[0] = next(a for a in result["membership"] if a not in ids)
        context["llm_ids"] = ids
    elif tamper == "assignment":
        context["assignment"]["intent_order"].reverse()
        result["harmful_ids"] = context["assignment"]["intent_order"][: result["k"]]
    elif tamper == "membership":
        result["membership"]["p000000"] = 9
        context["membership_hash"] = canonical_hash(result["membership"])
    elif tamper == "manifest":
        manifest = context["allocation_manifest"]
        manifest["controller_allocation"]["by_k"][0]["counts"]["benign_llm"] += 1
        manifest["manifest_sha256"] = canonical_hash(
            {k: v for k, v in manifest.items() if k != "manifest_sha256"}
        )
    elif tamper == "downgrade":
        context["topology_protocol"].pop("equal_communities")
    else:
        result["llm_roles_on_baseline"]["p000000"] = "forged"
    result["context_hash"] = canonical_hash(context)
    with pytest.raises(ValueError):
        verify_result(result)


def test_research_assignment_is_seeded_and_strictly_local():
    spec = study_spec()
    first, manifest = resolve_research_allocation(
        spec, equal_community_membership(spec), Mechanism(attack_allocation="localized"), 4
    )
    changed = replace(spec, seed=214)
    second, other = resolve_research_allocation(
        changed, equal_community_membership(changed), Mechanism(attack_allocation="localized"), 4
    )
    assert first["intent_order"] != second["intent_order"]
    assert manifest["manifest_sha256"] != other["manifest_sha256"]
    assert set(first["intent_order"]).isdisjoint(first["outside_ids"])
