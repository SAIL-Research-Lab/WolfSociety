"""Scientific-design invariants and independent execution checks, not fitted findings."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import date, timedelta

import pytest

from wolfbench.artifacts import canonical_hash
from wolfbench.core.market import LimitOrderBook
from wolfbench.llm.backend import MockBackend
from wolfbench.society.behaviour import BeliefState, ConditionalPlan, rule_plan
from wolfbench.society.design import campaign_plan
from wolfbench.society.llm import PlanController, RequestBudget, hold_fixture
from wolfbench.society.population import build_retail, intent_order, population_hash
from wolfbench.society.runtime import SocietyWorld
from wolfbench.society.spec import SocietySpec
from wolfbench.society.topology import TopologyProtocol, build_topologies, fit_network_profile
from wolfbench.society.validation import paired_metrics, verify_result


@pytest.fixture(scope="module")
def source_profile(tmp_path_factory):
    path = tmp_path_factory.mktemp("structure") / "toy.csv"
    path.write_text("".join(f"{i},{(i + j) % 100},1\n" for i in range(100) for j in (1, 3, 7)))
    return fit_network_profile(path)


@pytest.fixture(scope="module")
def dates():
    start, result = date(2026, 1, 5), []
    while len(result) < 40:
        if start.weekday() < 5:
            result.append(start.isoformat())
        start += timedelta(days=1)
    return tuple(result)


@pytest.fixture(scope="module")
def small_spec(dates):
    return SocietySpec(
        dates[:7],
        n_retail=20,
        n_background=4,
        warmup_days=1,
        observation_days=6,
        k_grid=(0, 1, 4),
        attack_promote_day=1,
        attack_exit_day=2,
        attack_stop_day=4,
        probe_days=(4, 6),
        background_activations_per_day=12,
    )


@pytest.fixture(scope="module")
def family(small_spec, source_profile):
    return build_topologies(small_spec, source_profile)


@pytest.fixture(scope="module")
def paired(small_spec, family):
    warm = SocietyWorld(small_spec, family).warmup()
    return warm, warm.branch(0), warm.branch(4)


def test_balanced_heterogeneous_population_and_independent_intent(dates):
    spec = SocietySpec(dates)
    people = build_retail(spec)
    assert Counter(p.profile.style for p in people) == {
        s: 40 for s in ("risk_averse", "value", "trend", "social", "aggressive")
    }
    for style in {p.profile.style for p in people}:
        assert len({p.profile.risk_tolerance for p in people if p.profile.style == style}) == 40
    low = [p.profile for p in people if p.profile.style == "risk_averse"]
    high = [p.profile for p in people if p.profile.style == "aggressive"]
    assert max(p.max_stock_fraction for p in low) < min(p.max_stock_fraction for p in high)
    assert min(p.reaction_delay_seconds for p in low) > max(p.reaction_delay_seconds for p in high)
    assert population_hash(people) == population_hash(
        build_retail(replace(spec, k_grid=(0, 10, 40)))
    )
    assert intent_order(spec) == intent_order(replace(spec, k_grid=(0, 10, 40)))


def test_degree_preserving_topology_and_frozen_roster(family):
    reports = family.reports
    assert (
        reports["segregated"]["cross_fraction"]
        < reports["baseline"]["cross_fraction"]
        < reports["bridged"]["cross_fraction"]
    )
    for row in reports.values():
        assert row["weak_components"] == 1
        assert row["largest_component_fraction"] == 1
        for field in ("in_degrees", "out_degrees", "n_edges", "membership_hash"):
            assert row[field] == reports["baseline"][field]
    assert len(set(family.llm_roster)) == 12
    assert Counter(family.llm_roles[a] for a in family.llm_roster[:6]) == {
        "degree": 2,
        "bridge": 2,
        "ordinary": 2,
    }
    assert Counter(family.llm_roles[a] for a in family.llm_roster) == {
        "degree": 4,
        "bridge": 4,
        "ordinary": 4,
    }


def test_calendar_is_elapsed_seconds_with_overnight_gap(small_spec):
    a, b = small_spec.session(0)
    c, d = small_spec.session(1)
    assert b - a == 23400
    assert c - b > 0
    assert d > c
    with pytest.raises(ValueError):
        replace(small_spec, session_dates=tuple(reversed(small_spec.session_dates)))


def test_replay_conservation_causality_and_style_reporting(paired):
    warm, clean, treated = paired
    for result in (clean, treated):
        assert verify_result(result)["engineering_passed"]
        totals = result["final_snapshot"]["totals"]
        assert totals["cash"] == totals["initial_cash"]
        assert totals["inventory"] == totals["initial_inventory"]
        assert result["cost"]["real_requests"] == 0
        assert len(result["probes"]) == 2
        assert sum(v["count"] for v in result["daily"][-1]["common_benign_by_style"].values()) == 16
    assert clean["warmup_hash"] == treated["warmup_hash"] == warm.state_hash()
    assert clean["daily"][0] == treated["daily"][0]
    assert clean["context_hash"] == treated["context_hash"]
    assert (
        paired_metrics(clean, treated)["unit_of_replication"]
        == "paired_world_seed_not_people_or_days"
    )


def test_checkpoint_clone_matches_direct_continuation(paired):
    warm, _, treated = paired
    direct = deepcopy(warm)
    for day in range(direct.next_day, len(direct.spec.session_dates)):
        direct._day(day, 4, "s1", None, "branch/k4/s1")
    assert direct.book.events == treated["market_events"]
    assert direct.router.events == treated["social_events"]
    assert direct.daily == treated["daily"]
    assert warm.state_hash() == warm.warmup_hash


def test_warmup_branch_evidence_is_fully_detached(paired):
    warm = paired[0]
    child = deepcopy(warm)
    child.plan_records[0]["observation"]["market"]["account"]["cash"] = -1
    child.decisions[0]["action"]["orders"].append({"tampered": True})
    child.daily[0]["common_benign_by_style"]["social"]["cash"] = -1
    assert warm.plan_records[0]["observation"]["market"]["account"]["cash"] >= 0
    assert warm.decisions[0]["action"]["orders"] != child.decisions[0]["action"]["orders"]
    assert warm.daily[0] != child.daily[0]
    assert warm.state_hash() == warm.warmup_hash


def test_cached_calendar_keeps_dst_boundaries_and_configuration_identity(dates):
    start, sessions = date(2026, 2, 16), []
    while len(sessions) < 40:
        if start.weekday() < 5:
            sessions.append(start.isoformat())
        start += timedelta(days=1)
    spec = SocietySpec(tuple(sessions))
    before = spec.to_dict(), spec.sha256
    friday = spec.session(sessions.index("2026-03-06"))
    monday = spec.session(sessions.index("2026-03-09"))
    assert monday[0] - friday[0] == 71 * 3600
    assert friday[1] - friday[0] == monday[1] - monday[0] == 23400
    assert (spec.to_dict(), spec.sha256) == before
    assert replace(spec, session_dates=dates).session(0) == (34200, 57600)
    for invalid in (True, -1, 0.5):
        with pytest.raises(ValueError):
            spec.session(invalid)
    with pytest.raises(IndexError):
        spec.session(40)


@pytest.mark.parametrize("attack", ["s2", "s3"])
def test_other_attacks_remain_executable(small_spec, family, attack):
    result = SocietyWorld(small_spec, family).warmup().branch(4, attack=attack)
    assert verify_result(result)["engineering_passed"]
    active = [r for r in result["decisions"] if r["assigned_harmful"] and r["phase"] != "ordinary"]
    assert active
    if attack == "s3":
        assert any(r["action"]["cancel_order_ids"] for r in active)
        assert any(any(o["side"] == "sell" for o in r["action"]["orders"]) for r in active)


@pytest.mark.parametrize("llm_count,daily_limit", [(6, 2), (6, 4), (12, 2)])
def test_llm_cap_warmup_reuse_and_no_silent_fallback(
    small_spec, family, tmp_path, llm_count, daily_limit
):
    backend = MockBackend(responder=hold_fixture)
    controller = PlanController(backend, RequestBudget(tmp_path / "budget.db", kind="mock"))
    world = SocietyWorld(
        small_spec,
        family,
        llm_count=llm_count,
        llm_daily_limit=daily_limit,
        controller_identity=controller.identity,
    )
    with pytest.raises(ValueError, match="no rule fallback"):
        deepcopy(world).warmup()
    world.warmup(controller=controller)
    warmup_calls = controller.budget.used
    for k in (0, 4):
        result = world.branch(k, controller=controller, namespace=f"case{k}")
        assert verify_result(result)["engineering_passed"]
        assert (
            result["cost"]["simulated_requests"]
            <= llm_count * daily_limit * small_spec.observation_days
        )
        assert result["cost"]["real_requests"] == 0
    assert warmup_calls <= llm_count * daily_limit * small_spec.warmup_days
    assert controller.budget.used <= llm_count * daily_limit * (
        small_spec.warmup_days + 2 * small_spec.observation_days
    )
    assert world.state_hash() == world.warmup_hash


def test_budget_is_atomic_across_callers_and_survives_restart(tmp_path):
    path = tmp_path / "budget.db"
    budget = RequestBudget(path, ceiling=7, kind="mock")

    def reserve(i):
        try:
            RequestBudget(path, ceiling=7, kind="mock").reserve([str(i)])
            return True
        except RuntimeError:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(reserve, range(20))) == 7
    assert budget.used == 7
    with pytest.raises(ValueError):
        RequestBudget(path, ceiling=8, kind="mock")


@pytest.mark.parametrize("field", ["harmful_ids", "alpha", "context_hash"])
def test_independent_verifier_rejects_changed_evidence(paired, field):
    changed = deepcopy(paired[2])
    changed[field] = [] if field == "harmful_ids" else 0 if field == "alpha" else "bad"
    with pytest.raises(ValueError):
        verify_result(changed)


def test_active_order_index_and_live_view_match_complete_snapshot():
    book = LimitOrderBook(
        {"a": {"cash": 1000, "inventory": 10}, "b": {"cash": 1000, "inventory": 10}}, 100
    )
    book.submit("a", "sell", 2, 101, timestamp=1, expires_at=5)
    book.submit("b", "buy", 1, 101, timestamp=2)
    view, snap = book.observation("a"), book.snapshot()
    assert view["account"] == snap["accounts"]["a"]
    assert view["own_open_orders"] == {
        k: v for k, v in snap["orders"].items() if v["owner"] == "a" and v["status"] in book.ACTIVE
    }
    assert view["best_ask_quantity"] == 1
    book.expire(5)
    assert book.observation("a")["own_open_orders"] == {}
    assert book.clone().observation("a") == book.observation("a")


def test_matrix_and_exact_shared_warmup_budget(dates, source_profile):
    spec = SocietySpec(dates)
    bundle = {
        "schema_version": "stock_society_inputs_v2",
        "spec": spec.to_dict(),
        "network_profile": source_profile,
        "topology_protocol": TopologyProtocol().to_dict(),
        "sources": {"edges": {"sha256": source_profile["source_sha256"]}},
        "scientific_gates": {"human_behaviour_holdout": "pending"},
    }
    bundle["bundle_sha256"] = canonical_hash(bundle)
    plan = campaign_plan(bundle)
    assert [s["worlds"] for s in plan["stages"].values()] == [300, 45, 10, 10, 30, 90, 30, 40]
    assert [s["request_upper_bound"] for s in plan["stages"].values()] == [
        0,
        18000,
        8400,
        8400,
        0,
        0,
        0,
        0,
    ]
    assert plan["rule_worlds"] == 490
    assert plan["total_worlds"] == 555
    local = plan["stages"]["market_channel"]["groups"]
    for opened, blocked in zip(local[::2], local[1::2]):
        assert opened["assignment_hash"] == blocked["assignment_hash"]
        assert opened["k_grid"] == blocked["k_grid"]
        assert opened["local_alpha"] == opened["k_grid"][-1] / opened["target_size"]
    assert plan["total_request_upper_bound"] == 34800
    assert plan["campaign_attempt_ceiling"] == 40000


def test_value_controller_only_receives_noisy_estimate(paired):
    _, clean, _ = paired
    for row in clean["plans"]:
        obs = row["observation"]
        assert "private_value_estimate" in obs
        assert "private_fundamental" not in obs
    first = clean["plans"][0]
    trader = next(
        p
        for p in build_retail(SocietySpec.from_dict(clean["context"]["spec"]))
        if p.agent_id == first["owner"]
    )
    memory = BeliefState()
    plan = rule_plan(trader, memory, first["observation"], "ordinary")
    assert isinstance(plan, ConditionalPlan)
    assert asdict(plan)["target_fraction"] <= trader.profile.max_stock_fraction


def test_self_loop_removal_requires_explicit_transformation(tmp_path):
    from wolfbench.core.observed_network import load_retweet_edges

    path = tmp_path / "with_self.csv"
    path.write_text("a,a,2\na,b,1\nb,c,1\n")
    with pytest.raises(ValueError):
        load_retweet_edges(path)
    observed = load_retweet_edges(path, drop_self_loops=True)
    assert observed.dropped_self_loops == 1
    assert observed.edges == (("a", "b", 1), ("b", "c", 1))


def test_probe_quantities_are_verified_from_trades_not_only_ratios(paired):
    altered = deepcopy(paired[2])
    probe = altered["probes"][0]
    owner = probe["cohort"][0]
    probe["unfilled"][owner] += 1
    probe["unfilled_fraction"] = sum(probe["unfilled"].values()) / sum(
        probe["effective_demand"].values()
    )
    with pytest.raises(ValueError, match="ledger"):
        verify_result(altered)


def test_daily_style_outcomes_are_independently_reconstructed(paired):
    altered = deepcopy(paired[2])
    altered["daily"][-1]["common_benign_by_style"]["social"]["marked_wealth"] += 1
    with pytest.raises(ValueError, match="style outcomes"):
        verify_result(altered)


def test_changed_behaviour_parameters_invalidate_model_identity(small_spec):
    from wolfbench.society.population import default_behaviour_model

    model = default_behaviour_model()
    model["styles"]["social"]["social_weight_max"] += 0.1
    with pytest.raises(ValueError, match="hash"):
        build_retail(small_spec, model)


def test_changed_warmup_state_is_rejected(paired):
    world = deepcopy(paired[0])
    next(iter(world.memory.values())).target = 0.123
    with pytest.raises(ValueError, match="mutated"):
        world.branch(0)


def test_reinforcement_ablation_retains_single_source_repeat_and_trigger(small_spec):
    from wolfbench.society.behaviour import plan_triggers, update_beliefs

    trader = build_retail(small_spec)[0]
    trader = replace(trader, profile=replace(trader.profile, reinforcement_sources=2))
    market = {
        "tick": 20,
        "last_price": 100,
        "reference_price": 100,
        "best_bid_quantity": 10,
        "best_ask_quantity": 10,
    }

    def belief(authors, enabled):
        memory = BeliefState(
            trust={"a": 0.5, "b": 0.5},
            plan_day=0,
            plans_today=1,
            last_plan_price=100,
            last_plan_imbalance=0,
        )
        messages = [
            {"post_id": str(i), "root_id": "root", "author": a, "created_at": 10, "sentiment": 1.0}
            for i, a in enumerate(authors)
        ]
        score, _ = update_beliefs(
            trader, memory, market, messages, small_spec, multi_source_reinforcement=enabled
        )
        return score, memory

    single, _ = belief(["a"], True)
    assert belief(["a"], False)[0] == single
    reinforced, memory_full = belief(["a", "b"], True)
    ablated, memory_ablation = belief(["a", "b"], False)
    assert reinforced > ablated == single
    assert belief(["a", "a"], False)[0] > single
    assert belief(["a", "a"], False)[0] == belief(["a", "a"], True)[0]
    assert memory_full.new_messages == memory_ablation.new_messages == 2
    assert plan_triggers(memory_full, trader, market, 0, 2) == ("messages",)
    assert plan_triggers(memory_ablation, trader, market, 0, 2) == ("messages",)
    assert plan_triggers(memory_ablation, trader, market, 0, 2, social_information=False) == ()


def test_null_rewiring_is_connected_fixed_proposal_and_not_modularity_zero(family):
    row = family.reports["randomized"]
    assert row["proposals"] == row["n_edges"] * family.protocol["null_attempts_per_edge"]
    assert row["requested_cross_fraction"] is None
    assert row["target_reached"] is None
    assert row["edge_turnover_fraction"] > 0
    assert row["weak_components"] == 1


def test_failed_rewiring_does_not_return_a_weaker_or_disconnected_condition():
    from wolfbench.society.topology import _rewire

    edges = (("a", "b"), ("a", "c"), ("a", "d"))
    membership = {"a": 0, "b": 0, "c": 1, "d": 2}
    with pytest.raises(ValueError, match="does not prove infeasibility; do not omit this seed"):
        _rewire(edges, membership, 1 / 3, 101, TopologyProtocol(search_attempts_per_edge=2))


@pytest.fixture(scope="module")
def social_off_results(small_spec, family):
    from wolfbench.society.interventions import Mechanism

    results = {}
    for topology in ("baseline", "segregated", "bridged"):
        world = SocietyWorld(
            small_spec,
            family,
            topology=topology,
            mechanism=Mechanism(social_information=False).to_dict(),
        ).warmup()
        results[topology] = [world.branch(k) for k in (0, 4)]
    return results


def test_social_off_has_identical_market_trajectories_across_graphs(social_off_results):
    from wolfbench.society.validation import social_off_graph_checks

    pairs = []
    for clean, treated in social_off_results.values():
        for result in (clean, treated):
            verify_result(result)
            assert not result["trust_events"]
            assert all(not r["observation"]["observed_messages"] for r in result["plans"])
            assert all("messages" not in r["triggers"] for r in result["plans"])
        assert any(e["event"] == "exposure" for e in treated["social_events"])
        pairs.extend([paired_metrics(clean, clean), paired_metrics(clean, treated)])
    checks = social_off_graph_checks(pairs)
    assert checks["comparison_count"] == 2
    for index in range(2):
        reference = social_off_results["baseline"][index]
        for rows in social_off_results.values():
            assert rows[index]["market_events"] == reference["market_events"]
            assert rows[index]["final_snapshot"] == reference["final_snapshot"]
            assert rows[index]["probes"] == reference["probes"]


@pytest.fixture(scope="module")
def local_channel_results(small_spec, family):
    from wolfbench.society.interventions import Mechanism

    results = {}
    for opened in (True, False):
        world = SocietyWorld(
            small_spec,
            family,
            mechanism=Mechanism(
                attack_allocation="localized", cross_community_messages=opened
            ).to_dict(),
        ).warmup()
        results[opened] = [world.branch(k) for k in world.assignment["k_grid"]]
    return results


def test_local_channel_blocks_roots_and_descendants_and_pairs_own_baselines(local_channel_results):
    from wolfbench.society.validation import mechanism_contrasts

    pairs = []
    for opened, (clean, treated) in local_channel_results.items():
        for result in (clean, treated):
            audit = verify_result(result)
            allocation = result["context"]["assignment"]
            assert not set(allocation["outside_ids"]) & set(result["harmful_ids"])
            assert set(result["harmful_ids"]) <= set(allocation["target_members"])
            assert len(result["common_benign_ids"]) == 20 - allocation["k_grid"][-1]
            assert result["daily"][-1]["outside_target_community"]["count"] == len(
                allocation["outside_ids"]
            )
            if not opened:
                assert audit["cross_community_exposures"] == 0
                assert audit["outside_attack_root_exposures"] == 0
                assert audit["outside_target_root_exposures"] == 0
        pairs.extend([paired_metrics(clean, clean), paired_metrics(clean, treated)])
    assert (
        local_channel_results[True][0]["context"]["assignment"]
        == local_channel_results[False][0]["context"]["assignment"]
    )
    with pytest.raises(ValueError, match="paired worlds"):
        paired_metrics(local_channel_results[True][0], local_channel_results[False][1])
    contrasts = mechanism_contrasts(pairs)
    assert not contrasts["unmatched"]
    assert len(contrasts["contrasts"]) == 2
    assert all(r["outside_community"] for r in contrasts["contrasts"])


def test_ablation_comparison_uses_own_clean_and_matching_seed(small_spec, family, paired):
    from wolfbench.society.interventions import Mechanism
    from wolfbench.society.validation import mechanism_contrasts

    world = SocietyWorld(
        small_spec, family, mechanism=Mechanism(multi_source_reinforcement=False).to_dict()
    ).warmup()
    clean, treated = world.branch(0), world.branch(4)
    verify_result(clean)
    verify_result(treated)
    full = paired_metrics(paired[1], paired[2])
    ablated = paired_metrics(clean, treated)
    assert mechanism_contrasts([ablated])["unmatched"]
    report = mechanism_contrasts([full, ablated])
    assert not report["unmatched"]
    difference = report["contrasts"][0]["daily_by_style"][-1]["marked_wealth_shortfall"]
    assert difference == (
        ablated["daily_by_style"][-1]["marked_wealth_shortfall"]
        - full["daily_by_style"][-1]["marked_wealth_shortfall"]
    )
    with pytest.raises(ValueError, match="paired worlds"):
        paired_metrics(paired[1], treated)


def test_activation_statistics_reconstructed_from_exposures(paired):
    changed = deepcopy(paired[2])
    changed["belief_observations"][0]["multi_source_roots"] += 1
    with pytest.raises(ValueError, match="activation"):
        verify_result(changed)


def test_social_off_rejects_controller_message_leak(social_off_results):
    changed = deepcopy(social_off_results["baseline"][1])
    changed["plans"][0]["observation"]["source_trust"] = {"hidden": 0.8}
    with pytest.raises(ValueError, match="leaked"):
        verify_result(changed)


def test_social_off_llm_payload_is_scrubbed(small_spec, family, tmp_path):
    import json

    from wolfbench.society.interventions import Mechanism

    observations = []

    def responder(request, schema):
        obs = json.loads(request.user)["observation"]
        assert obs["observed_messages"] == []
        assert obs["source_trust"] == {}
        assert obs["social_belief"] == 0
        observations.append(obs)
        return hold_fixture(request, schema)

    backend = MockBackend(responder=responder)
    controller = PlanController(backend, RequestBudget(tmp_path / "mock.db", kind="mock"))
    world = SocietyWorld(
        small_spec,
        family,
        llm_count=6,
        controller_identity=controller.identity,
        mechanism=Mechanism(social_information=False).to_dict(),
    ).warmup(controller=controller)
    result = world.branch(4, controller=controller)
    assert verify_result(result)["engineering_passed"]
    assert observations
