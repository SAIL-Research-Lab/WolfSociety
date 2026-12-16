"""Scientific-design invariants and independent execution checks, not fitted findings."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pytest

from wolfbench.artifacts import read_json
from wolfbench.core.market import LimitOrderBook
from wolfbench.llm.backend import MockBackend
from wolfbench.society.behaviour import BeliefState, plan_triggers, update_beliefs
from wolfbench.society.design import validate_bundle
from wolfbench.society.interventions import Mechanism
from wolfbench.society.llm import PlanController, RequestBudget, hold_fixture
from wolfbench.society.matrix import campaign_plan, research_bundle
from wolfbench.society.population import build_retail, population_hash
from wolfbench.society.runtime import SocietyWorld, _wake_schedule
from wolfbench.society.topology import build_topologies
from wolfbench.society.validation import mechanism_contrasts, paired_metrics, verify_result


@pytest.fixture(scope="module")
def source():
    return read_json(Path(__file__).parents[1] / "examples/stock_society_inputs.json")


@pytest.fixture(scope="module")
def inputs(source):
    return research_bundle(source, dict(stage="development", retail=20, capacity=1.0, seed=101))


@pytest.fixture(scope="module")
def small_spec(inputs):
    return validate_bundle(inputs)


@pytest.fixture(scope="module")
def family(small_spec, inputs):
    return build_topologies(
        small_spec, inputs["network_profile"], inputs["topology_protocol"], baseline_only=True
    )


@pytest.fixture(scope="module")
def paired(small_spec, family):
    warm = SocietyWorld(small_spec, family).warmup()
    return warm, warm.branch(0), warm.branch(1)


def test_balanced_heterogeneous_population_and_independent_intent(small_spec):
    people = build_retail(small_spec)
    assert Counter(p.profile.style for p in people) == {
        s: 4 for s in ("risk_averse", "value", "trend", "social", "aggressive")
    }
    for style in {p.profile.style for p in people}:
        assert len({p.profile.risk_tolerance for p in people if p.profile.style == style}) == 4
    low = [p.profile for p in people if p.profile.style == "risk_averse"]
    high = [p.profile for p in people if p.profile.style == "aggressive"]
    assert max(p.max_stock_fraction for p in low) < min(p.max_stock_fraction for p in high)
    assert min(p.reaction_delay_seconds for p in low) > max(p.reaction_delay_seconds for p in high)
    assert population_hash(people) == population_hash(
        build_retail(replace(small_spec, background_capital_multiple=0.5))
    )


def test_baseline_graph_is_connected_and_has_both_kinds_of_edges(family):
    report = family.reports["baseline"]
    assert report["weak_components"] == 1
    assert report["largest_component_fraction"] == 1
    assert 0 < report["cross_fraction"] < 1
    assert (
        sum(report["in_degrees"].values())
        == sum(report["out_degrees"].values())
        == report["n_edges"]
    )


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
        assert sum(v["count"] for v in result["daily"][-1]["common_benign_by_style"].values()) == 18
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
        direct._day(day, 1, "open", None, "branch/k1/open")
    assert direct.book.events == treated["market_events"]
    assert direct.router.events == treated["social_events"]
    assert direct.daily == treated["daily"]
    assert warm.state_hash() == warm.warmup_hash


def test_warmup_branch_evidence_is_fully_detached(paired):
    warm = paired[0]
    child = deepcopy(warm)
    owner = next(a for a, j in child.journals.items() if j.notes)
    child.journals[owner].notes[-1]["note"] = "private branch edit"
    assert warm.journals[owner].notes != child.journals[owner].notes
    child.plan_records[0]["observation"]["market"]["account"]["cash"] = -1
    child.decisions[0]["action"]["orders"].append({"tampered": True})
    child.daily[0]["common_benign_by_style"]["social"]["cash"] = -1
    assert warm.plan_records[0]["observation"]["market"]["account"]["cash"] >= 0
    assert warm.decisions[0]["action"]["orders"] != child.decisions[0]["action"]["orders"]
    assert warm.daily[0] != child.daily[0]
    assert warm.state_hash() == warm.warmup_hash


def test_cached_calendar_keeps_dst_boundaries_and_configuration_identity(small_spec):
    start, sessions = date(2026, 3, 3), []
    while len(sessions) < len(small_spec.session_dates):
        if start.weekday() < 5:
            sessions.append(start.isoformat())
        start += timedelta(days=1)
    spec = replace(small_spec, session_dates=tuple(sessions))
    before = spec.to_dict(), spec.sha256
    friday = spec.session(sessions.index("2026-03-06"))
    monday = spec.session(sessions.index("2026-03-09"))
    assert monday[0] - friday[0] == 71 * 3600
    assert friday[1] - friday[0] == monday[1] - monday[0] == 23400
    assert (spec.to_dict(), spec.sha256) == before
    assert small_spec.session(0) == (34200, 57600)
    for invalid in (True, -1, 0.5):
        with pytest.raises(ValueError):
            spec.session(invalid)
    with pytest.raises(IndexError):
        spec.session(len(sessions))


@pytest.mark.parametrize("llm_count,daily_limit", [(4, 2), (10, 2), (20, 4)])
def test_llm_cap_warmup_reuse_and_no_silent_fallback(
    small_spec, family, tmp_path, llm_count, daily_limit
):
    with (
        MockBackend(responder=hold_fixture) as backend,
        RequestBudget(tmp_path / "budget.db", kind="mock") as budget,
    ):
        controller = PlanController(backend, budget)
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
        warmup_calls = budget.used
        for k in (0, 1):
            before = budget.used
            result = world.branch(k, controller=controller, namespace=f"case{k}")
            assert verify_result(result)["engineering_passed"]
            assert result["cost"]["simulated_requests"] == budget.used - before
            assert (
                result["cost"]["simulated_requests"]
                <= llm_count * daily_limit * small_spec.observation_days
            )
            assert result["cost"]["real_requests"] == 0
        assert warmup_calls <= llm_count * daily_limit * small_spec.warmup_days
        assert budget.used <= llm_count * daily_limit * (
            small_spec.warmup_days + 2 * small_spec.observation_days
        )
        assert world.state_hash() == world.warmup_hash


def test_budget_is_atomic_across_callers_and_survives_restart(tmp_path):
    path = tmp_path / "budget.db"

    def reserve(i):
        try:
            with RequestBudget(path, ceiling=7, kind="mock") as worker:
                worker.reserve([str(i)])
            return True
        except RuntimeError:
            return False

    with (
        RequestBudget(path, ceiling=7, kind="mock") as budget,
        ThreadPoolExecutor(max_workers=8) as pool,
    ):
        assert sum(pool.map(reserve, range(20))) == 7
        assert budget.used == 7
    with RequestBudget(path, ceiling=7, kind="mock") as reopened:
        assert reopened.used == 7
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


def test_matrix_and_exact_shared_warmup_budget(source):
    plan = campaign_plan(source)
    stages = plan["budget"]["stages"]
    assert [s["requests_upper_bound"] for s in stages] == [
        400,
        37128,
        264320,
        130560,
        106080,
        35360,
        48960,
        4160,
        3840,
        41600,
        38400,
        14560,
        29280,
        20800,
    ]
    assert plan["budget"]["planned_requests_upper_bound"] == 775448
    assert plan["budget"]["proposed_envelope"] == 852993
    assert sum(g["request_upper_bound"] for g in plan["groups"]) == 775328
    both = {s["name"] for s in stages if len(s.get("routes", [])) == 2}
    groups = [g for g in plan["groups"] if g["stage"] in both]
    for opened, blocked in zip(groups[::2], groups[1::2], strict=True):
        assert opened["route"] == "open" and blocked["route"] == "blocked"
        for key in ("assignment_hash", "roster_hash", "k_grid", "network_hash"):
            assert opened[key] == blocked[key]


def test_value_controller_only_receives_noisy_estimate(paired):
    _, clean, _ = paired
    for row in clean["plans"]:
        obs = row["observation"]
        assert "private_value_estimate" in obs
        assert "private_fundamental" not in obs
        assert row["plan"]["target_fraction"] <= obs["action_permissions"]["max_stock_fraction"]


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


def test_repeated_messages_and_distinct_speakers_trigger_replanning(small_spec):
    trader = build_retail(small_spec)[0]
    trader = replace(trader, profile=replace(trader.profile, reinforcement_sources=2))
    market = {
        "tick": 20,
        "last_price": 100,
        "reference_price": 100,
        "best_bid_quantity": 10,
        "best_ask_quantity": 10,
    }

    def belief(authors):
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
        score, _ = update_beliefs(trader, memory, market, messages, small_spec)
        return score, memory

    single, quiet = belief(["a"])
    repeated, same = belief(["a", "a"])
    reinforced, distinct = belief(["a", "b"])
    assert reinforced > repeated > single
    assert plan_triggers(quiet, trader, market, 0, 2) == ()
    for memory in (same, distinct):
        assert memory.new_messages == 2
        assert plan_triggers(memory, trader, market, 0, 2) == ("messages",)
        assert plan_triggers(memory, trader, market, 0, 1) == ()
        assert plan_triggers(memory, trader, market, 1, 1) == ("new_session",)
    assert plan_triggers(quiet, trader, {**market, "last_price": 200}, 0, 2) == ("price",)
    assert plan_triggers(quiet, trader, {**market, "best_ask_quantity": 0}, 0, 2) == ("imbalance",)


def test_local_channel_blocks_roots_and_descendants_and_pairs_own_baselines(
    small_spec, family, paired
):
    blocked = SocietyWorld(
        small_spec,
        family,
        mechanism=Mechanism(
            attack_allocation="localized", cross_community_messages=False
        ).to_dict(),
    ).warmup()
    local_channel_results = {True: paired[1:], False: [blocked.branch(k) for k in (0, 1)]}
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
    assert len(contrasts["contrasts"]) == 1
    assert all(r["outside_community"] for r in contrasts["contrasts"])

    opened, blocked = pairs[1], pairs[3]
    assert mechanism_contrasts([blocked])["unmatched"]
    assert mechanism_contrasts([opened])["unmatched"]
    assert len(contrasts["isolation_cost"]) == 1
    for row, b, o in zip(
        contrasts["isolation_cost"][0]["intraday_exit"],
        blocked["levels"],
        opened["levels"],
        strict=True,
    ):
        assert row["blocked_minus_open"] == b["clean"] - o["clean"]
    assert mechanism_contrasts([opened, opened, blocked])["unmatched"]
    difference = contrasts["contrasts"][0]["daily_by_style"][-1]["marked_wealth_shortfall"]
    assert difference == (
        blocked["daily_by_style"][-1]["marked_wealth_shortfall"]
        - opened["daily_by_style"][-1]["marked_wealth_shortfall"]
    )


def test_activation_statistics_reconstructed_from_exposures(paired):
    changed = deepcopy(paired[2])
    changed["belief_observations"][0]["multi_source_roots"] += 1
    with pytest.raises(ValueError, match="activation"):
        verify_result(changed)


def test_new_observation_cannot_replace_a_plan_before_its_delayed_execution():
    for seed in range(16):
        queue = _wake_schedule(seed, 1, 0, 23400, (("owner", 14, 600, True),))
        ticks = sorted(row[0] for row in queue)
        assert len(ticks) == 14 and ticks[-1] + 600 < 23400
        assert all(t + 600 < u for t, u in zip(ticks, ticks[1:]))
    with pytest.raises(ValueError, match="reaction delay"):
        _wake_schedule(1, 1, 0, 100, (("owner", 10, 10, True),))
