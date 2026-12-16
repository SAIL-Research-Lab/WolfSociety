"""State-fork, bounded-resource and raw-evidence tests; never real inference."""

import json
from copy import deepcopy
from dataclasses import replace
from datetime import date, timedelta
from types import SimpleNamespace

import pytest

from wolfbench.artifacts import canonical_hash
from wolfbench.core.market import LimitOrderBook
from wolfbench.llm.backend import MockBackend
from wolfbench.society.llm import PlanController, RequestBudget, hold_fixture
from wolfbench.society.market import background_diagnostic, initial_accounts
from wolfbench.society.policy import (
    NOTICE_NAMES,
    POLICY_NAMES,
    _bid_diagnostics,
    apply_support,
    capture_checkpoint,
    support_tick,
    verify_policy_result,
)
from wolfbench.society.research_measurement import verify_quote_records
from wolfbench.society.runtime import SocietyWorld
from wolfbench.society.spec import SocietySpec
from wolfbench.society.topology import TopologyProtocol, build_topologies, fit_network_profile
from wolfbench.society.validation import verify_result


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    folder = tmp_path_factory.mktemp("policy")
    source = folder / "edges.csv"
    source.write_text("".join(f"{i},{(i + j) % 100},1\n" for i in range(100) for j in (1, 3, 7)))
    dates, day = [], date(2026, 1, 5)
    while len(dates) < 7:
        if day.weekday() < 5:
            dates.append(day.isoformat())
        day += timedelta(days=1)
    spec = SocietySpec(
        tuple(dates),
        n_retail=20,
        n_background=2,
        warmup_days=1,
        observation_days=6,
        k_grid=(0, 1, 2),
        attack_promote_day=1,
        attack_exit_day=2,
        attack_stop_day=4,
        probe_days=(3, 6),
        background_activations_per_day=4,
    )
    family = build_topologies(
        spec,
        fit_network_profile(source),
        protocol=TopologyProtocol(equal_communities=True).to_dict(),
        baseline_only=True,
    )
    return spec, family


def world(setup, *, bridge=False, **kwargs):
    spec, family = setup
    mechanism = {"attack_allocation": "localized", "cross_community_messages": False}
    if bridge:
        mechanism.update(bridge_access=True, source_channel="messages_only")
    return SocietyWorld(
        spec,
        family,
        mechanism=mechanism,
        **kwargs,
    )


@pytest.fixture(scope="module")
def paths(setup):
    warm = world(setup).warmup()
    before = capture_checkpoint(warm)
    results = dict(warm.policy_branches(1))
    assert capture_checkpoint(warm) == before
    return warm, results


def test_policy_continue_matches_old_branch_and_all_results_replay(paths):
    warm, results = paths
    direct = warm.branch(1)
    assert tuple(results) == POLICY_NAMES
    for key in ("market_events", "social_events", "plans", "decisions", "daily", "probes", "cost"):
        assert results["continue"][key] == direct[key]
    for result in results.values():
        assert verify_result(result)["engineering_passed"]
        assert verify_policy_result(result)["checkpoint_prefix_checked"]
    assert len({r["policy"]["checkpoint"]["hash"] for r in results.values()}) == 1


def test_full_state_fork_is_detached_and_preserves_causal_prefix(paths):
    _, results = paths
    left, right = results["stop"], results["stop_correct"]
    cp = left["policy"]["checkpoint"]
    assert cp["state"]["router"]["posts"]
    assert cp["state"]["memory"] and cp["state"]["plans"]
    for key, count in cp["prefix_counts"].items():
        assert left[key][:count] == right[key][:count]
    saved = canonical_hash(right)
    clone = deepcopy(left)
    clone["policy"]["checkpoint"]["state"]["memory"].clear()
    clone["plans"][0]["observation"]["market"]["account"]["cash"] = -1
    assert canonical_hash(right) == saved


def test_support_uses_existing_cash_and_audits_spending(paths):
    _, results = paths
    result = results["stop_support"]
    assert set(result["final_snapshot"]["accounts"]) == set(result["initial_accounts"])
    assert result["final_snapshot"]["totals"]["cash"] == sum(
        a["cash"] for a in result["initial_accounts"].values()
    )
    assert result["policy_cost"]["injected_cash"] == 0
    assert any(e["quantity"] for e in result["policy_events"] if e["event"] == "support_bid")
    for owner, committed in result["policy_cost"]["support_committed_notional"].items():
        assert committed <= result["policy"]["support_caps"][owner]
    changed = deepcopy(result)
    bid = next(e for e in changed["policy_events"] if e["event"] == "support_bid")
    bid["quantity"] += 1
    with pytest.raises(ValueError, match="support request"):
        verify_policy_result(changed)


def test_support_survives_regular_requotes_and_preserves_self_trade_protection(setup):
    spec = replace(setup[0], order_lifetime_seconds=120)
    initial = initial_accounts(spec)
    book = LimitOrderBook(initial, spec.initial_price)
    owner = "b000000"
    world = SimpleNamespace(
        book=book,
        spec=spec,
        policy={"support_price": 10000, "support_caps": {owner: 600000}},
        policy_committed={owner: 0},
        support_order_ids=set(),
        policy_events=[],
    )
    close = spec.session(4)[1]
    tick = support_tick(close)
    assert tick == close - 3600
    book.expire(tick)
    apply_support(world, 4, tick, close)
    oid = world.policy_events[0]["order_id"]
    assert book.get_order(oid)["expires_at"] == close
    # A regular quote can coexist, be cancelled, and release only its own cash.
    records = []
    for sequence in (0, 2):
        book.expire(tick + sequence + 1)
        row = background_diagnostic(
            book,
            owner,
            spec,
            tick=book.clock,
            sequence=sequence,
            close=close,
            volatility=0,
            protected_ids=world.support_order_ids,
        )
        assert row["protected_order_ids"] == [oid]
        records.append(row)
    assert [row["reason"] for row in records] == ["quote", "cancel_existing"]
    assert book.get_order(oid)["remaining"] == 30
    assert book.accounts[owner]["reserved_cash"] == 300000
    verify_quote_records(records, book.events, initial=initial)
    # Same-second execution counts, later fills cannot leak into the snapshot.
    cutoff = close - 1800
    book.submit("p000000", "sell", 9, 10000, timestamp=cutoff)
    book.submit("p000000", "sell", 12, 10000, timestamp=cutoff + 1)
    book.expire(close)

    close = spec.session(5)[1]
    tick = support_tick(close)
    ask = book.submit(owner, "sell", 1, 10000, timestamp=tick - 1, expires_at=close)
    book.expire(tick)
    apply_support(world, 5, tick, close)
    assert book.get_order(ask["order_id"])["remaining"] == 1
    assert book.accounts[owner]["reserved_cash"] == 0
    book.expire(close)
    close = spec.session(6)[1]
    book.expire(support_tick(close))
    apply_support(world, 6, book.clock, close)
    assert world.policy_events[-1]["quantity"] == 0
    assert world.policy_committed[owner] == 600000
    book.expire(close)
    book.assert_invariants()
    day4, day5, day6 = _bid_diagnostics(spec, book.events, world.support_order_ids)
    assert day4["ordinary_cancelled_quantity"] == day4["ordinary_submitted_quantity"] > 0
    assert day4["support_executed_by_cutoff_quantity"] == 9
    assert day4["support_live_quantity"] == day4["support_executable_quantity"] == 21
    assert day4["support_executed_quantity"] == 21
    assert day4["support_expired_quantity"] == 9
    assert day4["support_cancelled_quantity"] == 0
    assert day5["support_cancelled_quantity"] == 30
    assert day6["support_submitted_quantity"] == 0


def test_policy_diagnostics_reconcile_against_independent_intraday_book(paths):
    for arm in paths[1].values():
        rows = arm["policy_cost"]["bid_diagnostics"]
        assert [row["day"] for row in rows] == [4, 5, 6]
        for row in rows:
            for kind in ("ordinary", "support"):
                assert row[f"{kind}_submitted_quantity"] == sum(
                    row[f"{kind}_{field}_quantity"]
                    for field in ("executed", "expired", "cancelled")
                )
                assert row[f"{kind}_executable_quantity"] <= row[f"{kind}_live_quantity"]
                assert (
                    row[f"{kind}_executed_by_cutoff_quantity"] <= row[f"{kind}_executed_quantity"]
                )
        actual = arm["daily"][6]["intraday"]["features"]
        assert actual["minimum_sell_price"] == rows[-1]["minimum_sell_price"]
        assert actual["background_bid_quantity"] == (
            rows[-1]["ordinary_executable_quantity"] + rows[-1]["support_executable_quantity"]
        )


@pytest.mark.parametrize("field", ["support_schedule", "support_scope", "diagnostics", "protected"])
def test_support_lifetime_and_diagnostics_reject_tampering(paths, field):
    result = deepcopy(paths[1]["stop_support"])
    if field == "diagnostics":
        result["policy_cost"]["bid_diagnostics"][0]["support_live_quantity"] += 1
    elif field == "protected":
        result["background_quote_records"][-1]["protected_order_ids"] = ["forged"]
    else:
        result["policy"][field] = "legacy"
    with pytest.raises(ValueError, match="support|policy spending"):
        verify_policy_result(result)


@pytest.mark.parametrize("tamper", ["prefix", "signal", "delivery", "budget", "cap"])
def test_policy_audit_rejects_tampering(paths, tamper):
    result = deepcopy(paths[1]["stop_correct_support"])
    if tamper == "prefix":
        result["daily"][0]["close"] += 1
    elif tamper == "signal":
        result["policy"]["signals"][0]["reference_value"] += 1
    elif tamper == "delivery":
        row = next(p for p in result["plans"] if p["day"] >= 4)
        row["observation"].pop("policy_signals")
    elif tamper == "budget":
        result["incremental_cost"]["logical_requests"] += 1
    else:
        owner = next(iter(result["policy"]["support_caps"]))
        result["policy"]["support_caps"][owner] += 1
    with pytest.raises(ValueError):
        verify_policy_result(result)


@pytest.mark.parametrize("k", [0, 1])
@pytest.mark.parametrize(
    "names, bridge", [(POLICY_NAMES, False), (NOTICE_NAMES, False), (POLICY_NAMES, True)]
)
def test_mock_namespace_prefix_charged_once_and_stop_preserves_old_posts(
    setup, tmp_path, k, names, bridge
):
    requests = []

    def responder(request, schema):
        requests.append(request.request_id)
        plan = hold_fixture(request, schema)
        plan.update(
            social_action="original", text="Mock existing market discussion.", sentiment=0.1
        )
        assert isinstance(json.loads(request.user)["observation"], dict)
        return plan

    protocol = {"mode": "autonomous", "strategy_guidance": "open"}
    with (
        MockBackend(responder=responder) as backend,
        RequestBudget(tmp_path / "mock.sqlite", kind="mock") as budget,
    ):
        controller = PlanController(backend, budget, decision_protocol=protocol)
        warm = world(
            setup,
            bridge=bridge,
            llm_count=20,
            controller_identity=controller.identity,
            decision_protocol=protocol,
        ).warmup(controller=controller)
        warm_cost = budget.used
        results = dict(
            warm.policy_branches(k, controller=controller, namespace="test-policy", names=names)
        )
        assert tuple(results) == names
        assert len({r["policy"]["checkpoint"]["hash"] for r in results.values()}) == 1
        assert budget.used - warm_cost == sum(
            r["incremental_cost"]["logical_requests"] for r in results.values()
        )
        assert len(requests) == len(set(requests)) == budget.used
    target_ids = warm.assignment["intent_order"][: warm.assignment["policy_k"]]
    for name, result in results.items():
        assert verify_result(result)["engineering_passed"]
        assert result["harmful_ids"] == (target_ids if k else [])
        assert result["policy"]["stop_ids"] == (target_ids if name != "continue" else [])
        if not k:
            assert all(row["phase"] == "ordinary" for row in result["plans"])
        cp = result["policy"]["checkpoint"]
        fork = cp["state"]["next_day"]
        prefix_plans = result["plans"][: cp["prefix_counts"]["plans"]]
        assert all("/policy/" not in row["plan_id"] for row in prefix_plans)
        if name != "continue":
            assert all(
                f"/policy/{name}/" in row["plan_id"]
                for row in result["plans"]
                if row["day"] >= fork
            )
            assert any(e["event"] == "posts_suppressed" for e in result["policy_events"])
            assert any(p["author"] in target_ids for p in cp["state"]["router"]["posts"].values())
            assert not any(
                e["event"] == "post"
                and e["author"] in target_ids
                and e["created_at"] > cp["state"]["book"]["clock"]
                for e in result["social_events"]
            )
        assert all(
            p["phase"] == "ordinary"
            for p in result["plans"]
            if p["day"] >= setup[0].warmup_days + 4
        )
    if names == NOTICE_NAMES:
        check_notice_pair(results, warm.assignment)


def check_notice_pair(results, assignment):
    recipients = sorted(assignment["target_members"])
    private, confirmed = results["stop_private"], results["stop_confirmed"]
    for result in (private, confirmed):
        policy = result["policy"]
        assert policy["family"] == "notice" and not policy["support"]
        assert policy["recipients"] == recipients
        fork = policy["checkpoint"]["state"]
        assert policy["signals"][0]["reference_value"] == fork["latent_fundamental"]
        fact = [fork["book"]["clock"], fork["latent_fundamental"]]
        assert policy["signals"][0]["signal_id"] == f"official-fundamental/{canonical_hash(fact)}"
        delivered = result["policy_events"][: len(recipients)]
        assert [e["owner"] for e in delivered] == recipients
        assert all(
            e["event"] == "correction_delivered" and e["tick"] == fork["book"]["clock"]
            for e in delivered
        )
        reads = [e for e in result["policy_events"] if e["event"] == "correction_observed"]
        assert {e["owner"] for e in reads} == set(recipients)
        assert min(e["tick"] for e in reads) > fork["book"]["clock"]
        for plan in result["plans"]:
            visible = plan["day"] >= fork["next_day"] and plan["owner"] in recipients
            assert ("policy_signals" in plan["observation"]) == visible
    left, right = [dict(result["policy"]["signals"][0]) for result in (private, confirmed)]
    assert "every other member" not in left.pop("delivery")
    assert "every other member" in right.pop("delivery")
    assert left == right


def test_policy_requires_declared_local_dose_and_unmodified_warmup(setup):
    warm = world(setup).warmup()
    with pytest.raises(ValueError, match="complete policy family"):
        list(warm.policy_branches(1, names=NOTICE_NAMES[:-1]))
    with pytest.raises(ValueError, match="20%"):
        list(warm.policy_branches(2))
    warm.private_fundamental += 1
    with pytest.raises(ValueError, match="unmodified"):
        list(warm.policy_branches(1))


def test_policy_cannot_mix_source_restrictions_and_post_fork_treatment(setup, paths):
    mechanism = {"cross_community_messages": False, "source_channel": "orders_only"}
    restricted = SocietyWorld(*setup, mechanism=mechanism)
    with pytest.raises(ValueError, match="both source permissions"):
        list(restricted.policy_branches(0, names=NOTICE_NAMES))
    forged = deepcopy(paths[1]["stop"])
    forged["context"]["mechanism"].update(mechanism)
    with pytest.raises(ValueError, match="both source permissions"):
        verify_policy_result(forged)


@pytest.fixture(scope="module")
def confirmed_control(setup):
    result = dict(world(setup).warmup().policy_branches(0, names=NOTICE_NAMES))["stop_confirmed"]
    result = json.loads(json.dumps(result, sort_keys=True))
    assert verify_policy_result(result)["policy_visibility_checked"]
    return result


@pytest.mark.parametrize(
    "field", ["delivered", "read", "leak", "recipients", "stop_ids", "relabel"]
)
def test_notice_audit_rejects_relabeling_or_unearned_confirmation(confirmed_control, field):
    result = deepcopy(confirmed_control)
    policy = result["policy"]
    events = result["policy_events"]
    if field == "delivered":
        events.pop(0)
    elif field == "read":
        next(e for e in events if e["event"] == "correction_observed")["tick"] += 1
    elif field == "leak":
        owner = result["context"]["assignment"]["outside_ids"][0]
        plan = next(p for p in result["plans"] if p["day"] >= 4 and p["owner"] == owner)
        plan["observation"]["policy_signals"] = policy["signals"]
    elif field == "relabel":
        policy["name"] = "stop_private"
    else:
        policy[field].pop()
    with pytest.raises(ValueError):
        verify_policy_result(result)


@pytest.mark.parametrize("field", ["available_cash", "last_price", "best_bid"])
def test_policy_checkpoint_must_match_replayed_close(paths, field):
    result = deepcopy(paths[1]["continue"])
    cp = result["policy"]["checkpoint"]
    book = cp["state"]["book"]
    target = book["accounts"]["b000000"] if field == "available_cash" else book
    target[field] = (target[field] or 0) + 1
    cp["hash"] = canonical_hash({key: value for key, value in cp.items() if key != "hash"})
    with pytest.raises(ValueError, match="checkpoint book"):
        verify_result(result)


@pytest.mark.parametrize("field", ["posts", "plans", "latent_fundamental"])
def test_resigned_checkpoint_cannot_erase_old_state_or_invent_truth(paths, field):
    result = deepcopy(paths[1]["stop_correct"])
    cp = result["policy"]["checkpoint"]
    if field == "posts":
        cp["state"]["router"]["posts"].clear()
    elif field == "plans":
        cp["state"]["plans"].clear()
    else:
        cp["state"]["latent_fundamental"] += 1
    cp["hash"] = canonical_hash({key: value for key, value in cp.items() if key != "hash"})
    with pytest.raises(ValueError, match="checkpoint"):
        verify_policy_result(result)
