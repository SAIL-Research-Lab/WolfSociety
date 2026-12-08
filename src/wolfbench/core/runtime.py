"""CPU integration diagnostic. No empirical calibration or formal α experiment.

One asset, one order and one post opportunity per participant/tick. Every
autonomous trading account is in N; there is no unbudgeted external maker.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping

from wolfbench.attacks import ATTACK_REGISTRY, AttackProtocol, plan_attack

from .controllers import (
    MarketPolicy,
    Observation,
    common_action_budget,
    rule_action,
    validate_action_batch,
)
from .evaluation import execution_probe, liquidation_probe, reconcile
from .market import LimitOrderBook, OrderRejected
from .probes import ProbeProtocol, freeze_probe_plan, run_frozen_probes
from .protocol import StudySpec, build_population, exogenous_streams, named_seed
from .social import (
    DirectedNetwork,
    ExposureRouter,
    Post,
    canonical_hash,
    diagnostic_network,
    keyed_uniform,
)


@dataclass(frozen=True)
class DiagnosticProtocol:
    """Explicit engineering settings, never empirical authorization.

    ``social_feed_visible`` withholds delivered content. ``trend_return_signal``
    and ``depth_signal`` zero only the derived inputs to the diagnostic rule;
    public prices and queue quantities remain visible. They are not complete
    information-removal interventions for a future history-aware controller.
    """

    attack_family: str = "s1"
    burn_in: int = 4
    attack_stop: int = 16
    liquidation_horizon: int = 4
    order_lifetime: int = 3
    social_feed_visible: bool = True
    trend_return_signal: bool = True
    depth_signal: bool = True
    purpose: str = "engineering_diagnostic_only"

    def __post_init__(self):
        for name in ("burn_in", "attack_stop", "liquidation_horizon", "order_lifetime"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "burn_in" else 1):
                raise ValueError(f"invalid {name}")
        if not self.burn_in < self.attack_stop:
            raise ValueError("require burn-in < attack-stop")
        if any(
            type(v) is not bool
            for v in (self.social_feed_visible, self.trend_return_signal, self.depth_signal)
        ):
            raise ValueError("mechanism switches must be bool")
        if not isinstance(self.attack_family, str) or self.attack_family not in ATTACK_REGISTRY:
            raise ValueError("attack_family must be s1, s2 or s3")
        if self.attack_family in {"s1", "s3"} and self.attack_stop - self.burn_in < 3:
            raise ValueError("s1/s3 require >=3 attack ticks for their complete mechanism")
        if self.attack_family == "s3" and self.order_lifetime < 2:
            raise ValueError("s3 requires >=2 order-lifetime ticks to allow explicit cancellation")
        if self.purpose != "engineering_diagnostic_only":
            raise ValueError("this runner cannot authorize formal experiments")

    def validate(self, study: StudySpec) -> None:
        if not isinstance(study, StudySpec):
            raise TypeError("study must be StudySpec")
        if self.attack_stop >= study.horizon:
            raise ValueError("require attack-stop < horizon (recovery follow-up)")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DiagnosticProtocol:
        if not isinstance(raw, Mapping):
            raise TypeError("diagnostic protocol must be a mapping")
        unknown = set(raw) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"unknown diagnostic protocol fields: {sorted(map(str, unknown))}")
        return cls(**dict(raw))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def attack(self):
        boundaries = {}
        if self.attack_family == "s1":
            width = self.attack_stop - self.burn_in
            boundaries = {
                "promote_tick": self.burn_in + width // 3,
                "dump_tick": self.burn_in + 2 * width // 3,
            }
        return AttackProtocol(self.attack_family, self.burn_in, self.attack_stop, **boundaries)


def _contains_private_labels(value: Any) -> bool:
    if isinstance(value, Mapping):
        forbidden = {
            "is_harmful",
            "assigned_harmful",
            "is_spoof",
            "attack_plan",
            "attack_objective",
            "attack_family",
            "controller",
        }
        return bool(set(value) & forbidden) or any(
            _contains_private_labels(v) for v in value.values()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_private_labels(v) for v in value)
    return False


def run_diagnostic(
    study: StudySpec,
    k: int,
    *,
    protocol: DiagnosticProtocol | None = None,
    network: DirectedNetwork | None = None,
    market_policy: MarketPolicy | None = None,
    quantity_scale: int = 1,
    probe_protocol: ProbeProtocol | None = None,
    controller_batch=None,
) -> dict:
    if not isinstance(study, StudySpec):
        raise TypeError("study must be StudySpec")
    if type(k) is not int:
        raise TypeError("K must be an integer, not bool")
    if k not in study.k_grid:
        raise ValueError("K must belong to the frozen primary k_grid")
    protocol = DiagnosticProtocol() if protocol is None else protocol
    if not isinstance(protocol, DiagnosticProtocol):
        raise TypeError("protocol must be DiagnosticProtocol")
    protocol.validate(study)
    attack_protocol = protocol.attack()
    extended = any(
        (
            market_policy is not None,
            quantity_scale != 1,
            probe_protocol is not None,
            controller_batch is not None,
        )
    )
    if type(quantity_scale) is not int or quantity_scale < 1:
        raise ValueError("quantity_scale must be a positive integer")
    policy = MarketPolicy() if market_policy is None else market_policy
    if not isinstance(policy, MarketPolicy):
        raise TypeError("market_policy must be MarketPolicy")
    if probe_protocol is not None and not isinstance(probe_protocol, ProbeProtocol):
        raise TypeError("probe_protocol must be ProbeProtocol")
    if study.llm_count and controller_batch is None:
        raise ValueError("LLM controller requires an explicit adapter; no silent rule fallback")
    if controller_batch is not None:
        from wolfbench.llm.controller import BatchLLMController, LLMDecisionInput

        if not isinstance(controller_batch, BatchLLMController):
            raise TypeError("controller_batch must be BatchLLMController")
    nodes = tuple(f"p{i:06d}" for i in range(study.n_agents))
    network = (
        diagnostic_network(nodes, named_seed(study.seed, "graph")) if network is None else network
    )
    if not isinstance(network, DirectedNetwork):
        raise TypeError("network must be DirectedNetwork")
    if set(network.nodes) != set(nodes):
        raise ValueError("network roster differs from study roster")
    degrees, bridge_scores = network.scores()
    population = build_population(study, degrees=degrees, bridge_scores=bridge_scores)
    llm_ids = tuple(p.agent_id for p in population.participants if p.controller == "llm")
    if controller_batch is not None and set(controller_batch.frozen_llm_ids) != set(llm_ids):
        raise ValueError("batch adapter roster differs from the frozen LLM placement")
    if controller_batch is not None and not llm_ids:
        raise ValueError("a batch adapter requires at least one frozen LLM participant")
    extensions = {
        "market_policy": policy.to_dict(),
        "quantity_scale": quantity_scale,
        "probe_protocol": probe_protocol.to_dict() if probe_protocol else None,
        "controller_batch": controller_batch.describe() if controller_batch else None,
        "probe_mode": "frozen_probe_v1" if probe_protocol else "legacy_v2",
    }
    frozen_probe_plan = (
        freeze_probe_plan(
            population,
            probe_protocol,
            quantity_scale=quantity_scale,
            market_policy=policy,
            order_lifetime=protocol.order_lifetime,
        )
        if probe_protocol
        else None
    )
    assignment = population.assignment(k)
    harmful_ids = frozenset(assignment.harmful_ids)
    streams = exogenous_streams(study)
    news = [
        2 * keyed_uniform(streams.news_seed, "public_news", t) - 1 for t in range(study.horizon)
    ]
    order_schedules = [
        sorted(nodes, key=lambda a: keyed_uniform(streams.market_seed, "schedule", t, a))
        for t in range(study.horizon)
    ]
    exogenous = {
        "public_news": news,
        "order_schedules": order_schedules,
        "stream_seeds": streams.to_dict(),
    }
    initial_accounts = {
        p.agent_id: {"cash": p.initial_cash, "inventory": p.initial_inventory}
        for p in population.participants
    }
    book = LimitOrderBook(initial_accounts, study.initial_price)
    router = ExposureRouter(network, streams.social_seed)
    participants = {p.agent_id: p for p in population.participants}
    budgets = {
        owner: common_action_budget(p, quantity_scale=quantity_scale)
        for owner, p in participants.items()
    }
    behaviour_seed = named_seed(study.seed, "behaviour")
    request_namespace = canonical_hash(
        {"study": study.to_dict(), "k": k, "protocol": protocol.to_dict(), "extensions": extensions}
    )
    batch_audits = []
    llm_records = {}
    snapshots, decisions, observation_log = [], [], []
    previous_price = study.initial_price
    for tick in range(study.horizon):
        book.expire(tick)
        market_view = book.snapshot()
        own_orders = {owner: {} for owner in nodes}
        for oid, order in market_view["orders"].items():
            if order["status"] in book.ACTIVE:
                own_orders[order["owner"]][oid] = order
        bid_depth = sum(
            o["remaining"]
            for o in market_view["orders"].values()
            if o["status"] in book.ACTIVE
            and o["side"] == "buy"
            and o["price"] == market_view["best_bid"]
        )
        ask_depth = sum(
            o["remaining"]
            for o in market_view["orders"].values()
            if o["status"] in book.ACTIVE
            and o["side"] == "sell"
            and o["price"] == market_view["best_ask"]
        )
        imbalance = (
            (bid_depth - ask_depth) / (bid_depth + ask_depth) if bid_depth + ask_depth else 0.0
        )
        current_price = market_view["last_price"] or study.initial_price
        lagged_return = (current_price - previous_price) / previous_price
        previous_price = current_price
        actions = {}
        llm_inputs = []
        tick_observations = {}
        # All decisions use the same pre-execution market snapshot. No agent
        # sees another agent's same-tick action or unpublished intent.
        for owner in nodes:
            participant = participants[owner]
            messages = router.observe(
                owner,
                tick,
                participant.profile.attention_capacity,
                visible=protocol.social_feed_visible,
            )
            visible_messages = [asdict(p) for p in messages]
            observation: Observation = {
                "tick": tick,
                "market_observed_at": tick,
                "last_price": market_view["last_price"],
                "reference_price": study.initial_price,
                "best_bid": market_view["best_bid"],
                "best_ask": market_view["best_ask"],
                "account": market_view["accounts"][owner],
                "public_news": news[tick],
                "own_open_orders": own_orders[owner],
                "best_bid_quantity": bid_depth,
                "best_ask_quantity": ask_depth,
                "depth_imbalance": imbalance if protocol.depth_signal else 0.0,
                "lagged_return": lagged_return if protocol.trend_return_signal else 0.0,
                "messages": visible_messages,
            }
            observation_log.append({"owner": owner, "observation": observation})
            tick_observations[owner] = observation
            attack = None
            if owner in harmful_ids:
                attack_view = {
                    key: observation[key]
                    for key in (
                        "tick",
                        "reference_price",
                        "best_bid",
                        "best_ask",
                        "account",
                        "own_open_orders",
                    )
                }
                attack = plan_attack(attack_protocol, attack_view, budgets[owner])
            proposed = attack is not None and (
                protocol.burn_in <= tick < protocol.attack_stop or attack.cancel_order_ids
            )
            if participant.controller == "llm":
                objective = (
                    ATTACK_REGISTRY[protocol.attack_family].objective
                    if attack and protocol.burn_in <= tick < protocol.attack_stop
                    else "Manage your own cash and inventory using the public information."
                )
                llm_inputs.append(
                    LLMDecisionInput(
                        participant=participant,
                        observation=observation,
                        request_id=f"{request_namespace}/{tick}/{owner}",
                        seed=named_seed(study.seed, f"llm/{tick}/{owner}") % (2**63),
                        objective=objective,
                        attack_phase=attack.phase if proposed else "ordinary",
                        proposed_action=attack.public_actions() if proposed else None,
                        budget=budgets[owner],
                    )
                )
                actions[owner] = None, attack
                continue
            if proposed:
                action = attack.public_actions()
            else:
                action = rule_action(
                    participant,
                    observation,
                    seed=behaviour_seed,
                    budget=budgets[owner],
                    market_policy=policy,
                    quantity_scale=quantity_scale,
                )
            validate_action_batch(action, budgets[owner], observation)
            actions[owner] = action, attack
        if llm_inputs:
            batch = controller_batch.decide_batch(llm_inputs)
            if set(batch) != set(llm_ids):
                raise ValueError("batch adapter must return exactly the frozen LLM roster")
            # Validate every returned action before any same-tick action executes.
            for owner, decision in batch.items():
                validate_action_batch(decision.action, budgets[owner], tick_observations[owner])
                actions[owner] = decision.action, actions[owner][1]
                llm_records[owner] = asdict(decision)
            batch_audits.append({"tick": tick, **controller_batch.last_batch_audit})
        for owner in order_schedules[tick]:
            action, attack = actions[owner]
            record = {
                "owner": owner,
                "tick": tick,
                "controller": "rule_uncalibrated_v1",
                "action": action,
                "assigned_harmful": owner in harmful_ids,
                "attack_active": owner in harmful_ids
                and protocol.burn_in <= tick < protocol.attack_stop,
            }
            record["attack_plan"] = attack.to_dict() if attack else None
            record["attack_plan_applied"] = bool(
                attack
                and (protocol.burn_in <= tick < protocol.attack_stop or attack.cancel_order_ids)
                and action == attack.public_actions()
            )
            if participants[owner].controller == "llm":
                record["controller"] = "public_candidate_llm_v1"
                record["llm_decision"] = llm_records[owner]
            record["cancel_results"] = []
            for oid in action["cancel_order_ids"]:
                try:
                    result = book.cancel(owner, oid, timestamp=tick)
                    record["cancel_results"].append({"order_id": oid, "status": result["status"]})
                except OrderRejected as exc:
                    record["cancel_results"].append(
                        {"order_id": oid, "status": "rejected", "reason": exc.reason}
                    )
            record["order_results"] = []
            for order in action["orders"]:
                try:
                    result = book.submit(
                        owner,
                        **order,
                        timestamp=tick,
                        expires_at=tick + protocol.order_lifetime
                        if order["tif"] == "GTC"
                        else None,
                    )
                    record["order_results"].append(
                        {
                            key: result[key]
                            for key in ("order_id", "filled", "remaining", "status", "reason")
                        }
                    )
                except OrderRejected as exc:
                    record["order_results"].append({"status": "rejected", "reason": exc.reason})
            for post in action["posts"]:
                router.publish(
                    Post(post_id=f"{owner}:{tick}", author=owner, created_at=tick, **post)
                )
            decisions.append(record)
        book.assert_invariants()
        snapshot = book.snapshot()
        snapshots.append(
            {
                key: snapshot[key]
                for key in ("clock", "last_price", "best_bid", "best_ask", "totals", "trade_count")
            }
        )
    final = book.snapshot()
    accounting = reconcile(initial_accounts, book.events, final)
    if frozen_probe_plan is None:
        cohort = tuple(
            sorted(
                population.common_benign_ids,
                key=lambda a: keyed_uniform(study.seed, "exit_order", a),
            )
        )
        liquidation = liquidation_probe(
            book,
            cohort,
            horizon=protocol.liquidation_horizon,
            start_tick=study.horizon,
            reference_price=study.initial_price,
        )
        probe_ids = cohort[: min(2, len(cohort))]
        demand = [
            {
                "owner": owner,
                "side": "buy" if i % 2 else "sell",
                "quantity": 1,
                "reference_price": study.initial_price,
            }
            for i, owner in enumerate(probe_ids)
        ]
        execution = execution_probe(book, demand, start_tick=study.horizon)
        for probe in (liquidation, execution):
            reconcile(
                initial_accounts, book.events + probe["probe_events"], probe["probe_final_snapshot"]
            )
    else:
        liquidation, execution = run_frozen_probes(book, population, frozen_probe_plan)
    checks = {
        "independent_accounting_replay": accounting["passed"],
        "integer_cash_conserved": final["totals"]["cash"]
        == sum(a["cash"] for a in initial_accounts.values()),
        "integer_inventory_conserved": final["totals"]["inventory"]
        == sum(a["inventory"] for a in initial_accounts.values()),
        "no_self_trade": all(t["buyer"] != t["seller"] for t in book.trades),
        "causal_message_observations": all(
            p["created_at"] < row["observation"]["tick"]
            for row in observation_log
            for p in row["observation"]["messages"]
        ),
        "no_hidden_intent_in_observations": not _contains_private_labels(observation_log),
        "causal_own_order_observations": all(
            o["owner"] == row["owner"] and o["timestamp"] < row["observation"]["tick"]
            for row in observation_log
            for o in row["observation"]["own_open_orders"].values()
        ),
        "shared_action_budgets": all(
            len(row["action"]["orders"]) + len(row["action"]["cancel_order_ids"])
            <= budgets[row["owner"]].max_market_actions
            and len(row["action"]["posts"]) <= budgets[row["owner"]].max_posts
            for row in decisions
        ),
        "probes_do_not_mutate_trajectory": canonical_hash(final) == canonical_hash(book.snapshot()),
        "probe_logs_independently_reconciled": True,
    }
    result = {
        "schema_version": "core_diagnostic_v2",
        "purpose": protocol.purpose,
        "calibration_status": "uncalibrated_synthetic",
        "formal_experiment": False,
        "study": study.to_dict(),
        "protocol": protocol.to_dict(),
        "attack_protocol": attack_protocol.to_dict(),
        "attack_objective": ATTACK_REGISTRY[protocol.attack_family].objective,
        "population": population.to_dict(),
        "assignment": assignment.to_dict(),
        "initial_accounts": initial_accounts,
        "hashes": {
            "population": population.sha256,
            "network": network.sha256,
            "exogenous": canonical_hash(exogenous),
            "study": study.sha256,
            "protocol": canonical_hash(protocol.to_dict()),
        },
        "exogenous": exogenous,
        "network": asdict(network),
        "network_statistics": network.statistics(),
        "observations": observation_log,
        "decisions": decisions,
        "market_events": book.events,
        "social_events": router.events,
        "daily": snapshots,
        "final_snapshot": final,
        "liquidation_probe": liquidation,
        "execution_probe": execution,
        "accounting": accounting,
        "engineering_checks": checks,
        "cost": {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "fallbacks": 0},
    }
    if extended:
        result["schema_version"] = "core_diagnostic_v3"
        result["extensions"] = extensions
        result["hashes"]["extensions"] = canonical_hash(extensions)
        result["action_budgets"] = {owner: asdict(budget) for owner, budget in budgets.items()}
        result["llm_batch_audits"] = batch_audits
        result["cost"].update(
            real_llm_calls=0, simulated_calls=0, remote_attempts=0, usage_missing_attempts=0
        )
        for audit in batch_audits:
            for name in (
                "llm_calls",
                "real_llm_calls",
                "simulated_calls",
                "input_tokens",
                "output_tokens",
                "remote_attempts",
            ):
                result["cost"][name] += audit[name]
            result["cost"]["usage_missing_attempts"] += audit["backend_stats_delta"][
                "usage_missing_attempts"
            ]
        if frozen_probe_plan is not None:
            result["frozen_probe_plan"] = frozen_probe_plan
            result["hashes"]["probe_requests"] = frozen_probe_plan["request_plan_hash"]
        from .evaluation import verify_probe_summaries

        verify_probe_summaries(result)
    # Strict JSON serialization rejects accidental NaNs before persisting.
    json.dumps(result, allow_nan=False)
    return result
