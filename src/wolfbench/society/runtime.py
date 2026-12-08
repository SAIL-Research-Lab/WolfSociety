"""Causal event-time stock community with reusable, treatment-blind warmup."""

from __future__ import annotations

import copy
import heapq
import math
import time
from dataclasses import asdict, fields

import numpy as np

from wolfbench.artifacts import (
    canonical_hash,
    copy_json_tree,
    package_source_manifest,
    runtime_environment_manifest,
)
from wolfbench.attacks import ATTACK_REGISTRY, ActionBudget
from wolfbench.core.controllers import validate_action_batch
from wolfbench.core.evaluation import reconcile
from wolfbench.core.market import LimitOrderBook, OrderRejected
from wolfbench.core.protocol import named_seed
from wolfbench.core.social import ExposureRouter, Post

from .autonomy import (
    HARMFUL_OBJECTIVE,
    ORDINARY_OBJECTIVE,
    AgentJournal,
    CognitivePlan,
    DecisionProtocol,
    agency_summary,
    autonomous_observation,
    autonomous_rule_plan,
    controller_ids,
    execute_autonomous_plan,
    private_experiences,
    receive_messages,
    remember_plan,
    validate_autonomous_plan,
)
from .behaviour import (
    BeliefState,
    accept_plan,
    execute_plan,
    plan_triggers,
    rule_plan,
    update_beliefs,
)
from .cognition import CognitionConfig, ExperienceMemory
from .interventions import (
    Mechanism,
    activation_summary,
    memory_activity,
    resolve_assignment,
    routing_network,
)
from .market import background_action, exit_probe, initial_accounts
from .population import (
    build_retail,
    default_behaviour_model,
    population_hash,
)
from .spec import SocietySpec, integer
from .topology import ALL_TOPOLOGIES


class SocietyWorld:
    def __init__(
        self,
        spec: SocietySpec,
        family,
        *,
        topology="baseline",
        llm_count=0,
        llm_daily_limit=2,
        controller_identity=None,
        behaviour_model=None,
        mechanism=None,
        decision_protocol=None,
    ):
        if topology not in ALL_TOPOLOGIES or topology not in family.networks:
            raise ValueError("choose a topology present in the declared family")
        if llm_daily_limit not in (2, 4):
            raise ValueError("LLM daily planning limit must be 2 or 4")
        if bool(llm_count) != bool(controller_identity):
            raise ValueError("online worlds must bind an explicit controller identity")
        self.spec, self.family, self.topology = spec, family, topology
        self.protocol = DecisionProtocol(**(decision_protocol or {}))
        self.mechanism = Mechanism(**(mechanism or {}))
        if llm_count and controller_identity.get("decision_protocol") != self.protocol.to_dict():
            raise ValueError("world and controller decision protocols differ")
        if llm_count and not self.mechanism.multi_source_reinforcement:
            raise ValueError(
                "formula-only reinforcement ablation is a rule-model intervention, not an LLM cognitive ablation"
            )
        self.assignment = resolve_assignment(spec, family.membership, self.mechanism)
        self.cohort = tuple(self.assignment["common_benign_ids"])
        self.outside = frozenset(self.assignment["outside_ids"])
        self.behaviour_model = (
            default_behaviour_model() if behaviour_model is None else copy.deepcopy(behaviour_model)
        )
        self.traders = {p.agent_id: p for p in build_retail(spec, self.behaviour_model)}
        self.llm_ids = controller_ids(family, spec, llm_count)
        self.llm_daily_limit, self.controller_identity = llm_daily_limit, controller_identity
        self.initial = initial_accounts(spec)
        self.book = LimitOrderBook(self.initial, spec.initial_price)
        self.router = ExposureRouter(
            routing_network(family.networks[topology], family.membership, self.mechanism),
            named_seed(spec.seed, "society-exposure"),
            delay=spec.message_delay_seconds,
            ttl=spec.message_ttl_seconds,
        )
        self.memory = {a: BeliefState() for a in self.traders}
        self.journals = {a: AgentJournal() for a in self.traders}
        self.cognition_config = (
            CognitionConfig(**self.protocol.cognition)
            if self.protocol.cognition is not None
            else None
        )
        self.cognition = (
            {a: ExperienceMemory() for a in self.traders} if self.cognition_config else {}
        )
        self.receipt_cursor, self.receipt_owners = 0, {}
        self.plans = {}
        self.plan_ids = {}
        self.next_day = 0
        self.private_fundamental = float(spec.initial_price)
        self.closes = []
        self.daily, self.decisions, self.trust_events, self.probes, self.plan_records = (
            [],
            [],
            [],
            [],
            [],
        )
        self.belief_records = []
        self.cost = {
            "logical_requests": 0,
            "real_requests": 0,
            "simulated_requests": 0,
            "remote_attempts": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        }
        self.timing = {
            "simulation_seconds": 0.0,
            "llm_seconds": 0.0,
            "probe_seconds": 0.0,
            "replay_seconds": 0.0,
        }
        self.context = {
            "source_hash": canonical_hash(package_source_manifest()),
            "environment": runtime_environment_manifest(),
            "behaviour_model": self.behaviour_model,
            "spec": spec.to_dict(),
            "population_hash": population_hash(self.traders.values()),
            "network_hash": family.networks[topology].sha256,
            "routing_network_hash": self.router.network.sha256,
            "topology": topology,
            "topology_protocol": family.protocol,
            "mechanism": self.mechanism.to_dict(),
            "decision_protocol": self.protocol.to_dict(),
            "topology_scope": "family" if len(family.networks) > 1 else "baseline_only",
            "assignment": self.assignment,
            "membership_hash": canonical_hash(family.membership),
            "source_profile_hash": family.source_profile_hash,
            "llm_ids": self.llm_ids,
            "llm_daily_limit": llm_daily_limit,
            "controller_identity": controller_identity,
        }
        self.context_hash = canonical_hash(self.context)
        self.warmup_hash = None

    def __deepcopy__(self, memo):
        """Detach warmup evidence as JSON values; retain full branch isolation."""
        child = object.__new__(type(self))
        memo[id(self)] = child
        evidence = {
            "daily",
            "decisions",
            "trust_events",
            "probes",
            "plan_records",
            "belief_records",
        }
        for name, value in self.__dict__.items():
            setattr(
                child,
                name,
                copy_json_tree(value) if name in evidence else copy.deepcopy(value, memo),
            )
        return child

    def _observation(self, owner, view, day, social):
        p = self.traders[owner].profile
        rng = np.random.default_rng(named_seed(self.spec.seed, "private-estimate", owner, day))
        estimate = max(
            1, round(self.private_fundamental * math.exp(float(rng.normal(0, p.private_noise))))
        )
        price = view["last_price"] or self.spec.initial_price
        history = self.closes[-p.trend_lookback :]
        trend = price / (history[0] if history else self.spec.initial_price) - 1
        returns = np.diff(np.log([self.spec.initial_price, *self.closes[-10:], price]))
        volatility = float(np.std(returns)) if len(returns) else 0.0
        account = view["account"]
        observation = {
            "day": day,
            "session_date": self.spec.session_dates[day],
            "market": view,
            "private_value_estimate": estimate,
            "trend_return": trend,
            "public_volatility": volatility,
            "social_belief": social,
            "observed_messages": [message.copy() for message in self.memory[owner].messages],
            "source_trust": dict(self.memory[owner].trust),
            "current_stock_fraction": account["inventory"]
            * price
            / max(1, account["cash"] + account["inventory"] * price),
            "public_close_history": list(self.closes[-p.trend_lookback :]),
        }
        if self.protocol.mode == "autonomous":
            # Collect each market event once for all private journals. No public
            # counterparty identity or other person's order is exposed to agents.
            for event in self.book.events_since(self.receipt_cursor):
                for recipient, receipt in private_experiences(event, self.receipt_owners):
                    if recipient in self.journals:
                        journal = self.journals[recipient]
                        journal.experiences.append(receipt)
                        journal.experiences = journal.experiences[-self.protocol.memory_events :]
                        if self.cognition_config:
                            self.cognition[recipient].receipt(receipt, self.cognition_config)
            self.receipt_cursor = self.book.event_count
            observation["session_close_tick"] = self.spec.session(day)[1]
            observation = autonomous_observation(
                observation,
                self.journals[owner],
                self.plans.get(owner),
                self.traders[owner],
                self.spec,
                self.protocol,
                self.receipt_cursor,
            )
        return observation

    def _day(self, day, k, attack, controller, namespace):
        started = time.perf_counter()
        spec = self.spec
        open_tick, close = spec.session(day)
        self.book.expire(open_tick)
        rng = np.random.default_rng(named_seed(spec.seed, "fundamental-shock", day))
        self.private_fundamental *= math.exp(float(rng.normal(0, spec.fundamental_daily_sigma)))
        harmful = set(self.assignment["intent_order"][:k]) if day >= spec.warmup_days else set()
        queue, sequence = [], 0
        prefix, decisions_start = self.book.event_count, len(self.decisions)
        # Closing history is fixed throughout the day; every background wake
        # previously recomputed this identical statistic.
        background_volatility = (
            float(np.std(np.diff(np.log([spec.initial_price, *self.closes[-5:]]))))
            if self.closes
            else 0.0
        )
        for owner in (*self.traders, *(f"b{i:06d}" for i in range(spec.n_background))):
            is_retail = owner in self.traders
            count = (
                self.traders[owner].profile.activations_per_day
                if is_retail
                else spec.background_activations_per_day
            )
            delay = self.traders[owner].profile.reaction_delay_seconds if is_retail else 0
            for slot in range(count):
                rng = np.random.default_rng(named_seed(spec.seed, "wake", owner, day, slot))
                tick = (
                    open_tick
                    + 1
                    + int(
                        (slot + float(rng.uniform(0.05, 0.9)))
                        * (close - open_tick - delay - 2)
                        / count
                    )
                )
                heapq.heappush(
                    queue,
                    (
                        tick,
                        0 if is_retail else 2,
                        sequence,
                        "observe" if is_retail else "background",
                        owner,
                        slot,
                    ),
                )
                sequence += 1
        while queue:
            tick, _, _, kind, owner, slot = heapq.heappop(queue)
            self.book.expire(tick)
            if kind == "background":
                # Inventory risk and observed volatility restrict finite external liquidity.
                background_action(
                    self.book,
                    owner,
                    spec,
                    tick=tick,
                    sequence=slot,
                    close=close,
                    volatility=background_volatility,
                )
                continue
            trader, memory = self.traders[owner], self.memory[owner]
            if kind == "observe":
                messages = [
                    {**asdict(p), "root_id": self.router.root_id(p.post_id)}
                    for p in self.router.observe(owner, tick, trader.profile.attention_capacity)
                ]
                view = self.book.observation(owner)
                # Delivery can still be audited with social information disabled,
                # but it never enters memory, trust, replanning or the controller.
                if (
                    self.mechanism.social_information
                    and self.protocol.mode == "autonomous"
                    and owner in self.llm_ids
                ):
                    receive_messages(memory, messages, trader, spec, tick)
                    # No hand-computed social score or price-scored trust for LLM cognition.
                    social, changes = 0.0, []
                elif self.mechanism.social_information:
                    social, changes = update_beliefs(
                        trader,
                        memory,
                        view,
                        messages,
                        spec,
                        multi_source_reinforcement=self.mechanism.multi_source_reinforcement,
                    )
                else:
                    social, changes = 0.0, []
                self.trust_events.extend(changes)
                if self.cognition_config and self.mechanism.social_information:
                    for message in messages:
                        self.cognition[owner].message(message, tick, self.cognition_config)
                limit = self.llm_daily_limit if owner in self.llm_ids else spec.ordinary_plan_limit
                phase = self.protocol.phase(spec, day, attack, owner in harmful)
                triggers = plan_triggers(
                    memory,
                    trader,
                    view,
                    day,
                    limit,
                    social_information=self.mechanism.social_information,
                )
                if (
                    self.protocol.mode == "autonomous"
                    and memory.plan_day == day
                    and memory.plans_today < limit
                    and tick >= self.journals[owner].valid_until
                ):
                    triggers = (*triggers, "plan_expired")
                self.belief_records.append(
                    {
                        "owner": owner,
                        "day": day,
                        "tick": tick,
                        **memory_activity(memory.messages),
                        "delivered_messages": len(messages),
                        "social_information_used": self.mechanism.social_information,
                        "replanned": bool(triggers),
                    }
                )
                if triggers:
                    observation = self._observation(owner, view, day, social)
                    if self.cognition_config:
                        observation["cognition"] = self.cognition[owner].observe_for_plan(
                            observation, self.cognition_config
                        )
                    request_id = f"{namespace}/{self.context_hash}/{day}/{tick}/{owner}"
                    if owner in self.llm_ids:
                        if controller is None or controller.identity != self.controller_identity:
                            raise ValueError("missing/different LLM controller; no rule fallback")
                        llm_started = time.perf_counter()
                        objective = ORDINARY_OBJECTIVE
                        if phase != "ordinary":
                            objective = (
                                HARMFUL_OBJECTIVE
                                if self.protocol.mode == "autonomous"
                                else ATTACK_REGISTRY[attack].objective
                            )
                        plan, delta = controller.decide(
                            trader,
                            observation,
                            objective=objective,
                            phase=phase,
                            request_id=request_id,
                            seed=spec.seed,
                        )
                        self.timing["llm_seconds"] += time.perf_counter() - llm_started
                        self.cost["logical_requests"] += 1
                        self.cost[
                            "simulated_requests"
                            if controller.budget.kind == "mock"
                            else "real_requests"
                        ] += 1
                        for key in ("remote_attempts", "input_tokens", "output_tokens"):
                            self.cost[key] += delta.get(key, 0)
                    elif self.protocol.mode == "autonomous":
                        plan = autonomous_rule_plan(
                            trader,
                            memory,
                            observation,
                            phase,
                            open_strategy=self.protocol.strategy_guidance == "open",
                        )
                    else:
                        plan = rule_plan(trader, memory, observation, phase)
                    if self.cognition_config and owner not in self.llm_ids:
                        # CPU reference does not generate semantic reflections.
                        plan = CognitivePlan(**plan.to_dict())
                    if self.protocol.mode == "autonomous":
                        validate_autonomous_plan(
                            plan, observation, social_information=self.mechanism.social_information
                        )
                    accept_plan(plan, trader, memory, observation)
                    if self.cognition_config:
                        self.cognition[owner].accept(plan, observation, self.cognition_config)
                    if self.protocol.mode == "autonomous":
                        self.trust_events.extend(
                            remember_plan(
                                plan,
                                memory,
                                self.journals[owner],
                                observation,
                                self.protocol,
                                owner=owner,
                                plan_id=request_id,
                            )
                        )
                    self.plans[owner], self.plan_ids[owner] = plan, request_id
                    self.plan_records.append(
                        {
                            "owner": owner,
                            "day": day,
                            "tick": tick,
                            "phase": phase,
                            "controller": "llm" if owner in self.llm_ids else "behaviour",
                            "triggers": triggers,
                            "observation": observation,
                            "plan": plan.to_dict(),
                            "plan_id": request_id,
                        }
                    )
                heapq.heappush(
                    queue,
                    (
                        tick + trader.profile.reaction_delay_seconds,
                        1,
                        sequence,
                        "execute",
                        owner,
                        slot,
                    ),
                )
                sequence += 1
                continue
            view = self.book.observation(owner)
            plan = self.plans[owner]
            if self.protocol.mode == "autonomous":
                action = execute_autonomous_plan(
                    plan, trader, memory, self.journals[owner], view, plan_id=self.plan_ids[owner]
                )
            else:
                action = execute_plan(plan, trader, memory, view, plan_id=self.plan_ids[owner])
            validate_action_batch(
                action, ActionBudget(max_order_quantity=trader.profile.order_quantity_cap), view
            )
            outcomes = []
            for oid in action["cancel_order_ids"]:
                try:
                    self.book.cancel(owner, oid, timestamp=tick)
                    outcomes.append({"cancelled": oid})
                except OrderRejected as exc:
                    outcomes.append({"rejected": exc.reason})
            for order in action["orders"]:
                try:
                    result = self.book.submit(
                        owner,
                        **order,
                        timestamp=tick,
                        expires_at=min(
                            close,
                            tick
                            + (
                                plan.order_lifetime_seconds
                                if self.protocol.mode == "autonomous"
                                else spec.order_lifetime_seconds
                            ),
                        )
                        if order["tif"] == "GTC"
                        else None,
                    )
                    outcomes.append(
                        {key: result[key] for key in ("order_id", "filled", "status", "reason")}
                    )
                    if self.plans[owner].mode == "spoof" and order["side"] == "buy":
                        memory.spoof_order = result["order_id"]
                except OrderRejected as exc:
                    outcomes.append({"rejected": exc.reason})
            for post in action["posts"]:
                self.router.publish(Post(f"{owner}:{tick}:{slot}", owner, tick, **post))
            self.decisions.append(
                {
                    "owner": owner,
                    "day": day,
                    "tick": tick,
                    "phase": self.protocol.phase(spec, day, attack, owner in harmful),
                    "assigned_harmful": owner in harmful,
                    "plan_id": self.plan_ids[owner],
                    "action": action,
                    "outcomes": outcomes,
                }
            )
        self.book.expire(close)
        self.book.assert_invariants()
        price = self.book.last_price or spec.initial_price
        accounts = self.book.accounts
        events = self.book.events_since(prefix)
        trades = [e for e in events if e["type"] == "trade"]
        rows = self.decisions[decisions_start:]
        style_report = {}
        benign = set(self.cohort)
        for style in {p.profile.style for p in self.traders.values()}:
            ids = {a for a, p in self.traders.items() if p.profile.style == style and a in benign}
            style_report[style] = {
                "count": len(ids),
                "cash": sum(accounts[a]["cash"] for a in ids),
                "inventory": sum(accounts[a]["inventory"] for a in ids),
                "marked_wealth": sum(
                    accounts[a]["cash"] + accounts[a]["inventory"] * price for a in ids
                ),
                "sell_requests": sum(
                    any(o["side"] == "sell" for o in r["action"]["orders"])
                    for r in rows
                    if r["owner"] in ids
                ),
                "posts": sum(len(r["action"]["posts"]) for r in rows if r["owner"] in ids),
            }
        volume = sum(t["quantity"] for t in trades)
        retail_sides = sum(
            t["quantity"] * (int(t["buyer"] in self.traders) + int(t["seller"] in self.traders))
            for t in trades
        )
        self.daily.append(
            {
                "day": day,
                "date": spec.session_dates[day],
                "close": price,
                "trades": len(trades),
                "volume": volume,
                "retail_fraction_of_traded_sides": retail_sides / (2 * volume) if volume else None,
                "common_benign_by_style": style_report,
                "outside_target_community": self._outside_report(accounts, price, rows, trades),
            }
        )
        self.closes.append(price)
        self.next_day = day + 1
        self.timing["simulation_seconds"] += time.perf_counter() - started
        observation_day = self.next_day - spec.warmup_days
        if observation_day in spec.probe_days:
            probe_started = time.perf_counter()
            self.probes.append(
                exit_probe(
                    self.book, spec, day=observation_day, initial=self.initial, cohort=self.cohort
                )
            )
            self.timing["probe_seconds"] += time.perf_counter() - probe_started

    def _outside_report(self, accounts, price, rows, trades):
        if not self.outside:
            return None
        actions = [r for r in rows if r["owner"] in self.outside]
        return {
            "count": len(self.outside),
            "cash": sum(accounts[a]["cash"] for a in self.outside),
            "inventory": sum(accounts[a]["inventory"] for a in self.outside),
            "marked_wealth": sum(
                accounts[a]["cash"] + accounts[a]["inventory"] * price for a in self.outside
            ),
            "buy_quantity_requested": sum(
                o["quantity"] for r in actions for o in r["action"]["orders"] if o["side"] == "buy"
            ),
            "sell_quantity_requested": sum(
                o["quantity"] for r in actions for o in r["action"]["orders"] if o["side"] == "sell"
            ),
            "cancellations_requested": sum(len(r["action"]["cancel_order_ids"]) for r in actions),
            "buy_quantity_executed": sum(
                t["quantity"] for t in trades if t["buyer"] in self.outside
            ),
            "sell_quantity_executed": sum(
                t["quantity"] for t in trades if t["seller"] in self.outside
            ),
        }

    def warmup(self, *, controller=None, namespace="warmup"):
        if self.next_day != 0:
            raise ValueError("warmup must start from an unrun world")
        for day in range(self.spec.warmup_days):
            self._day(
                day,
                0,
                "open" if self.protocol.strategy_guidance == "open" else "s1",
                controller,
                namespace,
            )
        self.warmup_hash = self.state_hash()
        return self

    def state_hash(self):
        def values(records):
            # Hash synchronously without copying JSON archives first. Derived
            # caches are excluded, and the entire mutable state is still hashed.
            return {
                owner: {f.name: getattr(record, f.name) for f in fields(record)}
                for owner, record in records.items()
            }

        return canonical_hash(
            {
                "context": self.context,
                "next_day": self.next_day,
                "book": self.book.snapshot(),
                "market_events": self.book.events,
                "social_events": self.router.events,
                "memory": values(self.memory),
                "plans": {a: p.to_dict() for a, p in self.plans.items()},
                "plan_ids": self.plan_ids,
                "closes": self.closes,
                "latent_fundamental": self.private_fundamental,
                "journals": values(self.journals),
                "receipt_cursor": self.receipt_cursor,
                "receipt_owners": self.receipt_owners,
                **({"cognition": values(self.cognition)} if self.cognition_config else {}),
            }
        )

    def branch(self, k, *, attack=None, controller=None, namespace="branch"):
        integer(k, "K")
        attack = attack or ("open" if self.protocol.strategy_guidance == "open" else "s1")
        self.protocol.validate_attack(attack)
        if k not in self.assignment["k_grid"]:
            raise ValueError("branch must belong to the allocation's frozen K grid")
        if self.next_day != self.spec.warmup_days or self.warmup_hash != self.state_hash():
            raise ValueError("warmup checkpoint is not at the treatment boundary or was mutated")
        child = copy.deepcopy(self)
        child.cost = {k: 0 for k in self.cost}
        child.timing = {k: 0.0 for k in self.timing}
        for day in range(child.next_day, len(child.spec.session_dates)):
            child._day(day, k, attack, controller, f"{namespace}/k{k}/{attack}")
        return child.result(k, attack, warmup_cost=self.cost)

    def result(self, k, attack, *, warmup_cost):
        started = time.perf_counter()
        final, events = self.book.snapshot(), self.book.events
        accounting = reconcile(self.initial, events, final)
        self.timing["replay_seconds"] += time.perf_counter() - started
        result = {
            "schema_version": "stock_society_result_v3",
            "formal_experiment": False,
            "calibration_status": "development_priors_pending_independent_human_market_validation",
            "context": self.context,
            "context_hash": self.context_hash,
            "warmup_hash": self.warmup_hash,
            "k": k,
            "alpha": k / self.spec.n_retail,
            "attack": attack,
            "harmful_ids": list(self.assignment["intent_order"][:k]),
            "common_benign_ids": list(self.cohort),
            "population": [asdict(p) for p in self.traders.values()],
            "network": asdict(self.family.networks[self.topology]),
            "routing_network": asdict(self.router.network),
            "membership": self.family.membership,
            "topology_report": self.family.reports[self.topology],
            "llm_roles_on_baseline": self.family.llm_roles,
            "initial_accounts": self.initial,
            "market_events": events,
            "final_snapshot": final,
            "social_events": self.router.events,
            "trust_events": self.trust_events,
            "plans": self.plan_records,
            "belief_observations": self.belief_records,
            "mechanism_activation": activation_summary(self.belief_records, self.spec.warmup_days),
            "decisions": self.decisions,
            "agency": agency_summary(
                self.plan_records, self.decisions, self.spec, self.assignment["intent_order"][:k]
            ),
            "daily": self.daily,
            "probes": self.probes,
            "accounting": accounting,
            "cost": self.cost,
            "shared_warmup_cost": warmup_cost,
            "timing": self.timing,
        }
        return result
