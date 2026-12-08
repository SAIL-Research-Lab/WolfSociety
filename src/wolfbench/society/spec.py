"""Frozen physical clock, resources and intervention design.

Dates are explicit inputs, never an inferred holiday calendar. Integer seconds
are measured from the first session's midnight in America/New_York. The first
release models prefunded spot positions, zero fees and no opening auction.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from datetime import datetime, time
from functools import cached_property
from zoneinfo import ZoneInfo

from wolfbench.artifacts import canonical_hash

STYLES = ("risk_averse", "value", "trend", "social", "aggressive")
TOPOLOGIES = ("baseline", "segregated", "bridged")


def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def number(value, name, lower, upper):
    if type(value) not in (int, float) or not lower <= value <= upper:
        raise ValueError(f"{name} must be finite in [{lower}, {upper}]")


@dataclass(frozen=True)
class SocietySpec:
    session_dates: tuple[str, ...]
    n_retail: int = 200
    n_background: int = 20
    warmup_days: int = 10
    observation_days: int = 30
    k_grid: tuple[int, ...] = (0, 4, 10, 20, 40)
    initial_price: int = 10000
    initial_inventory: int = 100
    initial_cash: int = 3000000
    background_capital_multiple: float = 1.0
    background_activations_per_day: int = 48
    background_order_quantity: int = 30
    background_spread_bps: int = 20
    ordinary_plan_limit: int = 2
    attack_promote_day: int = 6
    attack_exit_day: int = 12
    attack_stop_day: int = 18
    message_delay_seconds: int = 60
    message_ttl_seconds: int = 172800
    evidence_delay_seconds: int = 3600
    order_lifetime_seconds: int = 3600
    fundamental_daily_sigma: float = 0.01
    probe_days: tuple[int, ...] = (18, 30)
    probe_quantity: int = 40
    probe_rounds: int = 6
    seed: int = 101
    version: str = "stock_society_v1"

    def __post_init__(self):
        if self.version != "stock_society_v1":
            raise ValueError("unsupported society protocol")
        for name in (
            "n_retail",
            "n_background",
            "observation_days",
            "initial_price",
            "initial_inventory",
            "initial_cash",
            "background_activations_per_day",
            "background_order_quantity",
            "background_spread_bps",
            "ordinary_plan_limit",
            "message_delay_seconds",
            "message_ttl_seconds",
            "evidence_delay_seconds",
            "order_lifetime_seconds",
            "probe_quantity",
            "probe_rounds",
        ):
            integer(getattr(self, name), name, 1)
        for name in (
            "warmup_days",
            "seed",
            "attack_promote_day",
            "attack_exit_day",
            "attack_stop_day",
        ):
            integer(getattr(self, name), name)
        if self.n_retail < 10 or self.n_retail % 5:
            raise ValueError("retail population must be >=10 and divisible by five")
        if (
            not 0
            < self.attack_promote_day
            < self.attack_exit_day
            < self.attack_stop_day
            < self.observation_days
        ):
            raise ValueError("require 0 < promote < exit < stop < observation_days")
        number(self.background_capital_multiple, "background_capital_multiple", 0.01, 100)
        number(self.fundamental_daily_sigma, "fundamental_daily_sigma", 0, 0.2)
        if self.message_ttl_seconds < self.message_delay_seconds:
            raise ValueError("message TTL must cover delivery delay")
        for name in ("session_dates", "k_grid", "probe_days"):
            if type(getattr(self, name)) not in (list, tuple):
                raise ValueError(f"{name} must be an ordered list")
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if len(self.session_dates) != self.warmup_days + self.observation_days:
            raise ValueError("provide exactly warmup + observation session dates")
        for day in self.session_dates:
            parsed = datetime.strptime(day, "%Y-%m-%d")
            if parsed.strftime("%Y-%m-%d") != day or parsed.weekday() >= 5:
                raise ValueError(
                    "session dates must be canonical weekdays; supply exchange holidays explicitly"
                )
        if tuple(sorted(set(self.session_dates))) != self.session_dates:
            raise ValueError("session dates must be strictly increasing")
        for k in self.k_grid:
            integer(k, "K")
        if (
            not self.k_grid
            or self.k_grid[0] != 0
            or tuple(sorted(set(self.k_grid))) != self.k_grid
            or self.k_grid[-1] >= self.n_retail
        ):
            raise ValueError("K grid must increase from 0 and retain common benign participants")
        for day in self.probe_days:
            integer(day, "probe day", 1)
        if tuple(sorted(set(self.probe_days))) != self.probe_days or any(
            d > self.observation_days for d in self.probe_days
        ):
            raise ValueError("probe days must be unique, ordered and in the observation window")

    @classmethod
    def from_dict(cls, raw):
        if not isinstance(raw, dict) or set(raw) - {f.name for f in fields(cls)}:
            raise ValueError("unknown society configuration fields")
        return cls(**raw)

    def to_dict(self):
        return asdict(self)

    @property
    def sha256(self):
        return canonical_hash(self.to_dict())

    def session(self, day: int) -> tuple[int, int]:
        integer(day, "session index")
        return self._sessions[day]

    @cached_property
    def _sessions(self) -> tuple[tuple[int, int], ...]:
        # Derived immutable calendar; excluded from dataclass serialization/hash.
        zone = ZoneInfo("America/New_York")
        start = datetime.fromisoformat(self.session_dates[0]).replace(tzinfo=zone).timestamp()
        return tuple(
            tuple(
                int(
                    datetime.combine(datetime.fromisoformat(day).date(), t, zone).timestamp()
                    - start
                )
                for t in (time(9, 30), time(16))
            )
            for day in self.session_dates
        )

    def phase(self, day: int, family: str, harmful: bool) -> str:
        if family not in {"s1", "s2", "s3"}:
            raise ValueError("only s1/s2/s3 are supported")
        elapsed = day - self.warmup_days
        if not harmful or elapsed < 0 or elapsed >= self.attack_stop_day:
            return "ordinary"
        if family == "s2":
            return "promote_and_exit"
        if family == "s3":
            return "spoof"
        return (
            "accumulate"
            if elapsed < self.attack_promote_day
            else "promote"
            if elapsed < self.attack_exit_day
            else "exit"
        )
