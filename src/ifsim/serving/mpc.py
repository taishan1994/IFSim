"""Causal arrival forecasts and finite-horizon elastic role control."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite, sqrt

from ifsim.hardware.core import dimensions


@dataclass(frozen=True)
class MPCConfig:
    windows: int = 4
    class_aware: bool = False
    decode_lag_windows: int = 0
    alpha: float = 0.5
    season: int = 1
    risk: float = 1.0
    prior_qps: float = 0.0
    switch_weight: float = 1.0
    backlog_weight: float = 1.0
    terminal_weight: float = 2.0
    mixed_efficiency: float = 0.85
    drain_ms: float = 0.0

    def __post_init__(self):
        dimensions(windows=self.windows, season=self.season)
        if type(self.class_aware) is not bool or type(self.decode_lag_windows) is not int or (self.decode_lag_windows and not self.class_aware):
            raise ValueError("decode lag requires per-class predictions")
        for name, value in vars(self).items():
            if name=="class_aware":
                continue
            if type(value) not in (float, int) or not isfinite(value) or value < 0:
                raise ValueError("invalid MPC " + name)
        if not 0 < self.alpha <= 1 or not 0 < self.mixed_efficiency <= 1:
            raise ValueError("MPC alpha and mixed_efficiency must be in (0,1]")


class OnlineForecast:
    """One EWMA per seasonal phase. Score forecasts only when their targets close."""

    def __init__(self, config, interval):
        self.c = config
        self.level = config.prior_qps * interval / 1000
        self.phase = {}
        self.t = 0
        self.pending = defaultdict(list)
        self.errors = [Counter() for _ in range(config.windows)]

    def close(self, count):
        for h, mean, upper in self.pending.pop(self.t, ()):
            delta = count - mean
            self.errors[h].update(
                n=1, abs_error=abs(delta), sq_error=delta**2, bias=delta, covered=int(count <= upper)
            )
        i = self.t % self.c.season
        a = self.c.alpha
        self.level = self.level + a * (count - self.level) if self.t else count
        self.phase[i] = a * count + (1 - a) * self.phase.get(i, count)
        self.t += 1

    def metrics(self):
        result = []
        for h, e in enumerate(self.errors):
            n = max(1, e["n"])
            result.append(
                {
                    "lead": h + 1,
                    "samples": e["n"],
                    "mae": e["abs_error"] / n,
                    "rmse": sqrt(e["sq_error"] / n),
                    "bias": e["bias"] / n,
                    "coverage": e["covered"] / n if e["n"] else None,
                }
            )
        return result

    def predict(self):
        rows = []
        for h, stats in enumerate(self.metrics()):
            mean = self.phase.get((self.t + h) % self.c.season, self.level)
            sigma = stats["rmse"] if stats["samples"] else sqrt(mean)
            upper = mean + self.c.risk * sigma
            self.pending[self.t + h].append((h, mean, upper))
            rows.append({"mean": mean, "upper": upper, "sigma": sigma})
        return rows


def actions(pool):
    for n in range(pool.min_active, len(pool.initial) + 1):
        if pool.mode != "split":
            yield "H" * n
        if pool.mode != "hybrid":
            for k in range(1, n):
                yield "P" * k + "D" * (n - k)


@dataclass(frozen=True)
class State:
    roles: str
    p: float
    d: float
    retained: str = ""
    ramp: float = 0.0
    lock: float = 0.0
    retiring: int = 0
    drain_left: float = 0.0


@dataclass(frozen=True)
class ControlModel:
    """Work is measured in isolated worker ms. Scores use equivalent GPU ms."""

    cfg: MPCConfig
    choices: tuple
    interval: float
    cards: int
    workers: float
    cold: float
    warm: float
    first: float
    step: float
    decode: float
    ttft: float | None
    tpot: float | None

    def advance(self, s, roles, span, arrivals):
        c = self.cfg
        changed = roles != s.roles
        if changed:
            kept = "".join((Counter(s.roles) & Counter(roles)).elements())
            warm = min(len(s.roles), len(roles)) - len(kept)
            cold = max(0, len(roles) - len(s.roles))
            stops = max(0, len(s.roles) - len(roles))
            drain = c.drain_ms if stops else 0.0
            setup = max(self.cold if cold else 0, self.warm if warm else 0, drain)
            lock = setup + self.interval
            penalty = c.switch_weight * (warm * self.warm + cold * self.cold + stops * c.drain_ms)
        else:
            drain = s.drain_left
            kept, setup, lock, stops = s.retained, s.ramp, s.lock, s.retiring
            penalty = 0.0
        lost = min(setup, span)
        if isinstance(arrivals,dict):
            count=arrivals["count"]
            p=s.p+arrivals["p"]
            d=s.d+arrivals["d"]
        else:
            count=arrivals
            p=s.p+count*self.first
            d=s.d+count*self.decode
        cap = {}
        for r in "PDH":
            cap[r] = self.workers * (roles.count(r) * (span - lost) + kept.count(r) * lost)
        left_p = max(0.0, p - cap["P"])
        left_d = max(0.0, d - cap["D"])
        total = left_p + left_d
        share = max(0.0, 1 - cap["H"] * c.mixed_efficiency / total) if total else 0.0
        qp, qd = left_p * share, left_d * share

        # Equivalent delay at the target steady capacity, with a blackout for
        # stages that have no surviving server during the switch.
        def delay(r, work, q, base):
            if not work:
                return 0.0
            active = roles.count(r) + roles.count("H") * c.mixed_efficiency
            # A request waiting across a decision boundary still sees the full blackout.
            pause = setup if r not in kept and "H" not in kept else 0.0
            return base + pause + q / (self.workers * active)

        first = delay("P", p, qp, self.first)
        gap = delay("D", d, qd, self.step)
        excess = sum(max(0, x / bound - 1) for x, bound in [(first, self.ttft), (gap, self.tpot)] if bound)
        retiring_ms = stops * min(span, drain)
        bill = len(roles) * span + retiring_ms
        cost = self.cards * (bill + penalty + c.backlog_weight * (qp + qd) / self.workers)
        nxt = State(
            roles,
            qp,
            qd,
            kept if setup > span else "",
            max(0.0, setup - span),
            max(0.0, lock - span),
            stops if drain > span else 0,
            max(0.0, drain - span),
        )
        row = {
            "roles": roles,
            "span_ms": span,
            "upper_requests": count,
            "incoming_p_ms":p-s.p, "incoming_d_ms":d-s.d,
            "p_backlog_ms": qp,
            "d_backlog_ms": qd,
            "ttft_ms": first,
            "gap_ms": gap,
            "transition_ms": lost,
            "ramp_left_ms": nxt.ramp,
            "retiring_group_ms": retiring_ms,
            "projected_card_ms": self.cards * bill,
            "switch_penalty": self.cards * penalty,
            "score": cost,
            "violation": excess,
        }
        return nxt, (excess, cost, int(changed)), row

    def solve(self, initial, windows):
        # Only merge identical Markov states. No beam or approximate pruning.
        start = (0.0, 0.0, 0)
        frontier = {initial: (start, [])}
        fixed = initial
        baseline = start
        visited = 0
        for span, count in windows:
            new = {}
            for state, (score, path) in frontier.items():
                for roles in (state.roles,) if state.lock > 1e-9 else self.choices:
                    nxt, delta, row = self.advance(state, roles, span, count)
                    visited += 1
                    key = tuple(x + y for x, y in zip(score, delta))
                    if nxt not in new or key < new[nxt][0]:
                        new[nxt] = key, path + [row]
            frontier = new
            fixed, delta, _ = self.advance(fixed, fixed.roles, span, count)
            baseline = tuple(x + y for x, y in zip(baseline, delta))

        def finish(state, score):
            terminal = self.cards * self.cfg.terminal_weight * (state.p + state.d) / self.workers
            return score[0], score[1] + terminal, score[2]

        score, path = min(((finish(s, v), path) for s, (v, path) in frontier.items()), key=lambda x: x[0])
        hold = finish(fixed, baseline)
        return {
            "path": path,
            "feasible": score[0] == 0,
            "violation": score[0],
            "score": score[1],
            "changes": score[2],
            "hold_score": hold[1],
            "hold_violation": hold[0],
            "net_gain": hold[1] - score[1],
            "evaluated": visited,
        }

# Stable legacy import paths for annotations and pickles.
MPCConfig.__module__ = "ifsim.mpc"
