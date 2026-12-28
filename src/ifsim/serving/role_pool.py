"""Fixed GPU groups, predictive provisioning and coordinated role transitions."""

from collections import Counter
from dataclasses import replace
from math import ceil, inf

from ifsim.hardware.device import DEVICES
from ifsim.distributed.plan import Plan
from ifsim.serving.elastic import Gateway
from ifsim.serving.joint_cache import unfinished
from ifsim.serving.mpc import ControlModel, OnlineForecast, State, actions
from ifsim.serving.pd import EPS
from ifsim.serving.schedule import Incompatible
from ifsim.serving.traffic import PDScaling


def physical_layout(pd, plan, device, topology, options, cfg):
    def resolve(x):
        return DEVICES[x] if isinstance(x, str) else x

    if (
        resolve(pd.prefill_device) != resolve(device)
        or pd.prefill_plan not in (Plan(), plan)
        or pd.prefill_hourly != pd.decode_hourly
        or pd.prefill_topology not in (None, topology)
        or pd.prefill_profile not in (None, options.get("execution_profile"))
    ):
        raise Incompatible("role pool needs one device, Plan, topology, profile and price")
    if pd.prefill_instances != 1 or pd.decode_instances != 1:
        raise ValueError("role_pool.initial replaces separate instance counts")
    cards = len(cfg.role_pool.initial) * plan.cards
    if (
        pd.inventory is not None
        and sum(n for k, n in pd.inventory.items() if resolve(k) == resolve(device)) < cards
    ):
        raise Incompatible("insufficient physical inventory")
    if (
        pd.budget_per_hour is not None
        and cards * (pd.decode_hourly or cfg.gpu_hourly) > pd.budget_per_hour + EPS
    ):
        raise Incompatible("role pool exceeds budget")
    return replace(
        pd, prefill_plan=plan, prefill_topology=topology, prefill_profile=options.get("execution_profile")
    )


def expected(cfg, start, end):
    """Integral of the configured intensity. Never read a sampled future arrival."""

    def mass(t):
        if cfg.arrivals != "burst":
            return t
        period, high, extra = cfg.burst_period_ms, cfg.burst_fraction, cfg.burst_multiplier - 1
        cycles, offset = divmod(t, period)
        return cycles * period + (offset + extra * min(offset, high * period)) / (1 + high * extra)

    return (mass(end) - mass(start)) * cfg.qps / 1000


class RoleGateway(Gateway):
    def bind(self, *args):
        super().bind(*args)
        self.pool = c = self.cfg.role_pool
        self.rule = PDScaling(migrate=c.migrate, warm_blocks=c.warm_blocks)
        self.roles = list(c.initial)
        self.dp = self.pd.prefill_plan.dp
        self.cards = self.pd.prefill_plan.cards
        self.pending = {}
        self.history = []
        if c.mpc:
            self.forecaster = OnlineForecast(c.mpc, self.cfg.scale_interval_ms)
            self.observations = Counter()
            self.classes={}
            self.shapes={}
            if c.mpc.class_aware:
                total=sum(t.share for t in self.cfg.tenants)
                for t in self.cfg.tenants:
                    prior=replace(c.mpc,prior_qps=c.mpc.prior_qps*t.share/total)
                    self.classes[t.name]=OnlineForecast(prior,self.cfg.scale_interval_ms)
                    self.shapes[t.name]=[v if isinstance(v,int) else base for v,base in zip((t.prompt,t.output),self.shape)]
            self.decisions = []
            self.control = None
        self.ready.clear()
        for g, r in enumerate(self.roles):
            self.enable(g, r)
        self.locations()
        self.snapshot()
        self.hold = 0
        self.totals.update(
            {
                "peak_cards": 0,
                "switches": 0,
                "reused_bytes": 0,
                "switch_group_ms": 0,
                "mixed_rounds": 0,
                "forecast_starts": 0,
                "H_card_ms": 0,
            }
        )

    def snapshot(self):
        self.history.append(
            {
                "at_ms": self.now,
                "roles": "".join("*" if g in self.pending else r for g, r in enumerate(self.roles)),
            }
        )

    def workers(self, g):
        return range(g * self.dp, (g + 1) * self.dp)

    def enable(self, g, r):
        for i in self.workers(g):
            for side in "PD" if r == "H" else r:
                if side != "-":
                    self.ready.add((side, i))

    def hybrid(self, i):
        return self.roles[i // self.dp] == "H"

    def pair(self, a, b):
        return a == b if self.hybrid(a[0]) else not self.hybrid(b[0])

    def available(self, side, i, j, live, rank=0):
        if self.hybrid(i):
            live = {x for x in self.live["P"][i] if x.pr == rank}
            live.update(x for x in self.live["D"][i] if x.dr == rank)
            side = "D"
        return super().available(side, i, j, live)

    def arrive(self, j):
        if self.pool.mpc:
            window = int((j.arrival + EPS) / self.cfg.scale_interval_ms)
            self.observations[window] += 1
            if self.classes:
                name=self.owners[j.req.id]
                self.observations[window,name]+=1
                self.learn(name,0,j.req.prompt)
        super().arrive(j)

    def learn(self,name,index,length):
        a=self.pool.mpc.alpha
        self.shapes[name][index]+=a*(length-self.shapes[name][index])

    def done(self,k):
        if self.pool.mpc and self.classes:
            self.learn(self.owners[k],1,self.jobs[k].req.output)
        super().done(k)

    def plan_windows(self, waiting, forecast):
        c = self.pool.mpc
        dt = self.cfg.scale_interval_ms
        if self.control is None:
            first, step = self.solo(self.shape[0])
            weight = sum(self.weights["P"]) * self.dp
            rate = min(self.cfg.storage_gbs, self.cfg.host_gbs * self.dp, self.f.t.pcie_gbs) * 1e6
            load = weight / rate
            cold = self.cfg.startup_ms + load
            warm = c.drain_ms + self.pool.switch_ms + load * (1 - self.pool.reuse_fraction)
            self.control = ControlModel(
                c,
                tuple(actions(self.pool)),
                dt,
                self.cards,
                self.dp * self.pool.utilization,
                cold,
                warm,
                first,
                step,
                step * (self.shape[1] - 1),
                *self.slo,
            )
        # Boundary arrivals are already included in the current workload.
        observed = self.observations[self.forecaster.t]
        windows = []
        for h, pred in enumerate(forecast):
            span = min(dt, self.cfg.horizon - self.now - h * dt)
            if span <= EPS:
                break
            upper = pred["upper"] * span / dt
            windows.append((span, max(0.0, upper - observed) if not h else upper))
        p, d, _ = self.demand(waiting)
        if self.classes:
            future=[dict(count=0.,p=0.,d=0.) for _ in windows]
            costs={name:self.solo(max(1,round(shape[0]))) for name,shape in self.shapes.items()}
            self.control=replace(self.control,first=max(a for a,b in costs.values()),step=max(b for a,b in costs.values()))
            for h,(span,_) in enumerate(windows):
                for name,(a,b) in costs.items():
                    known=0 if h else self.observations[self.forecaster.t,name]
                    count=max(0.,self.class_forecasts[name][h]["upper"]*span/dt-known)
                    future[h]["count"]+=count
                    future[h]["p"]+=count*a
                    target=min(h+c.decode_lag_windows,len(windows)-1)
                    future[target]["d"]+=count*b*(self.shapes[name][1]-1)
            windows=[(span,work) for (span,_),work in zip(windows,future)]
        current = "".join(r * self.roles.count(r) for r in "PDH")
        decision = self.control.solve(State(current, p, d), windows)
        decision.update(
            observed_requests=observed,
            at_ms=self.now,
            source=current,
            forecast=forecast[: len(windows)],
            p_ms=p,
            d_ms=d,
        )
        if self.classes:
            decision.update(class_shapes={k:list(v) for k,v in self.shapes.items()},class_forecasts=self.class_forecasts)
        self.decisions.append(decision)
        target = decision["path"][0]["roles"]
        if self.review:
            target = self.review.decide(self,target,self.control.choices,
                [w["count"] if self.classes else w for _,w in windows])
            decision.update(reviewed_target=target,reviewed_chunk=self.chunk)
        self.event(
            "mpc", source=current, target=target, feasible=decision["feasible"], net_gain=decision["net_gain"]
        )
        self.apply_roles(target, waiting, p, d, windows[0][1]["count"] if self.classes else windows[0][1])

    def demand(self, waiting):
        p = d = 0.0
        jobs = dict.fromkeys(waiting)
        for rows in self.live.values():
            for live in rows:
                jobs.update(dict.fromkeys(live))
        for j in jobs:
            a, b = self.solo(j.req.prompt)
            if j.first is None:
                p += a * (1 - j.history / j.req.prompt)
            length = self.review.length(self,j.req) if self.review else j.req.predicted_output or j.req.output
            d += b * max(0, length - max(1, j.generated))
        for q in self.queues.values():
            for r, _, _ in q:
                a, b = self.solo(r.prompt)
                p += a
                length = self.review.length(self,r) if self.review else r.predicted_output or r.output
                d += b * (length - 1)
        end = min(self.cfg.horizon, self.now + self.pool.forecast_ms)
        count = expected(self.cfg, self.now, end)
        if count:
            a, b = self.solo(self.shape[0])
            equivalent = count * min(1, self.cfg.scale_interval_ms / (end - self.now))
            p += equivalent * a
            d += equivalent * b * (self.shape[1] - 1)
        return p, d, count

    def scale(self, waiting):
        c = self.pool
        self.tick = self.now + self.cfg.scale_interval_ms
        if self.forced is not None:
            from .review import apply
            target = apply(self,self.forced)
            if target and not self.pending and self.now+EPS >= self.hold:
                self.apply_roles(target,waiting,0.,0.,0.)
            if self.now+EPS>=self.cfg.horizon:
                self.tick = inf
            return
        if c.mpc and EPS < self.now <= self.cfg.horizon + EPS:
            t = self.forecaster.t
            self.forecaster.close(self.observations.pop(t, 0))
            for name,f in self.classes.items():
                f.close(self.observations.pop((t,name),0))
        if self.now + EPS >= self.cfg.horizon or c.mode == "static":
            self.tick = inf
            return
        if c.mpc:
            forecast = self.forecaster.predict()
            self.class_forecasts={name:f.predict() for name,f in self.classes.items()}
            if not self.pending and self.now + EPS >= self.hold:
                self.plan_windows(waiting, forecast)
            return
        if self.pending or self.now + EPS < self.hold:
            return
        p, d, count = self.demand(waiting)
        capacity = self.dp * c.utilization * self.cfg.scale_interval_ms
        n = min(len(self.roles), max(c.min_active, ceil((p + d) / capacity)))
        if c.mode == "split":
            n = max(n, 2)
        active = len(self.roles) - self.roles.count("-")
        if n < active:
            if self.now - self.low.setdefault("pool", self.now) + EPS < self.cfg.idle_ms:
                n = active
        else:
            self.low.clear()
        if c.mode == "split" or (c.mode == "auto" and n >= max(2, c.split_at)):
            k = min(range(1, n), key=lambda x: (max(p / x, d / (n - x)), abs(x - self.roles.count("P"))))
            wanted = "P" * k + "D" * (n - k)
        else:
            wanted = "H" * n
        self.apply_roles(wanted, waiting, p, d, count)

    def apply_roles(self, wanted, waiting, p, d, count):
        need = Counter(wanted + "-" * (len(self.roles) - len(wanted)))
        # Preserve groups already in the required role, preferring busy ones.
        changed = []

        def load(g):
            return sum(len(v[i]) for v in self.live.values() for i in self.workers(g))

        for g in sorted(range(len(self.roles)), key=load, reverse=True):
            r = self.roles[g]
            if need[r]:
                need[r] -= 1
            else:
                changed.append(g)
        if not changed:
            return
        self.low.clear()
        for g, r in zip(changed, need.elements()):
            self.pending[g] = (r, self.now, "drain")
            for i in self.workers(g):
                for side in "PD":
                    self.ready.discard((side, i))
            if self.roles[g] == "-":
                self.scale_counts["starts"] += 1
                self.totals["forecast_starts"] += int(count > 0 and not self.queued() and not waiting)
            elif r != "-":
                self.totals["switches"] += 1
            self.event("role_change", group=g, source=self.roles[g], target=r, forecast=count, p_ms=p, d_ms=d)
        self.locations()
        self.snapshot()

    def drained(self, g, new):
        workers = self.workers(g)
        if self.roles[g] == "D":
            for i in workers:
                self.move_decode(i)
        if any(v[i] for v in self.live.values() for i in workers):
            return False
        if any(j.p in workers and j.req.generated_ids for v in self.live["D"] for j in v):
            return False
        if any(
            isinstance(k, tuple) and k[0] in ("read", "write") and k[1] in workers
            for task in self.f.tasks
            for k in task.demand
        ):
            return False
        s = self.store
        sites = [(i, r) for i in workers for r in range(s.ep)]
        if any(e.pins or unfinished(s.pending.get(e, ())) for loc in sites for e in s.sites[loc].values()):
            return False
        if new in "PH":
            return True
        for loc in sites:
            blocks = s.sites[loc]
            if self.rule.migrate and blocks and loc not in self.flushed and s.locations:
                self.flushed.add(loc)
                dst = min(s.locations, key=lambda x: len(s.sites[x]))
                if self.copy(loc, dst, "handoff", len(blocks)):
                    return False
            self.totals["retired_blocks"] += len(blocks)
            for e in blocks.values():
                s.pending.pop(e, None)
            blocks.clear()
            self.flushed.discard(loc)
        return True

    def progress(self):
        for g, (new, start, phase) in list(self.pending.items()):
            old = self.roles[g]
            side = "D" if new == "D" else "P"
            keys = [(side, i) for i in self.workers(g)]
            if phase == "drain":
                if not self.drained(g, new):
                    continue
                for unit in self.units.values():
                    for _, i in keys:
                        unit.graphs.pop(i, None)
                        unit.steps.pop(i, None)
                        unit.pools.pop(i, None)
                delay = self.cfg.startup_ms if old == "-" else self.pool.switch_ms if new != "-" else 0
                self.cold[g] = self.now + delay
                self.pending[g] = (new, start, "setup")
                phase = "setup"
            if phase == "setup":
                if self.cold[g] > self.now + EPS:
                    continue
                del self.cold[g]
                if new != "-":
                    reuse = 0 if old == "-" else self.pool.reuse_fraction
                    for key in keys:
                        size = sum(self.weights[side])
                        self.totals["reused_bytes"] += size - ceil(size * (1 - reuse))
                        if reuse < 1:
                            self.load(key, 1 - reuse)
                self.pending[g] = (new, start, "load")
            if any(k in self.boot and self.boot[k].end is None for k in keys):
                continue
            for _, i in keys:
                self.boot.pop((side, i), None)
                if new in "PH" and self.rule.warm_blocks:
                    left = self.rule.warm_blocks
                    for src in self.store.locations:
                        if not left:
                            break
                        left -= self.copy(src, (i, src[1]), "warm", left)
            self.roles[g] = new
            self.enable(g, new)
            self.locations()
            del self.pending[g]
            self.scale_counts["stops"] += int(new == "-")
            if old != "-" and new != "-":
                self.totals["switch_group_ms"] += self.now - start
            self.event("role_ready", group=g, role=new, elapsed_ms=self.now - start)
            self.snapshot()
            self.hold = self.now + self.cfg.scale_interval_ms

    def update(self, waiting, n):
        self.settle_moves()
        self.expire()
        while self.deadlines and self.deadlines[0] <= self.now + EPS:
            self.deadlines.popleft()
        if self.now + EPS >= self.tick:
            self.scale(waiting)
        self.progress()
        self.finished = (
            not self.pending and n + self.skip == len(self.graph.trace) and self.now + EPS >= self.cfg.horizon
        )

    def advance(self, dt):
        count = 0
        for g, r in enumerate(self.roles):
            if g in self.pending:
                r = "transition"
            if r == "-":
                continue
            count += 1
            self.totals[r + "_card_ms"] += dt * self.cards
        self.peak_workers = max(self.peak_workers, count * self.dp)
        for r in "PDH":
            n = sum(role == r and g not in self.pending for g, role in enumerate(self.roles))
            self.totals[r + "_peak"] = max(self.totals[r + "_peak"], n * self.dp)
        self.totals["peak_cards"] = max(self.totals["peak_cards"], count * self.cards)
        self.card_ms += dt * self.cards * count
        self.cost = self.card_ms * self.pd.decode_hourly / 3600000
        self.account_queue(dt)

    def result(self, *args):
        result = super().result(*args)
        if self.pool.mpc:
            result.update(
                class_errors={name:f.metrics() for name,f in self.classes.items()},
                mpc_decisions=self.decisions,
                forecast_errors=self.forecaster.metrics(),
                mpc_infeasible=sum(not x["feasible"] for x in self.decisions),
            )
        result.update(role_history=self.history, final_roles="".join(self.roles))
        return result
