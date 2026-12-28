"""Measure synthetic GPU residency directly on the PD event calendar."""

from collections import Counter
from contextvars import ContextVar

recording = ContextVar("ifsim_per_card_meter", default=False)


def device_name(device):
    from ifsim.hardware.device import DEVICES

    if isinstance(device, str):
        device = DEVICES[device]
    names = [k for k, v in DEVICES.items() if v == device]
    if not names:
        from dataclasses import replace
        names = [k for k,v in DEVICES.items() if replace(v,bandwidth=device.bandwidth)==device]
    return min(names, key=len) if names else "custom"


class Meter:
    def __init__(self, p, d, np, nd, pooled, service, spec, start):
        self.groups = [("P", p, np), ("D", d, nd)]
        self.service, self.spec, self.start = service, spec, start
        self.shared = pooled or p is d
        if self.shared:
            self.groups = [("pool", p, np)]
        self.table = {}
        for role, unit, count in self.groups:
            for w in range(count):
                for rank in range(unit.plan.cards):
                    self.table[role, w, rank] = Counter(
                        busy=0.0, loading=0.0, idle=0.0, off=0.0, transfer=0.0
                    )

    def tick(self, now, dt, clocks, flows):
        dt = now + dt - max(self.start, now)
        if dt <= 0:
            return
        ctrl, spec = self.service, self.spec
        copying = {
            k
            for flow in flows
            for k in flow[2]
            if isinstance(k, tuple) and len(k) == 3 and k[0] in ("read", "write")
        }
        # A Draft handoff occupies the target endpoint even when the
        # message uses a logical path with no explicit HBM resource.
        remote = {f[0]["target"] for f in spec.transfers} if spec else set()
        for role, unit, count in self.groups:
            for w in range(count):
                leased, cold = True, False
                if ctrl:
                    if self.shared:
                        g = w // ctrl.dp
                        leased = ctrl.roles[g] != "-" or g in ctrl.pending
                        cold = g in ctrl.pending and ctrl.pending[g][2] != "drain"
                    else:
                        key = role, w
                        cold = key in ctrl.cold or key in ctrl.boot
                        leased = cold or key in ctrl.ready or key in ctrl.retiring
                work = Counter()
                for side in (
                    ("read", "write")
                    if role == "pool"
                    else ("read",)
                    if role == "P"
                    else ("write",)
                ):
                    clock = clocks.get((side, w))
                    if not clock:
                        continue
                    if not clock.program or unit.plan.pp == 1:
                        work.update({i: dt for i in range(unit.plan.pp)})
                        continue
                    left = clock.progress
                    right = left + dt * clock.speed
                    at = clock.overhead
                    for (stage, _, _), end in zip(clock.program, clock.ends):
                        work[stage] += (
                            max(0.0, min(right, end) - max(left, at)) / clock.speed
                        )
                        at = end
                if (
                    role != "P"
                    and spec
                    and not spec.cards
                    and spec.busy.get(w, 0) > now
                ):
                    work[unit.plan.pp - 1] = dt
                for rank in range(unit.plan.cards):
                    tx = (role != "D" and ("read", w, rank) in copying) or (
                        role != "P" and ("write", w, rank) in copying
                    )
                    stage = rank // (unit.plan.cards // unit.plan.pp)
                    tx = tx or (
                        role != "P" and w in remote and stage == unit.plan.pp - 1
                    )
                    state = (
                        "off"
                        if not leased
                        else "loading"
                        if cold
                        else "transfer"
                        if tx
                        else "idle"
                    )
                    busy = min(work[stage], dt)
                    row = self.table[role, w, rank]
                    row["busy"] += busy
                    row[state] += dt - busy

    def report(self, now):
        result = []
        names = {r: device_name(u.device) for r, u, n in self.groups}
        for (role, w, k), v in self.table.items():
            result.append(
                dict(role=role, device=names[role], worker=w, rank=k, ms=dict(v))
            )
        return dict(span_ms=now - self.start, cards=result)
