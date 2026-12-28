"""Sweep the union of EP kernel boundaries in nominal stage time."""
import itertools


def intervals(programs, stage, overhead=0, occupancy=False):
    events = {}
    for rank, program in enumerate(programs):
        t = 0
        for s, layer, k in program:
            if s != stage or k.ms <= 0:
                continue
            grid = k.cta or {}
            slots = grid.get("slots") if occupancy else None
            waves = grid.get("waves", 1)
            fill = grid["tail_ctas"] / slots if slots else float(bool(k.hbm or not (k.local or k.remote)))
            if k.name in ("sample_feedback", "encoder_wait"):
                fill = 0.
            events.setdefault(t, {})[rank] = (layer, k, 1. if waves > 1 and slots else fill)
            if slots and waves > 1 and fill < 1:
                events.setdefault(t + k.ms * (waves - 1) / waves, {})[rank] = (layer, k, fill)
            t += k.ms
            events.setdefault(t, {})[rank] = None
    if overhead:
        yield overhead, {}, ["cuda_submit"]
    active = {}
    edges = sorted(events)
    for start, end in itertools.pairwise(edges):
        active.update(events[start])
        load = {}
        names = []
        for rank, item in active.items():
            if item:
                layer, k, share = item
                names.append(f"{rank}/{layer}/{k.name}")
                load[rank] = tuple(v / k.ms for v in (k.hbm, k.local, k.remote))
                if occupancy:
                    wires = {k0: n/k.ms for k0, n in getattr(k, "path_bytes", {}).items()}
                    load[rank] += (share, wires)
        yield end - start, load, names


def price(programs, stage, dma, d, overhead=0, cuda=None):
    result = []
    precise = bool(getattr(dma, "timeline", None))
    for duration, load, names in intervals(programs, stage, overhead, precise):
        traffic = [
            [(0, 0, 0)] * stage + [load.get(i, (0, 0, 0))[:3]] for i in range(len(programs))
        ]
        demand = dma.demand(d, stage, 1, traffic)
        if precise:
            if any(s.endswith("/sample_feedback") for s in names):
                demand[f"host/{d}"] = 1.
            if names == ["cuda_submit"]:
                demand[f"host/{d}"] = 1.
                if cuda:
                    names = ["graph_capture" if cuda["captured"] else cuda["mode"] + "_submit"]
            for rank, (_, _, _, share, wires) in load.items():
                if wires:
                    from ifsim.planner.integration import current
                    rates = dict(current().network.links)
                    for key, rate in wires.items():
                        # A grouped collective appears on each rank's critical path.
                        demand[key] = max(demand.get(key, 0), min(1., rate/(rates[key[5:]] * 1e6)))
                if share:
                    demand[f"sm/{dma.fabric.group(d, rank, stage)}"] = share
        result.append((duration, demand, names))
    return result
