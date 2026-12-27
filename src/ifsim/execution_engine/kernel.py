"""Sweep the union of EP kernel boundaries in nominal stage time."""
import itertools


def intervals(programs, stage, overhead=0):
    events = {}
    for rank, program in enumerate(programs):
        t = 0
        for s, layer, k in program:
            if s != stage or k.ms <= 0:
                continue
            events.setdefault(t, {})[rank] = (layer, k)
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
                layer, k = item
                names.append(f"{rank}/{layer}/{k.name}")
                load[rank] = tuple(v / k.ms for v in (k.hbm, k.local, k.remote))
        yield end - start, load, names


def price(programs, stage, dma, d, overhead=0):
    result = []
    for duration, load, names in intervals(programs, stage, overhead):
        traffic = [
            [(0, 0, 0)] * stage + [load.get(i, (0, 0, 0))] for i in range(len(programs))
        ]
        demand = dma.demand(d, stage, 1, traffic)
        result.append((duration, demand, names))
    return result
