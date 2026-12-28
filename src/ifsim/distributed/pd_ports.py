"""Physical NIC and node constraints for the existing PD event loop."""

from collections import Counter


def add_ports(demand, capacity, unit, side, worker, gpu, portion):
    top = unit.topology
    if not top or not unit.network:
        return
    idx = worker * unit.plan.cards + gpu
    for kind, slot, bw in (
        ("gpu", idx, top.gpu_gbs),
        ("node", idx // top.per_node, top.node_gbs),
    ):
        key = ("pd_port", side, kind, slot)
        capacity[key] = bw * unit.network_rate * 1e6
        demand[key] = demand.get(key, 0) + portion


def port_keys(unit, side, worker, active):
    if not getattr(unit, "network", None) or unit.topology is None:
        return set()
    lo = worker * unit.plan.cards
    hi = lo + unit.plan.cards

    def inside(key):
        width = unit.topology.per_node if key[2] == "node" else 1
        return key[1] == side and key[3] * width < hi and (key[3] + 1) * width > lo

    return {key for key in active if inside(key)}


def demands(keys, unit, worker, stage, kernel, scale):
    width = unit.plan.cards // unit.plan.pp
    source = worker * unit.plan.cards + stage * width
    for key in keys:
        if isinstance(key, str) and key.startswith("path/"):
            amount = getattr(kernel, "path_bytes", {}).get(key, 0.)
        elif key[0] == "pd_port":
            if not kernel.remote:
                continue
            step = unit.topology.per_node if key[2] == "node" else 1
            n = max(
                0, min(source + width, (key[3] + 1) * step) - max(source, key[3] * step)
            )
            amount = n * kernel.remote
        else:
            amount = kernel.hbm if key[2] // width == stage else 0
        if amount:
            yield key, amount / (kernel.ms * scale)


def budgets(clocks, capacities, share):
    # An uplink may be shared by more than one active compute stream.
    total = Counter()
    for clock in clocks.values():
        for k, v in clock.keys:
            total[k] += v
    residual = capacities.copy()
    if share is not None:
        for key, volume in total.items():
            residual[key] -= min(volume, capacities[key] * (1 - share))
    return total, residual
