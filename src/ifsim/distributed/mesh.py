"""Directed links in GB/s, cut-through paths or store-and-forward hops."""

from collections import Counter, defaultdict
from ifsim.execution_engine.events import replay
from ifsim.hardware.core import positive
from ifsim.hardware.device import DEVICES


def mesh(
    result,
    model,
    options,
    reports,
    *,
    flows=(),
    links=None,
    paths=None,
    store_forward=False,
    per_node=None,
    gbs=None,
    nic_gbs=None,
    compute=(),
    include_collective=True,
):
    coll = reports.get("collective", {}) if include_collective else {}
    top = options.get("topology")
    per = (
        per_node or coll.get("per_node") or (top.per_node if top else result.plan.cards)
    )
    local = gbs or options.get("device", DEVICES["h100"]).link
    net = nic_gbs or (top.node_gbs if top else local)
    positive(per=per, local=local, net=net)
    rates = dict(links or {})
    nodes = list(compute)
    wire = Counter()
    groups = defaultdict(list)
    transfers = []
    for f in [*coll.get("flows", ()), *flows]:
        src, dst = f["src"], f["dst"]
        a, b = src // per, dst // per
        route = f.get("path", (paths or {}).get(f"{src}>{dst}"))
        if route is None:
            route = [f"tx/{src}", f"rx/{dst}"]
            if a != b:
                route[1:1] = [f"uplink/{a}", f"downlink/{b}"]
            for edge in route:
                rates.setdefault(edge, net if "link" in edge else local)
        if not route or len(set(route)) != len(route):
            raise ValueError("invalid path")
        key = f["id"]
        volume = f["bytes"]
        positive(size=volume)
        for edge in route:
            positive(rate=rates.get(edge, 0))
            wire[edge] += volume
        release = f.get("release", 0)
        deps = list(f.get("deps", ()))
        if "step" in f:
            deps.extend(groups[f["step"] - 1])
        lag = f.get("startup_us", 0) / 1000
        if lag < 0:
            raise ValueError("startup")
        if lag:
            nodes.append(dict(id=f"{key}:setup", release=release, deps=deps, ms=lag))
            deps = [nodes[-1]["id"]]
            release = 0
        hops = [[k] for k in route] if store_forward else [route]
        for j, path in enumerate(hops):
            bw = min(rates[k] for k in path)
            ident = key if j == len(hops) - 1 else f"{key}:hop{j}"
            nodes.append(
                dict(
                    id=ident,
                    ms=volume / (bw * 1e6),
                    deps=deps,
                    release=release,
                    load={k: bw / rates[k] for k in path},
                )
            )
            deps = [ident]
            release = 0
        if "step" in f:
            groups[f["step"]].append(key)
        transfers.append(
            dict(
                id=key,
                route=route,
                bytes=volume,
                kind=f.get("kind", "collective" if "step" in f else "copy"),
            )
        )
    r = replay(nodes)
    return dict(r, transfers=transfers, wire_bytes=dict(wire), link_gbs=rates)
