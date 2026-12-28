"""Route selection for concurrent transfers over a directed fabric."""

from itertools import product
from math import isfinite

from ifsim.hardware.core import dimensions, positive
from ifsim.execution_engine.accounting import charge
from ifsim.execution_engine.graph import schedule


def route(links, flows):
    for bw in links.values():
        positive(bandwidth=bw)
    choices = []
    for f in flows:
        dimensions(payload=f["bytes"])
        paths = f["paths"]
        if not paths or any(
            not p or len(set(p)) != len(p) or set(p) - links.keys() for p in paths
        ):
            raise ValueError("expected known simple paths")
        choices.append(paths)
    best = None
    for assignment in product(*choices):
        nodes = []
        volume = {}
        for f, path in zip(flows, assignment):
            rate = min(links[k] for k in path)
            duration = f["bytes"] / (rate * 1e6)
            lag = f.get("startup_us", 0) / 1000
            if not isfinite(lag) or lag < 0:
                raise ValueError("invalid startup")
            deps = f.get("deps", [])
            arrival=f.get("arrival_ms",0)
            if arrival<0 or not isfinite(arrival):
                raise ValueError("invalid flow arrival")
            if arrival:
                gate=f["id"]+"#arrival"
                nodes.append(dict(id=gate,ms=arrival))
                deps=[*deps,gate]
            if lag:
                key = f["id"] + "#setup"
                nodes.append({"id": key, "ms": lag, "deps": deps})
                deps = [key]
            nodes.append(
                {
                    "id": f["id"],
                    "ms": duration,
                    "load": {k: rate / links[k] for k in path},
                    "deps": deps,
                    "stream": f.get("stream"),
                }
            )
            for k in path:
                volume[k] = volume.get(k, 0) + f["bytes"]
        result = schedule(nodes)
        if best is None or result["ms"] < best["ms"]:
            best = dict(
                **result,
                paths=dict(zip([f["id"] for f in flows], assignment)),
                link_bytes=volume,
            )
    return best


def apply(r, m, o, links, flows, phase="prefill", replace_ops=()):
    if phase not in ("prefill", "decode"):
        raise ValueError("invalid phase")
    ledger = getattr(r, phase + "_ms")
    if set(replace_ops) - ledger.keys():
        raise ValueError("unknown communication entry")
    result = route(links, flows)
    delta = result["ms"] - sum(ledger[k] for k in set(replace_ops))
    return charge(
        r, o, "network", result, **{"pre" if phase == "prefill" else "dec": delta}
    )
