"""Synchronous rounds for balanced divisible collective payloads."""

from ifsim.hardware.core import dimensions, positive
from ifsim.hardware.device import DEVICES


def collective(
    result,
    model,
    options,
    reports,
    *,
    size,
    algorithm="ring",
    kind="all_reduce",
    ranks=None,
    per_node=None,
    gbs=None,
    remote_gbs=None,
    startup_us=0,
    choose=False,
):
    p = result.plan
    n = p.tp if ranks is None else ranks
    top = options.get("topology")
    local = per_node or (top.per_node if top else n)
    bw = gbs or options.get("device", DEVICES["h100"]).link
    remote = remote_gbs or (top.gpu_gbs if top else bw)
    dimensions(ranks=n, per_node=local, size=size)
    positive(local=bw, remote=remote)
    if startup_us < 0:
        raise ValueError("startup")
    if choose:
        candidates = [
            collective(
                result,
                model,
                options,
                reports,
                size=size,
                algorithm=a,
                kind=kind,
                ranks=n,
                per_node=local,
                gbs=bw,
                remote_gbs=remote,
                startup_us=startup_us,
            )
            for a in (
                ["ring", "tree"] + (["hierarchical"] if n % local == 0 else [])
                if kind == "all_reduce"
                else ["ring"]
            )
        ]
        return dict(
            min(candidates, key=lambda r: r["ms"]),
            alternatives={r["algorithm"]: r["ms"] for r in candidates},
        )
    rounds = []

    def ring(groups, phases):
        count = len(groups[0])
        for _ in range(phases * (count - 1)):
            rounds.append(
                [
                    (x, g[(i + 1) % count], size / count)
                    for g in groups
                    for i, x in enumerate(g)
                ]
            )

    def tree(groups):
        steps = []
        d = 1
        while d < len(groups[0]):
            steps.append(
                [
                    (g[i + d], g[i], size)
                    for g in groups
                    for i in range(0, len(g) - d, 2 * d)
                ]
            )
            d *= 2
        return steps

    group = [list(range(n))]
    if kind == "all_to_all" and algorithm == "ring":
        for j in range(1, n):
            rounds.append([(i, (i + j) % n, size / n) for i in range(n)])
    elif algorithm == "ring" and kind in ("all_reduce", "all_gather", "reduce_scatter"):
        ring(group, 2 if kind == "all_reduce" else 1)
    elif kind == "all_reduce" and algorithm in ("tree", "hierarchical"):
        if algorithm == "tree":
            up = tree(group)
        else:
            if n % local:
                raise ValueError("equal nodes required")
            up = tree([list(range(i, i + local)) for i in range(0, n, local)]) + tree(
                [list(range(0, n, local))]
            )
        rounds = up + [[(b, a, v) for a, b, v in step] for step in reversed(up)]
    else:
        raise ValueError("unknown collective algorithm or kind")
    flows = []
    elapsed = 0
    for step, links in enumerate(rounds):
        times = []
        for src, dst, volume in links:
            off = src // local != dst // local
            ms = startup_us / 1000 + volume / ((remote if off else bw) * 1e6)
            flows.append(
                dict(
                    id=f"c{step}/{src}/{dst}",
                    step=step,
                    src=src,
                    dst=dst,
                    bytes=volume,
                    remote=off,
                    ms=ms,
                    startup_us=startup_us,
                )
            )
            times.append(ms)
        elapsed += max(times)
    return dict(
        ms=elapsed,
        rounds=len(rounds),
        flows=flows,
        algorithm=algorithm,
        wire_bytes=sum(f["bytes"] for f in flows),
        per_node=local,
    )
