"""Map phase collectives to strided physical ranks, synchronous rounds and links."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, log2
from types import SimpleNamespace

from .rounds import collective
from .mesh import mesh
from .context_layout import hidden_ms


@dataclass(frozen=True)
class Quote:
    ms: float
    local: float
    remote: float
    algorithm: str
    rounds: int
    flows: int
    busiest: str
    wire: float
    paths: tuple = ()


def _groups(p, top, name):
    tp, cp = top.strides(p) if top else (1, p.tp)
    if name in ("combine", "dispatch"):
        return p.ep, p.tp * p.prefill_ranks, "all_to_all"
    if name.startswith("dcp_"):
        return p.dcp, tp, "all_gather"
    if name.startswith("pcp_"):
        return p.pcp, cp * p.cp, "all_gather"
    if name in ("cp_partial_gather", "cp_topk_gather"):
        return p.cp, cp, "all_gather"
    if name.startswith(("cp_", "gdn_", "ulysses_")):
        return (
            p.prefill_ranks,
            cp,
            "all_to_all" if name.startswith("ulysses_") else "all_gather",
        )
    return p.tp, tp, "all_reduce" if name.endswith("_reduce") else "all_gather"


def _replay(p, top, bw, cfg, alg, batches, width, family="tp"):
    from .paths import path as directed
    accounting = Counter()
    # Each phase is synchronized. Only communication at the same step shares ports.
    mock = SimpleNamespace(plan=p)
    per = top.per_node if top else p.cards
    bw *= 1 - cfg.link_reserved
    gpu = (top.gpu_gbs if top else bw) * (1 - cfg.nic_reserved)
    nic = (top.node_gbs if top else bw) * (1 - cfg.nic_reserved)
    rates = {}
    usage = Counter()
    local = remote = elapsed = 0.0
    count = rounds = 0
    for batch in batches:
        flows = []
        for a, b, size in batch:
            same = a // per == b // per
            if same:
                local += size
                path = [(f"tx/{a}", bw), (f"rx/{b}", bw)]
            else:
                remote += size
                path = [
                    (f"inject/{a}", gpu),
                    (f"up/{a // per}", nic),
                    (f"down/{b // per}", nic),
                    (f"eject/{b}", gpu),
                ]
            for key, gbs in directed(cfg, family, a, b):
                path.append((key, gbs))
                accounting[key] += size
            for link, rate in path:
                rates[link] = rate
                usage[link] += size / rate
            flows.append(
                dict(src=a, dst=b, id=str(count), bytes=size, path=[x for x, _ in path])
            )
            count += 1
        if flows:
            elapsed += (
                cfg.startup_us / 1000
                + mesh(
                    mock,
                    None,
                    {},
                    {},
                    links=rates,
                    flows=flows,
                    store_forward=cfg.store_forward,
                )["ms"]
            )
            rounds += 1
    return Quote(
        elapsed,
        local / width,
        remote / width,
        alg,
        rounds,
        count,
        max(usage, key=usage.get, default=""),
        local + remote,
        tuple(accounting.items()),
    )


@lru_cache(maxsize=4096)
def quote(p, top, bw, cfg, stage, name, amount, hop=0):
    from .paths import family
    width = p.tp * p.prefill_ranks * p.ep
    base = stage * width
    if name == "pipeline":
        return _replay(
            p,
            top,
            bw,
            cfg,
            "p2p",
            [[(base + i, base + i + width, amount) for i in range(width)]],
            width, "pp",
        )
    n, stride, kind = _groups(p, top, name)
    if n <= 1:
        raise ValueError(f"{name} has no peer")
    starts = [base + i for i in range(width) if (i // stride) % n == 0]
    if name.startswith("gdn_"):
        if name == "gdn_handoff":
            edges = [[(hop, hop + 1, amount)]]
        else:
            edges = []
            for i in range(ceil(log2(n))):
                # The final shard holds the output state.
                edges.append(
                    [
                        (n - 1 - j, n - 1 - j - 2**i, amount / ceil(log2(n)))
                        for j in range(min(2**i, n - 2**i))
                    ]
                )
        return _replay(
            p,
            top,
            bw,
            cfg,
            name,
            [
                [(s + i * stride, s + j * stride, z) for s in starts for i, j, z in row]
                for row in edges
            ],
            len(starts), "cp",
        )
    local = min(n, max(1, top.per_node // stride)) if top else n
    algs = ("ring",)
    if kind == "all_reduce":
        algs = (
            ("ring", "tree", "hierarchical")
            if cfg.algorithm == "auto"
            else (cfg.algorithm,)
        )
    logical = amount * n / ((n - 1) * (2 if kind == "all_reduce" else 1))
    choices = []
    for alg in algs:
        if alg == "hierarchical" and n % local:
            if cfg.algorithm == "auto":
                continue
            from ifsim.serving.schedule import Incompatible

            raise Incompatible("hierarchical collective requires equally sized groups")
        r = collective(
            SimpleNamespace(plan=p),
            None,
            {},
            {},
            size=1,
            algorithm=alg,
            kind=kind,
            ranks=n,
            per_node=local,
        )
        batches = defaultdict(list)
        for f in r["flows"]:
            for s in starts:
                batches[f["step"]].append(
                    (s + f["src"] * stride, s + f["dst"] * stride, f["bytes"] * logical)
                )
        choices.append(_replay(p, top, bw, cfg, alg, batches.values(), width, family(name)))
    return min(choices, key=lambda c: c.ms)


@lru_cache(maxsize=2048)
def expert_quote(p, top, bw, cfg, flow, size, reverse):
    lanes = p.tp * p.prefill_ranks
    edges = []
    for i, row in enumerate(flow):
        for j, count in enumerate(row):
            if i != j and count:
                a, b = (j, i) if reverse else (i, j)
                edges.extend(
                    (a * lanes + k, b * lanes + k, count * size) for k in range(lanes)
                )
    return _replay(p, top, bw, cfg, "routed", [edges], lanes * p.ep, "ep")


def exchange_bill(x, plan, exchange, topology):
    """Network bytes count one send per directed edge. Loopback stays local."""
    chunk, detail, size = exchange
    name = x.op.name
    lanes = plan.tp * plan.prefill_ranks
    base = x.stage * lanes * plan.ep
    flows, tx, rx = [], Counter(), Counter()
    prefix = f"pp{x.stage}/layer{x.layer}/chunk{chunk}/{name}"
    loopback = 0
    for i, row in enumerate(detail["flow"]):
        for j, n in enumerate(row):
            if i == j:
                loopback += n * size * lanes
            elif n:
                a, b = (j, i) if name == "combine" else (i, j)
                for lane in range(lanes):
                    src, dst = base + a * lanes + lane, base + b * lanes + lane
                    tx[src] += n * size
                    rx[dst] += n * size
                    remote = bool(topology and src // topology.per_node != dst // topology.per_node)
                    flows.append(dict(id=f"{prefix}/{src}-{dst}", src=src, dst=dst,
                                      bytes=n * size, inter_node=remote))
    x.detail.update(
        algorithm="routed", direction=name, chunk=chunk, owner=prefix,
        network_raw_ms=detail[name + "_us"] / 1000, flow_records=flows,
        flows=len(flows), rounds=int(bool(flows)), loopback_bytes=loopback,
        tx_bytes=dict(tx), rx_bytes=dict(rx), endpoint_bytes=sum(tx.values()) + sum(rx.values()),
        critical_bytes=max((*tx.values(), *rx.values()), default=0),
        wire_bytes=sum(tx.values()),
    )


def route(steps, program, plan, topology, bw, cfg, stats, work, grouped):
    from .paths import attach
    totals = Counter(wire_bytes=0, flows=0, rounds=0)
    hop = 0
    for x in steps:
        k = x.op
        if grouped and id(k) in program.exchanges:
            exchange_bill(x, plan, program.exchanges[id(k)], topology)
            volumes = program.exchanges[id(k)][1].get(k.name + "_paths", ())
            attach(x, volumes)
            if volumes:
                totals["path_bytes"] += sum(dict(volumes).values())
            totals.update(network_ms=k.ms, wire_bytes=x.detail["wire_bytes"],
                          flows=x.detail["flows"], rounds=x.detail["rounds"])
            continue
        if not (k.local or k.remote):
            continue
        q = quote(
            plan,
            topology,
            bw,
            cfg,
            x.stage,
            k.name,
            k.local + k.remote,
            hop if k.name == "gdn_handoff" else 0,
        )
        if k.name == "gdn_handoff":
            hop += 1
        elif k.name == "gdn_broadcast":
            hop = 0
        duration = q.ms
        if k.name == "cp_ring_kv":
            pairs, _, fraction = program.rings[id(k)]
            compute = x.detail["overlap_window_ms"]
            hidden = hidden_ms(pairs, compute, duration, fraction)
            totals.update(
                ring_raw_ms=duration,
                ring_hidden_ms=hidden,
                ring_exposed_ms=duration - hidden,
            )
            duration -= hidden
            x.detail["hidden_ms"] = hidden
        x.detail.update(
            algorithm=q.algorithm,
            rounds=q.rounds,
            flows=q.flows,
            slow_link=q.busiest,
            wire_bytes=q.wire,
            network_raw_ms=q.ms,
        )
        totals["network_delta_ms"] += duration - k.ms
        x.op = k._replace(ms=duration, local=q.local, remote=q.remote)
        attach(x, q.paths)
        if q.paths:
            totals["path_bytes"] += sum(dict(q.paths).values())
        totals.update(
            network_ms=duration, wire_bytes=q.wire, rounds=q.rounds, flows=q.flows
        )
        totals["collective_" + q.algorithm] += 1
        if topology:
            work["inter_bytes"] += q.remote - k.remote
            work["intra_bytes"] += q.local - k.local
        else:
            work["link_bytes"] += q.local - k.local
    for key in ("ring_raw_ms", "ring_hidden_ms", "ring_exposed_ms"):
        if key in totals:
            work[key] = totals.pop(key)
    stats["network_ms"] += 0
    stats.update(totals)
