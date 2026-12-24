"""Static synchronized batches with serial pipeline stages."""
from collections import Counter
from dataclasses import dataclass, field
from itertools import product
from math import ceil

from .blocks import Op, kv_heads, layer, linear
from .config import DEVICES, WIDTH, Device, Model, Plan
from .core import dimensions
from .kernels import embedding, p2p, collective
from .theory import Topology

GIB = 2**30


@dataclass(frozen=True)
class Memory:
    weights: float
    cache: float
    activation: float
    reserve: float

    @property
    def total(self):
        return sum(vars(self).values())


@dataclass(frozen=True)
class Prediction:
    plan: Plan
    stages: tuple[Memory, ...]
    fits: bool
    ttft_ms: float
    tpot_ms: float | None
    output_tps: float
    prefill_ms: dict
    decode_ms: dict
    prefill_work: dict = field(default_factory=dict)
    decode_work: dict = field(default_factory=dict)

    @property
    def peak(self):
        return max(self.stages, key=lambda s: s.total)


class Incompatible(ValueError):
    """A valid topology that cannot shard this model."""


def validate(m, p):
    if p.pp > m.layers or m.heads % p.tp:
        raise Incompatible("PP exceeds layers or TP cannot split attention heads")
    if not m.latent and max(p.tp, m.kv_heads) % min(p.tp, m.kv_heads):
        raise Incompatible("KV heads cannot be split or replicated evenly")
    if (not m.experts and p.ep > 1) or m.experts % p.ep:
        raise Incompatible("Experts cannot be split across EP ranks")
    dense = m.intermediate if not m.experts or m.dense_first or m.frequency > 1 else 0
    if any(d % p.tp for d in (dense, m.expert_dim, m.shared_dim)):
        raise Incompatible("TP must divide FFN dimensions")


def memory(m, p, seq, output, width, kv, reserve, layers, routed, layer_sizes, edges,
           block, prefix):
    rows = seq+output
    if m.latent:
        row = m.latent+m.rope+m.index_dim
    else:
        row = 2*kv_heads(m, p)*m.dim
        rows = min(rows, m.window or rows)
    blocks = p.batch*ceil(rows/block) - (p.batch-1)*(prefix//block)
    cache = blocks*block*layers*row*kv
    params = edges + (layers-routed)*layer_sizes[False] + routed*layer_sizes[True]
    # Peak scratch estimate for unfused projections and routing.
    t = p.batch*seq
    h = m.hidden
    heads = m.heads//p.tp
    qkv = (heads*(m.nope+m.rope+m.nope+m.value) + m.latent+m.rope+m.q_rank
           if m.latent else (heads+2*kv_heads(m, p))*m.dim)
    ffn = 3*m.intermediate//p.tp if routed < layers else 0
    if routed:
        ffn = max(ffn, 3*m.shared_dim//p.tp,
                  m.top*(2*h+3*m.expert_dim//p.tp)+m.experts)
    scratch = 2*t*(2*h+max(qkv, ffn))
    if m.index_top:
        scratch = max(scratch, 4*t*seq+2*t*(2*h+m.index_heads*m.index_dim))
    scratch = max(scratch, 2*p.batch*ceil(m.vocab/p.tp))
    return Memory(params*width, cache, scratch, reserve*GIB)


def predict(model: Model, plan=Plan(), *, device: Device = DEVICES["h100"],
            prompt=512, output=128, dtype="bf16", kv_dtype="bf16", reserve=2.0,
            topology: Topology | None = None, block=1, prefix=0, routing="maximum",
            exact_decode=False):
    dimensions(prompt=prompt, output=output, block=block)
    if routing not in ("uniform", "maximum"):
        raise ValueError("routing must be uniform or maximum")
    if type(prefix) is not int or not 0 <= prefix <= prompt or (prefix and model.window):
        raise ValueError("shared prefix requires full attention and 0 <= prefix <= prompt")
    m, p = model, plan
    if not 0 <= reserve < device.gib:
        raise ValueError("reserve must be in [0, capacity) GiB")
    if prompt+output > m.context:
        raise ValueError("Request exceeds context length")
    if kv_dtype not in ("fp16", "bf16", "fp8", "int8"):
        raise ValueError("Unsupported KV precision")
    tensor, base = device.hardware(dtype), device.hardware()
    w, kv = WIDTH[dtype], WIDTH[kv_dtype]
    validate(m, p)
    if topology:
        for span in (p.tp, p.tp*p.ep, p.tp*p.ep*p.pp):
            g = topology.per_node
            if (span > g and span % g) or (span < g and p.cards > g and g % span):
                raise Incompatible("topology requires aligned TP/EP/PP groups")
    vocab = ceil(m.vocab/p.tp)
    edge = vocab*m.hidden
    counts = [m.routed(i) for i in range(m.layers)]
    n_moe = sum(counts)
    sizes = {False: 0, True: 0}

    def phase(seq, decode):
        times = Counter()
        work = Counter()
        t = p.batch if decode else p.batch*seq

        def add(op, count=1):
            hw = tensor if op.matrix else base
            wop = op.work
            work["flops"] += wop.flops*count
            work["hbm_bytes"] += wop.hbm_bytes*count
            if not wop.link_bytes:
                cost = wop.on(hw)
                work["compute_ms"] += count*cost.compute_s*1000
                work["memory_ms"] += count*cost.memory_s*1000
                work["local_ms"] += count*cost.us/1000
                work[op.name+".flops"] += count*wop.flops
                work[op.name+".hbm_bytes"] += count*wop.hbm_bytes
            if topology and wop.link_bytes:
                local, remote = topology.traffic(p, op.name, wop.link_bytes, count)
                work["intra_bytes"] += local
                work["inter_bytes"] += remote
                times[op.name+".intra"] += 1000*local/hw.link
                times[op.name+".inter"] += 1000*remote/topology.network_rate(p)
            else:
                work["link_bytes"] += count*wop.link_bytes
                times[op.name] += count*wop.on(hw).us/1000

        add(Op("embedding", embedding(t, m.hidden, w)))
        add(Op("embedding_reduce", collective("all_reduce", 2*t*m.hidden, p.tp)))
        for routed, count in ((False, m.layers-n_moe), (True, n_moe)):
            if count:
                ops = list(layer(m, p, routed, seq, decode, w, kv, routing))
                sizes[routed] = sum(op.weights for op in ops)
                for op in ops:
                    add(op, count)
        add(Op("pipeline", p2p(2*t*m.hidden)), p.pp-1)
        add(linear("lm_head", p.batch, m.hidden, vocab, w))
        return times, work

    pre, pre_work = phase(prompt, False)
    stages = []
    start = 0
    for i in range(p.pp):
        depth = m.layers//p.pp + int(i < m.layers % p.pp)
        routed = sum(counts[start:start+depth])
        start += depth
        copies = int(i == 0) + int(i == p.pp-1 and (not m.tied or p.pp > 1))
        stages.append(memory(m, p, prompt, output, w, kv, reserve, depth, routed,
                             sizes, copies*edge + (m.hidden if i == p.pp-1 else 0), block, prefix))
    # Decode positions are prompt+1 ... prompt+output-1.
    dec, dec_work = Counter(), Counter()
    if output > 1:
        mid = prompt + output//2
        positions = range(prompt+1, prompt+output) if exact_decode else range(mid, mid+1+output%2)
        for position in positions:
            times, work = phase(position, True)
            dec.update(times)
            dec_work.update(work)
        for totals in (dec, dec_work):
            for key in totals:
                totals[key] /= len(positions)
    ttft, step = sum(pre.values()), sum(dec.values())
    tps = 1000*p.requests*output/(ttft+(output-1)*step)
    return Prediction(p, tuple(stages), all(s.total <= device.gib*GIB for s in stages),
                      ttft, step if output > 1 else None, tps, dict(pre), dict(dec),
                      dict(pre_work), dict(dec_work))


def search(model: Model, cards: int, *, batches=(1, 2, 4, 8, 16, 32, 64),
           max_ttft_ms=None, max_tpot_ms=None, objective="throughput", **kwargs):
    """Use exactly cards devices, enumerating all integer factorizations."""
    dimensions(cards=cards)
    if objective not in ("throughput", "latency"):
        raise ValueError("objective must be throughput or latency")
    batches = sorted(set(batches))
    for b in batches:
        dimensions(batch=b)
    results = []
    divisors = [i for i in range(1, cards+1) if cards % i == 0]
    for tp, pp, ep in product(divisors, repeat=3):
        dp, remainder = divmod(cards, tp*pp*ep)
        if remainder or (ep > 1 and not model.experts):
            continue
        for b in batches:
            try:
                r = predict(model, Plan(tp, pp, dp, ep, b), **kwargs)
            except Incompatible:
                break
            if not r.fits:
                break
            if max_ttft_ms is not None and r.ttft_ms > max_ttft_ms:
                continue
            if max_tpot_ms is not None and (r.tpot_ms or 0) > max_tpot_ms:
                continue
            results.append(r)
    steps = kwargs.get("output", 128)-1
    if objective == "latency":
        return sorted(results, key=lambda r: (r.ttft_ms+steps*(r.tpot_ms or 0), -r.output_tps))
    return sorted(results, key=lambda r: (-r.output_tps, r.ttft_ms))
