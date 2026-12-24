"""Static synchronized batches with serial pipeline stages."""
from collections import Counter
from dataclasses import dataclass
from itertools import product
from math import ceil

from .blocks import Op, kv_heads, layer, linear
from .config import DEVICES, WIDTH, Device, Model, Plan
from .core import dimensions
from .kernels import embedding, p2p, collective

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


def memory(m, p, seq, output, width, kv, reserve, layers, routed, layer_sizes, edges):
    rows = seq+output
    if m.latent:
        row = m.latent+m.rope+m.index_dim
    else:
        row = 2*kv_heads(m, p)*m.dim
        rows = min(rows, m.window or rows)
    cache = layers*row*kv*p.batch*rows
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
            prompt=512, output=128, dtype="bf16", kv_dtype="bf16", reserve=2.0):
    dimensions(prompt=prompt, output=output)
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
    vocab = ceil(m.vocab/p.tp)
    edge = vocab*m.hidden
    counts = [m.routed(i) for i in range(m.layers)]
    n_moe = sum(counts)
    sizes = {False: 0, True: 0}

    def phase(seq, decode):
        times = Counter()
        t = p.batch if decode else p.batch*seq

        def add(op, count=1):
            hw = tensor if op.matrix else base
            times[op.name] += count*op.work.on(hw).us/1000

        add(Op("embedding", embedding(t, m.hidden, w)))
        add(Op("embedding_reduce", collective("all_reduce", 2*t*m.hidden, p.tp)))
        for routed, count in ((False, m.layers-n_moe), (True, n_moe)):
            if count:
                ops = list(layer(m, p, routed, seq, decode, w, kv))
                sizes[routed] = sum(op.weights for op in ops)
                for op in ops:
                    add(op, count)
        add(Op("pipeline", p2p(2*t*m.hidden)), p.pp-1)
        add(linear("lm_head", p.batch, m.hidden, vocab, w))
        return times

    pre = phase(prompt, False)
    stages = []
    start = 0
    for i in range(p.pp):
        depth = m.layers//p.pp + int(i < m.layers % p.pp)
        routed = sum(counts[start:start+depth])
        start += depth
        copies = int(i == 0) + int(i == p.pp-1 and (not m.tied or p.pp > 1))
        stages.append(memory(m, p, prompt, output, w, kv, reserve, depth, routed,
                             sizes, copies*edge + (m.hidden if i == p.pp-1 else 0)))
    # Decode positions are prompt+1 ... prompt+output-1.
    dec = {}
    if output > 1:
        mid = prompt + output//2
        dec = phase(mid, True)
        if output % 2:
            other = phase(mid+1, True)
            dec = {key: (value+other[key])/2 for key, value in dec.items()}
    ttft, step = sum(pre.values()), sum(dec.values())
    tps = 1000*p.requests*output/(ttft+(output-1)*step)
    return Prediction(p, tuple(stages), all(s.total <= device.gib*GIB for s in stages),
                      ttft, step if output > 1 else None, tps, dict(pre), dict(dec))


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
