"""Context-parallel critical path. All volumes are per critical rank."""
from math import ceil

from .attention import _floor_sum, split_reduction
from .blocks import kv_heads
from .context_layout import layout
from .core import Work
from .execution import _cost
from .schedule import Incompatible


def validate_context(m, p, config, serving):
    if not p.context_parallel:
        return
    copies = max(1, p.tp//m.kv_heads)
    if p.tp % p.dcp or copies % p.dcp:
        raise Incompatible("DCP must divide TP and its replication factor per KV head")
    if m.layers == m.gdn_layers:
        raise Incompatible("context parallelism requires attention layers")
    if m.latent or m.window:
        if p.pcp > 1 or p.dcp > 1:
            raise Incompatible("window and latent attention use independent CP groups")
        if config.dsa_fusion != 1 or config.dsa_sort != "presorted" or config.gather_enabled:
            raise Incompatible("sharded top-k requires presorted IDs without fusion or gather overrides")
    if config.backend == "split_kv":
        raise Incompatible("nested local Split-KV and context parallelism are not modeled")
    if serving and (serving.migration != "off" or serving.dp_migration != "off"):
        raise Incompatible("migration of context-sharded requests is not modeled")


def split_dense(m, p):
    # No fabricated state exchange for recurrent layers or CP expert routing.
    return p.prefill_ranks > 1 and not (m.gdn_layers or m.experts or m.latent or m.window)


def stripe(query, history, ranks):
    """Last query's stripe has both the most rows and the largest causal sum."""
    rows = ceil(query/ranks)
    pairs = rows*(history+query)-ranks*rows*(rows-1)//2
    return rows, pairs


def tile_counts(query, history, ranks, qt, kt):
    """Q tiles traverse one KV stripe per ring step. Count padded dot products."""
    rows, _ = stripe(query, history, ranks)
    first = history+(query-1) % ranks
    tiles = loads = 0
    for end in range(qt, rows+qt, qt):
        visible = first+1+(min(end, rows)-1)*ranks
        short, extra = divmod(visible, ranks)
        tiles += (ranks-extra)*ceil(short/kt)+extra*ceil((short+1)/kt)
        loads += visible
    # Visible lengths on KV stripe j increase by exactly one per local query.
    short, extra = divmod(first+1, ranks)
    def updates(start):
        return _floor_sum(start+rows+kt-1, kt)-_floor_sum(start+kt-1, kt)
    return tiles, loads, (ranks-extra)*updates(short)+extra*updates(short+1)


def context_ops(m, p, b, query, history, decode, kv, scale_group, config, block,
                hw, profile, scenario, algorithm="ring"):
    """Return ordered link and compute operations, kernel statistics and workspace."""
    d, h, g = m.dim, m.heads//p.tp, kv_heads(m, p)
    row = 2*g*d*kv
    ring, shards = p.prefill_ranks, p.kv_ranks
    ulysses = not decode and algorithm == "ulysses"
    sequence_heads = h
    shape = None
    ops = []
    workspace = 0

    def send(name, volume):
        if volume:
            ops.append((name, Work(link_bytes=volume), None, None))

    if decode:
        # TP peers with identical KV heads exchange Q, then evaluate all these
        # heads on different positions. CP peers already have identical Q.
        send("dcp_query_gather", 2*b*h*d*(p.dcp-1))
        h *= p.dcp
        q = 1
        pairs = ceil((history+1)/shards)
        past = ceil(history/shards)
        writes = 0  # separate cache_store op
        partial = 4*b*h*(d+2) if shards > 1 else 0
        workspace = partial*shards + (2*b*h*d if p.dcp > 1 else 0)
        ranks = 1
    else:
        shape = layout(query, history, ring, algorithm,
                       config.q_tile if config.backend != "ideal" else 0,
                       config.kv_tile if config.backend != "ideal" else 0)
        q, pairs = shape["rows"], shape["pairs"]
        # DCP copies need the missing history before their distinct Q heads
        # can use it. Each PCP replica already has the full CP-local history.
        send("dcp_history_gather", b*ceil(history/shards)*row*(p.dcp-1))
        packet = b*shape["packet_rows"]*row
        if ulysses:
            # Sequence -> heads, then restore the original sequence ownership.
            query_buffer = 2*b*ceil(query/ring)*h*d
            send("ulysses_qkv", (query_buffer+packet)*(ring-1)/ring)
            if p.pcp > 1:
                send("pcp_cache_gather", b*ceil(query/ring)*row*(p.pcp-1))
            workspace = 2*(query_buffer+packet)
            h //= ring
            g //= ring
        else:
            send("cp_ring_kv", packet*(ring-1))
            workspace = 2*packet if ring > 1 else 0
        if p.dcp > 1:
            workspace += b*ceil(history/p.cp)*row
        past, writes = history, ceil(query/shards)
        partial = 0
        ranks = 1 if ulysses else ring

    bh = b*h
    logical = bh*pairs
    cfg = config
    tiled = cfg.backend != "ideal"
    qt, kt = (1 if decode else cfg.q_tile), cfg.kv_tile
    tiles = loads = updates = 0
    if shape and "tile_counts" in shape:
        tiles, loads, updates = shape["tile_counts"]
    elif tiled:
        tiles, loads, updates = tile_counts(q if decode else query, pairs-1 if decode else history,
                                           ranks, qt, kt)
    padded = bh*tiles*qt*kt if tiled else logical
    local_row = row/ring if ulysses else row
    reads = b*past*local_row
    page_reads = b*ceil((history+query)/(block*shards)) if cfg.paged else 0
    # The entire ring passes through the rank. Each FP32 online accumulator
    # survives all steps; there is no separate materialized attention matrix.
    compulsory = reads + (b*query*local_row if ring > 1 and not decode else 0)
    streamed = bh*(loads-int(decode))*local_row/g if tiled else compulsory
    page_bytes = page_reads*cfg.page_bytes
    fixed = 2*bh*q*d+(partial or 2*bh*q*d)+b*writes*row+page_bytes
    traffic = fixed+compulsory+(1-scenario.l2_reuse)*max(0, streamed-compulsory)
    if not tiled and not updates:
        # On the first row some stripes may still be causally empty.
        updates = (q-1)*ranks+min(ranks, history+1+(query-1) % ranks)
    merges = bh*(updates-q)
    scalar = 4*logical+(d+3)*merges+(0 if partial else bh*q*d)
    conversion = 2*b*g*d*(past+2*(0 if decode else q)) if scale_group else 0
    core = Work(4*d*padded, traffic, auxiliary_ops=conversion,
                special=(("exp", logical+merges), ("reciprocal", 0 if partial else bh*q)))
    stats = dict(backend=cfg.backend, decode=decode, batch=b, query=query, history=history,
                 local_query=q, pairs=logical, padded_pairs=padded, scalar_ops=scalar,
                 kv_tiles=bh*tiles, online_updates=bh*updates, history_read_bytes=reads, page_lookups=page_reads,
                 kv_load_bytes=streamed, page_bytes=page_bytes, ring_steps=ranks-1, kv_ranks=shards,
                 kv_scale_bytes=4*b*g*ceil(d/scale_group)*(past+writes) if scale_group else 0)
    if shape:
        stats.update(layout=shape, algorithm=algorithm)
    parallel = 1
    if tiled:
        shared = 2*d*(qt+2*kt)
        if profile and shared > min(profile.smem_per_cta, profile.smem_per_sm):
            raise Incompatible("context attention tile exceeds shared memory per CTA")
        ctas = bh*ceil(q/qt)
        if decode:
            parallel = min(1, ctas/(cfg.saturation_ctas or (profile.sms if profile else 1)))
        stats.update(ctas=ctas, shared_per_cta=shared, parallel_fraction=parallel)
    estimate = _cost(core, hw, profile, scenario, core.flops, traffic,
                     fixed+max(compulsory, streamed), 8*bh*d*loads,
                     scalar_ops=scalar, parallel=parallel)
    ops.append(("attention", core, stats, estimate))
    if partial:
        # Two all-gathers concatenate disjoint states. No second normalization.
        send("dcp_partial_gather", partial*(p.dcp-1))
        send("cp_partial_gather", partial*p.dcp*(p.cp-1))
        ops.append(("cp_softmax_merge", split_reduction(bh, shards, d), None, None))
    if ulysses:
        send("ulysses_out", query_buffer*(ring-1)/ring)
    if not decode and ring > 1 and algorithm != "handoff" and not split_dense(m, p):
        local_out = 2*b*sequence_heads*ceil(query/ring)*d
        send("cp_output_gather", local_out*(ring-1))
        workspace += local_out*ring
    stats["workspace_bytes"] = workspace
    return ops
