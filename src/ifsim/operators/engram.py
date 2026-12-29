"""Pure theoretical Engram lookup and projection pricing.

The model keeps the n-gram tables in host RAM in the DeepSeek-V4.1 deployment
profile. This module prices the lookup, scale read, and fused projection as a
normal Planner work item. It deliberately contains no measured latency.
"""

from math import ceil

from ifsim.hardware.core import Work


def cost(model, tokens, batch, resources, *, phase="decode", layer_id=None, lookup_bytes_per_value=1,
         scale_bytes_per_block=1, host_link_gbs=64.0, prefetch_overlap=0.80):
    """Return an Engram estimate for ``batch * tokens`` token positions.

    Each enabled layer reads its weights once per packed invocation.
    Omitting layer_id preserves the standalone whole-model estimate.
    The host lookup itself is charged for every token in both phases.
    """
    layers = (len(model.engram_layer_ids) if layer_id is None
              else int(layer_id in model.engram_layer_ids))
    if not layers or not model.engram_head_dim or not model.engram_n_heads:
        return {"us": 0.0, "work": Work(), "layers": 0, "lookup_bytes": 0,
                "projection_flops": 0}
    ngram = max(1, model.engram_max_ngram_size)
    columns = max(0, ngram - 1) * model.engram_n_heads
    head = model.engram_head_dim
    hidden = model.hidden
    copies = max(1, model.engram_hc_mult)
    input_dim = columns * head
    output_dim = hidden * (copies + 1)
    positions = max(0, int(tokens)) * max(0, int(batch))
    lookup = layers * positions * columns * (
        head * lookup_bytes_per_value + ceil(head / 32) * scale_bytes_per_block
    )
    projection_flops = layers * positions * 2 * input_dim * output_dim
    weight_bytes = layers * input_dim * output_dim * 1.125
    activation_bytes = layers * positions * (input_dim + output_dim) * 2
    reads = int(positions > 0)
    hbm = lookup + activation_bytes + weight_bytes * reads
    # Engram tables are resident in CPU RAM.  A lookup is prefetched into a
    # GPU staging buffer before the projection.  The transfer can overlap the
    # preceding layer, so only the uncovered tail is charged to the critical
    # path.  This is a theoretical PCIe/DMA model, not a measured latency.
    prefetch_bytes = lookup
    prefetch_ms = 1000.0 * prefetch_bytes / (host_link_gbs * 1e9)
    visible_prefetch_ms = prefetch_ms * max(0.0, 1.0 - prefetch_overlap)
    work = Work(flops=projection_flops, hbm_bytes=hbm)
    estimate = resources.estimate(work, "fp8")
    return dict(us=estimate["us"] + visible_prefetch_ms * 1000,
                compute_us=estimate["us"], prefetch_us=visible_prefetch_ms * 1000,
                work=work, layers=layers,
                lookup_bytes=lookup, projection_flops=projection_flops,
                weight_bytes=weight_bytes, hbm_bytes=hbm,
                prefetch_bytes=prefetch_bytes, prefetch_ms=prefetch_ms,
                prefetch_overlap=prefetch_overlap, host_link_gbs=host_link_gbs,
                resource_us=estimate.get("resource_us", {}))
