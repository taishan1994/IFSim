"""Tree verification with ancestor-only attention and optional DSA truncation."""

from dataclasses import replace

from ..distributed.tree import critical


def sparse_work(op, model, plan, tile):
    batch, q, _, history = op.span
    rows = []
    indices = 0
    for i, width in enumerate((1, *op.tree)):
        visible = min(history + i + 1, model.window or history + i + 1)
        selected = min(visible, model.index_top or visible)
        rows.extend([selected] * width)
        indices += width * min(i + 1, selected)
    padded, useful, local = critical(
        rows, plan, tile, bool(model.latent or model.window)
    )
    heads = model.heads // plan.tp
    dims = model.nope + model.rope + model.value if model.latent else 2 * model.dim
    meta = 4 * batch * (q + 1 + indices)
    w = replace(
        op.work,
        flops=2 * batch * heads * dims * padded,
        hbm_bytes=op.work.hbm_bytes + meta,
        auxiliary_ops=op.work.auxiliary_ops + batch * indices,
        special=(("exp", batch * heads * useful), ("reciprocal", batch * heads * local))
        if plan.prefill_ranks > 1 or model.latent
        else op.work.special,
    )
    return replace(op, name="tree_attention", work=w), batch * useful, batch * padded
