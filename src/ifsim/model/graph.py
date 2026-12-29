"""Canonical layer order used by execution expansion and weight placement."""

from dataclasses import dataclass
from collections import Counter


@dataclass(frozen=True)
class Layer:
    index: int
    stage: int
    key: tuple
    routed: bool
    shape: object


@dataclass(frozen=True)
class ModelGraph:
    layers: tuple
    depths: tuple

    @property
    def keys(self):
        return tuple(x.key for x in self.layers)

    @property
    def groups(self):
        return Counter(self.keys)

    @property
    def edges(self):
        return tuple((i - 1, i) for i in range(1, len(self.layers)))


def compile_model(model, plan, *, overrides=(), preempt=None, custom=None, depths=None):
    from ifsim.serving.schedule import Incompatible

    if plan.pp > model.layers:
        raise Incompatible("pipeline has more stages than layers")
    if preempt is not None and not 0 <= preempt < model.layers:
        raise ValueError("preempt_layer exceeds the model depth")
    unique = {k.partition(".")[0] for k in overrides if "." in k}
    # Keep Engram-bearing layers as separate groups so their host-table lookup
    # and projection cost can be attached to the correct layer ledger.
    unique.update(str(i) for i in getattr(model, "engram_layer_ids", ()))
    if preempt is not None:
        unique.add(str(preempt))
    depths = tuple(depths) if depths is not None else tuple(
        model.layers // plan.pp + int(i < model.layers % plan.pp)
        for i in range(plan.pp)
    )
    if len(depths)!=plan.pp or any(type(x) is not int or x<=0 for x in depths) or sum(depths)!=model.layers:
        raise Incompatible("pp_depths must partition all layers")
    representatives = {}
    layers = []
    for stage, depth in enumerate(depths):
        for _ in range(depth):
            i = len(layers)
            if custom:
                shape, tag = custom[i]
                routed = bool(shape.experts)
                kind = tag or routed
            else:
                shape = model
                routed = model.routed(i)
                kind = model.layer_types[i] if model.layer_types else routed
            key = (kind, str(i) if custom or str(i) in unique else "")
            if model.o_groups and model.compress_ratios and not custom and str(i) not in unique:
                role = (kind, model.compress_ratios[i], i in model.kv_source_layers,
                        i in model.index_source_layers, i == model.candidate_source_layer)
                key = (kind, str(representatives.setdefault(role, i)))
            layers.append(Layer(i, stage, key, routed, shape))
    return ModelGraph(tuple(layers), depths)
