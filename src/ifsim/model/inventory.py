"""Tensor versions of the physical launch sequence, per rank and PP stage."""

from collections import Counter, defaultdict
from dataclasses import replace
from math import ceil
from ifsim.operators.tensors import TensorSpec
from ifsim.operators.blocks import kv_heads


class Inventory:
    def __init__(self, graph, plan, config):
        self.graph, self.plan, self.cfg = graph, plan, config
        self.table = {}
        self.last = {}
        self.residual = None
        self.previous = None
        self.projection_input = {}

    def define(self, name, shape, *, dtype="bf16", kind="activation", external=False,
               alias=None, offset=0, amount=None, group=None):
        x, i = self.step, self.index
        key = f"s{x.stage}/l{x.layer}/{name}@{i}"
        parent = self.table.get(alias, {})
        spec = TensorSpec(tuple(shape), dtype, alignment=self.cfg.alignment,
                          stride=parent.get("stride", ()), alias=alias,
                          layout="strided" if alias else "row_major").describe()
        if alias and offset + spec["span"] > parent["span"]:
            raise ValueError(f"tensor view exceeds storage: {key}")
        if amount is not None:
            spec.update(span=amount, allocation=ceil(amount / self.cfg.alignment) * self.cfg.alignment)
        if alias:
            spec["allocation"] = 0
        self.table[key] = dict(spec, id=key, name=name, version=i, kind=kind, stage=x.stage,
                               layer=x.layer, storage=alias or key, offset_bytes=offset,
                               producer=None if external else i, consumers=[], last_use=i,
                               group=group, shards=(self.plan.tp, self.plan.ep, self.plan.kv_ranks))
        self.last[name] = key
        if not external:
            x.detail["writes"].append(key)
        return key

    def read(self, key):
        if key is None or key in self.step.detail["reads"]:
            return
        self.step.detail["reads"].append(key)
        row = self.table[key]
        row["consumers"].append(self.index)
        row["last_use"] = self.index
        self.table[row["storage"]]["last_use"] = self.index

    def weight(self, x):
        m, k, n, copies, active = x.op.shape[:5]
        d = x.demand
        q = d.precision
        a = d.input_bytes if d.input_bytes is not None else 2 * m * k
        read = d.logical - a - 2 * m * n
        if not q:
            sizes = (max(0, read / active), 0, 0)
            dtype = "fp8" if d.operand_bytes == 1 else "bf16"
            group = None
        else:
            sizes = q.storage(k, n)
            dtype = q.weight
            group = dict(layout=q.granularity, k=16 if q.weight == "nvfp4" else q.group_size,
                         n=q.block_size if q.granularity == "block" else 1)
        for role, size in zip(("payload", "scales", "zeros"), sizes):
            if not size:
                continue
            shape = (int(copies), k, n) if role == "payload" else (ceil(size * copies),)
            key = self.define(x.op.name + "." + role, shape, kind="weight",
                              dtype=dtype if role == "payload" else "u8",
                              amount=size * copies, group=group, external=True)
            self.table[key]["active_bytes"] = size * active
            self.read(key)
        # A separate dequantization kernel has already consumed the packed source.
        if self.cfg.separate_metadata and abs(read - sum(sizes) * active) < 1e-5:
            x.detail["weight_parts"] = tuple(size * active for size in sizes if size)

    def build(self, steps, stats):
        rows = {}
        for x in steps:
            if x.demand and x.demand.matrix and not x.op.name.startswith("expert_"):
                rows.setdefault(x.layer, x.op.shape[0])
        for i, x in enumerate(steps):
            self.index, self.step = i, x
            x.detail.update(reads=[], writes=[])
            m = self.graph.layers[min(max(x.layer, 0), len(self.graph.layers)-1)].shape
            r = rows.get(x.layer, rows.get(0, 1))
            h = m.hidden
            name = x.op.name
            if not x.demand:
                self.read(self.previous)
                continue
            g = m.key_heads // self.plan.tp if m.key_heads else 0
            v = m.value_heads // self.plan.tp if m.value_heads else 0
            heads = m.heads // self.plan.tp
            qwidth = heads * m.dim
            vwidth = v * m.value_dim
            projection = name in ("gdn_qkv", "gdn_z", "gdn_a", "gdn_b", "qz_kv", "qkv", "q_down", "kv_down")
            if projection:
                self.read(self.projection_input.setdefault(x.layer, self.previous))
            elif name in ("input_norm", "add_norm"):
                self.read(self.previous)
                self.read(self.residual)
                self.residual = self.previous
            else:
                sources = {
                    "conv1d": ("gdn_qkv",), "gdn_gate": ("gdn_a", "gdn_b"),
                    "qk_l2": ("conv1d",), "delta_chunk": ("qk_l2", "gdn_gate", "conv1d"),
                    "delta_step": ("qk_l2", "gdn_gate", "conv1d"),
                    "gated_norm": ("delta_chunk", "delta_step", "gdn_z"),
                    "qk_norm_rope": ("Q", "K"), "attention": ("qk_norm_rope", "Q", "K", "V", "qkv"),
                    "sigmoid_mul": ("attention", "Z"), "weighted_sum": ("combine_unpack", "route_topk"),
                }.get(name, ())
                inputs = [self.last[n] for n in sources if n in self.last and
                          self.table[self.last[n]]["layer"] == x.layer]
                for key in inputs or [self.previous]:
                    self.read(key)
            if x.demand.state_bytes:
                size = int(x.demand.state_bytes)
                delta = name.startswith("delta")
                width = 4 if delta else 2
                dims = (v, m.key_dim, m.value_dim) if delta else (2*g*m.key_dim+vwidth, m.conv_kernel)
                per = width
                for n in dims:
                    per *= n
                shape = (size // per, *dims) if per and not size % per else (size // width,)
                dt = "fp32" if delta else "bf16"
                initial = self.define(name+".in", shape, kind="state", dtype=dt, external=True)
                self.read(initial)
                self.define(name+".out", shape, kind="state", dtype=dt, alias=initial)
            dtype = "bf16"
            if x.demand.matrix:
                self.weight(x)
                r, _, h = x.op.shape[:3]
                if x.detail.get("fusion") == "gate":
                    h //= 2
            elif name == "conv1d":
                h = 2*g*m.key_dim + vwidth
            elif name == "gdn_gate":
                h, dtype = 2*v, "fp32"
            elif name == "qk_l2":
                h = 2*g*m.key_dim
            elif name in ("delta_chunk", "delta_step", "gated_norm"):
                h = vwidth
            elif name == "qk_norm_rope":
                h = qwidth + kv_heads(m, self.plan)*m.dim
            elif name in ("attention", "sigmoid_mul"):
                h = qwidth
            elif name.endswith("silu_mul") and self.previous:
                r, n = self.table[self.previous]["shape"][:2]
                h = max(1, n//2)
            elif name == "route_topk":
                h, dtype = 2*m.top, "i32"
            elif name.startswith("expert_") and name.endswith("permute"):
                r = max(1, round(x.demand.flops))
            elif name not in ("embedding", "input_norm", "add_norm", "weighted_sum", "combine_unpack"):
                # No inferred shape for opaque buffers. Their scratch remains in the base model.
                x.detail["opaque_output"] = True
                continue
            out = self.define(name, (r, h), dtype=dtype)
            if name in ("input_norm", "add_norm"):
                self.last["norm"] = out
            if name == "router" and x.detail.get("fusion") == "router":
                self.last["route_topk"] = out
            if name == "gdn_projections":
                offset = 0
                for label, width in zip(x.origin, x.detail["widths"]):
                    self.define(label, (r, width), offset=offset, alias=out)
                    offset += 2*width
            if name == "qz_kv":
                k = kv_heads(m, self.plan) * m.dim
                offset = 0
                for label, width in (("Q", qwidth), ("Z", qwidth), ("K", k), ("V", k)):
                    self.define(label, (r, width), offset=offset, alias=out)
                    offset += 2*width
            self.previous = out

        deltas = defaultdict(Counter)
        for row in self.table.values():
            if row["kind"] != "activation" or row["alias"]:
                continue
            axis = deltas[row["stage"]]
            axis[row["producer"]] += row["allocation"]
            axis[row["last_use"] + 1] -= row["allocation"]
        stats["tensor_count"] = len(self.table)
        for stage, deltas_for_stage in deltas.items():
            live = peak = 0
            for event in sorted(deltas_for_stage):
                live += deltas_for_stage[event]
                peak = max(peak, live)
            stats[f"tensor_peak_{stage}"] = peak


def ensure_live(stages, *reports):
    return [replace(stage, activation=max(stage.activation, *(
            max(work.get(f"integrated_tensor_peak_{i}", 0),
                work.get(f"integrated_tensor_extent_{i}", 0)) for work in reports)) +
            max(work.get(f"integrated_accumulator_peak_{i}", 0) for work in reports))
            for i, stage in enumerate(stages)]
