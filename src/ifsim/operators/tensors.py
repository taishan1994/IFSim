"""Local tensor footprints and work, independent of physical transaction size."""

from dataclasses import dataclass, asdict
from math import prod, ceil
from ifsim.hardware.core import dimensions
from ifsim.hardware.device import WIDTH
from ifsim.model.graph import compile_model
from ifsim.model.architecture import compile_layers
from .blocks import layer
from .precision import policy, quantized_linear, kv_width


@dataclass(frozen=True)
class TensorSpec:
    shape: tuple
    dtype: str = "bf16"
    stride: tuple = ()
    alignment: int = 1
    layout: str = "row_major"
    placement: str = "hbm"
    alias: str | None = None

    def describe(self):
        dimensions(rank=len(self.shape), alignment=self.alignment)
        for n in self.shape:
            dimensions(axis=n)
        width = {**WIDTH, "i32": 4, "fp32": 4, "u8": 1}[self.dtype]
        if self.layout not in ("row_major", "column_major", "strided"):
            raise ValueError("layout")
        strides = self.stride
        if not strides and self.layout != "strided":
            strides = tuple(
                prod(self.shape[:i])
                if self.layout == "column_major"
                else prod(self.shape[i + 1 :])
                for i in range(len(self.shape))
            )
        if len(strides) != len(self.shape):
            raise ValueError("stride rank")
        for n in strides:
            dimensions(stride=n)
        span = ceil(width * (1 + sum((n - 1) * s for n, s in zip(self.shape, strides))))
        return dict(
            asdict(self),
            stride=strides,
            logical=ceil(prod(self.shape) * width),
            span=span,
            allocation=ceil(span / self.alignment) * self.alignment,
        )


def tensors(
    result,
    model,
    options,
    reports,
    *,
    specs=None,
    kernels=(),
    seq=None,
    phase="prefill",
    history=0,
):
    table = {k: TensorSpec(**v).describe() for k, v in (specs or {}).items()}
    for name, d in table.items():
        if d["alias"] is not None:
            base = table[d["alias"]]
            if (
                base["alias"] is not None
                or base["allocation"] < d["span"]
                or base["placement"] != d["placement"]
            ):
                raise ValueError("invalid alias")
    events = []
    for k in kernels:
        reads, writes = k.get("inputs", []), k["outputs"]
        if not writes:
            raise ValueError("empty output")
        events.append(
            dict(
                k,
                read_bytes=sum(table[x]["logical"] for x in reads),
                write_bytes=sum(table[x]["logical"] for x in writes),
            )
        )
    if phase not in ("prefill", "decode") or history < 0:
        raise ValueError("phase or history")
    seq = options.get("prompt", 512) if seq is None else seq
    dimensions(seq=seq)
    p = result.plan
    ls = ((options.get("experiment") or {}).get("architecture") or {}).get("layers")
    graph = compile_model(
        model,
        p,
        depths=options.get("pp_depths"),
        custom=compile_layers(model, p, ls) if ls else None,
    )
    dtype = options.get("dtype", "bf16")
    override = options.get("quant_overrides") or {}
    rows = []
    for node in graph.layers:
        z = node.shape
        kv = kv_width(z, options.get("kv_dtype", "bf16"), options.get("kv_group_size"))
        ops = layer(
            z,
            p,
            node.key[0],
            seq,
            phase == "decode",
            WIDTH[dtype],
            kv,
            options.get("routing", "maximum"),
            history=history,
            detailed=bool(options.get("detailed") or model.layer_types),
            fused=options.get("fused_swiglu", True),
        )
        for i, op in enumerate(ops):
            name = f"{node.index}.{op.name}"
            w = op.work
            data = dict(
                id=f"{node.index}/{i}",
                layer=node.index,
                stage=node.stage,
                name=op.name,
                flops=w.flops,
                hbm=w.hbm_bytes,
                link=w.link_bytes,
                state=w.state_bytes,
                weights=op.weights * 2,
                workspace=0,
                scalar=w.scalar,
                aux=w.auxiliary_ops,
            )
            if op.shape:
                m, k, n, copies, active = op.shape
                q = policy(
                    override.get(
                        name, override.get(op.name, options.get("quant") or dtype)
                    )
                )
                price = quantized_linear(m, k, n, q, active)
                data.update(
                    matrix=[m, k, n],
                    copies=copies,
                    active=active,
                    compute=price.compute,
                    payload=copies * price.payload,
                    scales=copies * price.scales,
                    zeros=copies * price.zeros,
                    weights=copies * sum(q.storage(k, n)),
                    workspace=price.scratch,
                    aux=price.gemm.auxiliary_ops + price.conversion.auxiliary_ops,
                    hbm=price.gemm.hbm_bytes + price.conversion.hbm_bytes,
                )
            rows.append(data)
    return dict(
        specs=table,
        kernels=events,
        operators=rows,
        allocation=sum(d["allocation"] for d in table.values() if d["alias"] is None),
        workspace=max((x["workspace"] for x in rows), default=0),
    )
