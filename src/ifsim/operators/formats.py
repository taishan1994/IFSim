"""Tensor transport including conversion at both endpoints."""

import itertools
from math import ceil

from ifsim.hardware.core import dimensions, positive
from ifsim.operators.precision import policy
from ifsim.execution_engine.accounting import charge, device


def transport(
    gpu, tensors, link_gbs=None, conversion_gops=None, alignment=1, source_gbs=None
):
    dimensions(alignment=alignment)
    link = gpu.link if link_gbs is None else link_gbs
    conversion = gpu.scalar * 1000 if conversion_gops is None else conversion_gops
    src = gpu.bandwidth if source_gbs is None else source_gbs
    positive(link=link, conversion=conversion, source=src)
    rows = []
    pre = dec = resident = 0
    for t in tensors:
        k, n = t["shape"]
        copies = t.get("copies", 1)
        dimensions(k=k, n=n, copies=copies)
        formats = [policy(t[name]) for name in ("source", "wire", "target")]
        sizes = []
        for fmt in formats:
            payload, scale, zero = fmt.storage(k, n)
            total = ceil((payload + scale + zero) / alignment) * alignment
            sizes.append(
                {
                    "payload": payload * copies,
                    "scale": scale * copies,
                    "zero": zero * copies,
                    "bytes": total * copies,
                }
            )
        a, b, c = [x["bytes"] for x in sizes]
        convert = []
        for x, y in itertools.pairwise(formats):
            ops = 0
            if x != y:
                for fmt in [x, y]:
                    if fmt.weight not in ("bf16", "fp16"):
                        ops += (
                            1
                            + int(fmt.zero_point)
                            + int(fmt.weight in ("int4", "nvfp4"))
                        )
                ops = max(1, ops)
            convert.append(k * n * copies * ops / (conversion * 1e6))
        ms = (
            max(a / (src * 1e6), convert[0])
            + b / (link * 1e6)
            + max(c / (gpu.bandwidth * 1e6), convert[1])
        )
        if t.get("per_token", False):
            dec += ms
        else:
            pre += ms
        if t.get("resident", False):
            resident += c
        rows.append(
            {
                "name": t["name"],
                "source": sizes[0],
                "wire": sizes[1],
                "target": sizes[2],
                "conversion_ms": convert,
                "ms": ms,
            }
        )
    return rows, pre, dec, resident


def apply(r,m,o,tensors,**options):
    rows,pre,dec,resident=transport(device(o),tensors,**options)
    return charge(r, o, "formats", {"tensors": rows}, pre, dec, resident)
