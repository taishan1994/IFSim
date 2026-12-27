"""Lower explicit tensor dependencies into a schedulable graph."""

from ifsim.execution_engine.graph import schedule
from ifsim.hardware.device import DEVICES
from ifsim.hardware.core import dimensions


def branches(result, model, options, reports, *, inputs, nodes):
    writers = dict.fromkeys(inputs)
    state = {}
    gpu = options.get("device", DEVICES["h100"])
    graph = []
    for x in nodes:
        name = x["id"]
        stage = x.get("stage", 0)
        if not 0 <= stage < result.plan.pp or not x["outputs"]:
            raise ValueError("stage or outputs")
        deps = []
        for tensor in x["inputs"]:
            if tensor not in writers:
                raise ValueError("missing tensor " + tensor)
            prev = writers[tensor]
            if prev is not None:
                if prev[1] > stage:
                    raise ValueError("backward PP edge")
                if prev[0] not in deps:
                    deps.append(prev[0])
        for tensor in x["outputs"]:
            if tensor in writers:
                raise ValueError("duplicate output")
            writers[tensor] = (name, stage)
        if "weight" in x:
            key = (stage, x["weight"])
            dimensions(weight=x["bytes"])
            if state.setdefault(key, x["bytes"]) != x["bytes"]:
                raise ValueError("inconsistent sharing")
        ms = x.get("ms")
        if ms is None:
            hw = gpu.hardware(x.get("dtype", "bf16"))
            ms = 1000 * max(x.get("flops", 0) / hw.tensor, x.get("traffic", 0) / hw.hbm)
        graph.append(
            dict(id=name, deps=deps, stage=stage, ms=ms, load=x.get("load", {}))
        )
    return dict(
        graph=graph,
        weight_bytes=[
            sum(v for (j, _), v in state.items() if i == j)
            for i in range(result.plan.pp)
        ],
        **schedule(graph),
    )
