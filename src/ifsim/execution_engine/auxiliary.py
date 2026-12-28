"""Use the phase pricing rules for embedded model and adapter subprograms."""

from collections import Counter
from ifsim.operators.blocks import Op, linear
from ifsim.hardware.core import Work
from ifsim.hardware.resources import Resources
from .cuda import Program
from .integrated import record, Step, price_local


def resolve(device, options):
    return Resources.resolve(
        device,
        options.get("performance_model", "ideal"),
        options.get("execution_profile"),
        options.get("scenario"),
    )


def quote(ops, resources, policy, phase, *, sink=None):
    program = Program()
    steps = []
    for layer, op in ops:
        estimate = resources.estimate(op.work, shape=op.shape, name=op.name)
        us = estimate["resource_us"]
        compute = max(us.get(k, 0) for k in ("tensor", "scalar", "sfu", "compute"))
        program.add(
            op.name, estimate["us"] / 1000, estimate["hbm_bytes"], shape=op.shape
        )
        record(program, op, estimate, compute, us["hbm"], 2, None)
        k = program.blocks["input"][-1]
        steps.append(Step(0, layer, k, program.demands[id(k)], (k.name,), {}))
    stats = Counter()
    steps = price_local(steps, resources, policy, stats, phase)
    if sink is not None:
        sink.extend(steps)
    return dict(
        ms=sum(x.op.ms for x in steps),
        hbm_bytes=sum(x.op.hbm for x in steps),
        kernels=len(steps),
        **stats,
        **({"trace": [x.trace() for x in steps]} if policy.trace else {}),
    )


def vision_ops(batch, patches, patch, d, layers, inserted, hidden):
    rows = batch * patches
    yield -1, linear("patch_projection", rows, 3 * patch * patch, d, 2)
    for i in range(layers):
        yield i, linear("vision_qkv", rows, d, 3 * d, 2)
        # Full bidirectional attention. QK and AV with a streaming softmax.
        yield i, Op("vision_attention", Work(4 * rows * patches * d, 8 * rows * d))
        yield i, linear("vision_out", rows, d, d, 2)
        yield i, linear("vision_expand", rows, d, 4 * d, 2)
        yield i, linear("vision_project", rows, 4 * d, d, 2)
    yield layers, linear("vision_to_text", inserted, d, hidden, 2)


def adapter_ops(t, k, rank, n, copies):
    for i in range(copies):
        yield i, linear("lora_a", t, k, rank, 2)
        yield i, linear("lora_b", t, rank, n, 2)
