"""Minimum serial cost over legal contiguous fusions."""

from ifsim.hardware.device import DEVICES
from ifsim.hardware.core import positive


def fusion(
    result,
    model,
    options,
    reports,
    *,
    launch_us=0,
    registers=255,
    smem=98304,
    max_group=3,
):
    if "tensors" not in reports:
        raise ValueError("fusion requires tensors")
    t = reports["tensors"]
    rows = t["kernels"]
    if not rows:
        raise ValueError("provide tensor kernels with named inputs and outputs")
    hw = options.get("device", DEVICES["h100"]).hardware()
    positive(registers=registers, smem=smem, max_group=max_group)
    if launch_us < 0:
        raise ValueError("negative launch")
    uses = {}
    writers = {}
    for i, row in enumerate(rows):
        for x in row.get("inputs", []):
            uses.setdefault(x, []).append(i)
        for x in row["outputs"]:
            if x in writers or x in uses:
                raise ValueError("use distinct tensor versions")
            writers[x] = i
    best = [(0, [])]
    base = 0
    choices = []
    for end in range(1, len(rows) + 1):
        candidates = []
        for start in range(end - 1, max(-1, end - max_group - 1), -1):
            group = rows[start:end]
            if len(group) > 1 and any(x.get("barrier") for x in group):
                break
            reg = sum(k.get("registers", 0) for k in group)
            shared = sum(k.get("smem", 0) for k in group)
            if reg > registers or shared > smem:
                break
            saved = extra = 0
            internal = []
            for x, i in writers.items():
                view = t["specs"][x]
                if (
                    not start <= i < end
                    or not uses.get(x)
                    or max(uses[x]) >= end
                    or view["alias"] is not None
                    or any(v["alias"] == x for v in t["specs"].values())
                ):
                    continue
                if rows[i].get("retain"):
                    continue
                saved += view["logical"] * (1 + len(uses[x]))
                internal.append(x)
                extra += rows[i].get("recompute_flops", 0) * (len(uses[x]) - 1)
            if start < end - 1 and not internal:
                continue
            traffic = sum(k["read_bytes"] + k["write_bytes"] for k in group) - saved
            flops = sum(k.get("flops", 0) for k in group) + extra
            scalar = sum(k.get("scalar_ops", 0) for k in group)
            if min(traffic, flops, scalar) < 0:
                raise ValueError("negative work")
            ms = launch_us / 1000 + 1000 * max(
                traffic / hw.hbm, flops / hw.tensor, scalar / hw.scalar
            )
            row = dict(
                start=start,
                end=end,
                ms=ms,
                bytes=traffic,
                saved=saved,
                internal=internal,
                recompute_flops=extra,
                registers=reg,
                smem=shared,
            )
            if start == end - 1:
                base += ms
            choices.append(row)
            candidates.append((best[start][0] + ms, best[start][1] + [row]))
        if not candidates:
            raise ValueError("kernel exceeds register or shared memory budget")
        best.append(min(candidates, key=lambda x: x[0]))
    cost, groups = best[-1]
    return dict(
        ms=cost,
        serial_ms=base,
        groups=groups,
        candidates=choices,
        saved_bytes=sum(r["saved"] for r in groups),
    )
