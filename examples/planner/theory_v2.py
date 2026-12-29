"""Reproducible Planner examples. Run from the repository root."""

from argparse import ArgumentParser
from ifsim import DEVICES, Model, Plan, predict, search


def demo():
    m = Model(128, 2, 8, 2, 16, 256, 512, 4096)
    theory = dict(
        tensors=dict(
            specs={k: dict(shape=[8, 128]) for k in "abc"},
            kernels=[
                dict(inputs=["a"], outputs=["b"]),
                dict(inputs=["b"], outputs=["c"]),
            ],
        ),
        fusion=dict(launch_us=1),
        transactions=dict(l2_bytes=4096, flush=True),
        buffering=dict(buffers=2, tiles=4, flops=32768),
        events=dict(source="fusion"),
        arena=dict(allocations=[dict(storage="kv", bytes=1024, start=0, end=1)]),
        collective=dict(size=4096, choose=True),
        mesh=dict(flows=[dict(id="pd", src=0, dst=1, bytes=2048)]),
        interactions=dict(axes=dict(batch=[1, 2], output=[2, 8])),
        verification=dict(strict=True),
    )
    x = predict(m, Plan(tp=2), prompt=8, output=2, theory=theory)
    t = x.extensions["theory"]
    print("Baseline TTFT (ms)", x.ttft_ms)
    print("Intermediate bytes saved", t["fusion"]["saved_bytes"])
    print("Network replay (ms)", t["mesh"]["ms"])
    print("Interaction", t["interactions"]["pairs"])
    print("Checks", t["verification"]["checks"])


def b200():
    model = Model.from_hf("examples/models/qwen3.8-27b")
    log = []
    search(
        model,
        1,
        device=DEVICES["b200"],
        prompt=8192,
        output=1024,
        batches=[1, 2],
        kv_dtype="bf16",
        prefill_chunk_size=8192,
        max_num_batched_tokens=16384,
        max_ttft_ms=2000,
        max_tpot_ms=30,
        capacity=dict(
            log=log,
            variants=[dict(quant=q) for q in ("bf16", "fp8", "int8", "int4", "nvfp4")],
        ),
    )
    for row in log:
        print(
            row["variant"],
            row["batch"],
            row["reason"],
            row.get("output_tps"),
            row.get("ttft", {}).get("max"),
            row.get("tpot", {}).get("max"),
        )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--b200", action="store_true")
    b200() if parser.parse_args().b200 else demo()
