"""No GPU required. Run after installing IFSim."""

from ifsim import Model, Plan, Request, predict, search
from ifsim.hardware import DEVICES, Resources
from ifsim.model.graph import compile_model
from ifsim.operators.registry import REGISTRY
from ifsim.distributed.topology import Topology
from ifsim.validation import audit

model = Model(128, 2, 8, 2, 16, 256, 512, 4096)
plan = Plan(pp=2, batch=2)
hw = Resources.resolve(DEVICES["h100"])
shape, cost = REGISTRY["gemm"].estimate(hw, 3, 5, 7)
print("GEMM shape and microseconds", shape, cost["us"])
print("Layers per stage", compile_model(model, plan).depths)
print("Placement", Topology(2, 200, 50).placement(plan))
static = predict(
    model,
    plan,
    prompt=16,
    output=3,
    cuda={"kernel_trace": True, "arbitration": "kernel"},
)
print("Prefill DAG (ms)", static.execution["submissions"][0]["dag"]["ms"])
rows = search(
    model,
    2,
    batches=[2],
    pp_sizes=[2],
    requests=[Request("a", 16, 5), Request("b", 8, 3)],
    serving={"dma_policy": "kernel", "contention": "full"},
    experiment={"pipeline": {"streaming": True, "microbatch_size": 1}},
)
print("Selected plan", rows[0].plan)
print("Checks", audit(rows[0]))
