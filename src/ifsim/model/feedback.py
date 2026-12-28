"""Logit selection is a dependency of the next autoregressive call."""
from math import ceil, log2

from ifsim.execution_engine.cuda import Kernel
from ifsim.hardware.core import Work


def selection(vocab, plan, rows, top_k, top_p, temperature, penalties, gather):
    if top_k > vocab:
        raise ValueError("top_k exceeds vocabulary")
    width = vocab if gather else ceil(vocab/plan.tp)
    ops = rows * width * (1 + int(temperature) + 2*int(penalties) +
                          ceil(log2(top_k)) + 5*int(top_p < 1))
    merge = 0 if gather else rows*top_k*8*(plan.tp-1)
    broadcast = 4*rows*ceil(log2(plan.tp*plan.pp))
    return ops, 2*rows*width, merge+broadcast


def append(steps, graph, plan, resources, policy, stats):
    from ifsim.execution_engine.integrated import Step
    cfg = policy.host
    head = next((s for s in reversed(steps) if "lm_head" in s.origin),None)
    if not head:
        return
    rows = head.op.shape[0]
    gather = any("logits_gather" in s.origin for s in steps)
    ops, hbm, link = selection(graph.layers[-1].shape.vocab,plan,rows,cfg.top_k,cfg.top_p,
                               cfg.temperature,cfg.penalties,gather)
    estimate = resources.estimate(Work(ops,hbm,scalar=True),name="sampling")
    bw = resources.compute().hbm * (1-policy.events.hbm_reserved if policy.events else 1.)
    gpu = max(estimate["us"]/1000,hbm*1000/bw) + policy.kernel_us/1000
    sync = 1000*link/resources.compute().link
    cpu = ceil(rows/cfg.output_workers)*cfg.sample_us/1000
    origin = head.layer, head.stage
    for name,ms,n,v in (("sampling",gpu,hbm,0), ("token_sync",sync,0,link), ("sample_feedback",cpu,0,0)):
        if ms:
            k = Kernel(name,ms,n,v,0,(rows,cfg.top_k))
            steps.append(Step(origin[1], origin[0], k, None, (name,), dict(
                sample_rows=rows, scalar_ops=ops if n else 0, wire_bytes=v)))
    stats.update(feedback_delta_ms=gpu+sync+cpu,sampling_ms=gpu,token_sync_ms=sync,
                 feedback_cpu_ms=cpu,feedback_rows=rows,wire_bytes=link)
