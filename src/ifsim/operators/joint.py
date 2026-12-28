"""Shortest path over actual singleton, paired and common-input launches."""

from collections import Counter
from dataclasses import replace
from math import inf
from ifsim.hardware.execution import _candidates
from ifsim.hardware.core import Work
from .automatic import shared, merge


def designs(x, resources, policy, fused=False):
    d = x.demand
    if not d or not d.matrix or not d.geometry or not resources.profile:
        yield x
        return
    work, hardware, cuda, rows = d.geometry
    m, k, n, _, active = x.op.shape
    f = policy.fusion
    choices = _candidates(m, k, n, hardware, resources.profile, scenario=resources.scenario,
                          work=work, active=active, input_bytes=d.input_bytes,
                          operand_bytes=d.operand_bytes, group_rows=rows, name=x.op.name,
                          cuda=cuda, buffering=policy.buffering, fusion=f if fused else None)
    for c in choices:
        if (d.estimate or {}).get("expert_ids"):
            c["expert_ids"] = d.estimate["expert_ids"]
        s = c["resource_us"]
        grid = c.get("cta")
        traffic = c["hbm_bytes"] + (grid.get("checkpoint_traffic", 0) if grid else 0)
        service = replace(d, estimate=c, compute=max(s[k] for k in ("scalar", "tensor", "sfu"))/1000,
                          hbm=s["hbm"]/1000, other=max(s["smem"], s["l2"])/1000,
                          delay=(grid["delay_us"]/1000 if grid else 0))
        tile = c["tile"]
        choice = tuple(tile[k] for k in ("m", "n", "k", "stages", "registers"))
        if grid:
            grid = dict(grid, tile_signature=choice)
        yield replace(x, op=x.op._replace(ms=c["us"]/1000, hbm=traffic, cta=grid),
                      demand=service, detail=dict(x.detail, tile_choice=choice))


def common_input(xs, resources):
    """Horizontal GDN projection fusion, a single BF16 GEMM with four output views."""
    if tuple(x.op.name for x in xs) != ("gdn_qkv", "gdn_z", "gdn_a", "gdn_b"):
        return
    if len({(x.stage, x.layer, x.op.shape[:2]) for x in xs}) != 1 or any(
            not x.demand or x.demand.precision or x.demand.operand_bytes != 2 for x in xs):
        return
    head = xs[0]
    m, k = head.op.shape[:2]
    widths = tuple(x.op.shape[2] for x in xs)
    n = sum(widths)
    saved = (len(xs)-1) * 2*m*k
    work = Work(2*m*k*n, 2*(m*k + k*n + m*n))
    hw = resources.compute()
    price = work.on(hw)
    geom = head.demand.geometry
    demand = replace(head.demand, compute=price.compute_s*1000, hbm=price.memory_s*1000,
                     logical=work.hbm_bytes, estimate=None, flops=work.flops, other=0., delay=0.,
                     geometry=(work, hw, geom[2] if geom else None, None))
    op = head.op._replace(name="gdn_projections", shape=(m,k,n,1,1),
                          hbm=work.hbm_bytes, ms=price.us/1000, cta=None)
    return replace(head, op=op, demand=demand, origin=tuple(x.op.name for x in xs),
                   detail=dict(fusion="common_input", widths=widths,
                               saved_bytes=saved, recompute_flops=0))


def isolated(x, resources, policy, phase):
    """A trial never mutates cache, CUDA or scheduler state."""
    from ifsim.hardware.traffic import price_traffic
    from ifsim.hardware.inner_loop import price_pipeline
    from ifsim.execution_engine.branches import arbitrate
    if not x.demand:
        return x.op.ms
    rows = [replace(x, detail=x.detail.copy())]
    stats = Counter()
    if policy.transactions:
        price_traffic(rows, resources, policy.transactions, stats, phase)
    if policy.buffering:
        price_pipeline(rows, resources, policy.buffering, stats)
    if policy.events:
        arbitrate(rows, policy.events, stats, replace(policy, kernel_us=0))
    return rows[0].op.ms


def optimize(steps, resources, policy, stats, phase="prefill", scorer=None):
    cfg = policy.fusion
    launch = (policy.kernel_us + (policy.ledger.launch_us
              if policy.ledger and policy.ledger.mode == "charge" else 0))/1000
    cuda = next((x.demand.geometry[2] for x in steps if x.demand and x.demand.geometry
                 and x.demand.geometry[2]), None)
    if cuda and not (cuda.cuda_graph and (phase == "decode" or cuda.graph_scope == "all")):
        launch += cuda.launch_us/1000
    best, picks = [0.], []
    frontier=[[(0.,())]]
    counts=[1]
    for i, x in enumerate(steps):
        offers=[]
        cost = inf
        selected = None
        failures = []
        def offer(start, step):
            nonlocal selected, cost
            ms = isolated(step, resources, policy, phase)
            price = best[start] + ms + (launch if step.demand else 0)
            stats["joint_candidates"] += 1
            if scorer:
                offers.append((start,step,ms+(launch if step.demand else 0)))
            if price < cost:
                cost = price
                selected = start, step

        for option in designs(x, resources, policy):
            offer(i, option)
        edge = shared(steps[i-1], x) if i else None
        if edge:
            stats["fusion_candidates"] += 1
            a = steps[i-1]
            left = a.demand.matrix
            found = legal = False
            for alt in designs(a if left else x, resources, policy, True):
                found = True
                group = merge(alt if left else a, x if left else alt, edge,
                              resources, cfg, policy.buffering, joint=True)
                if group:
                    legal = True
                    offer(i-1, group)
            if not found:
                failures.append("no resident tile under register/shared-memory limits")
            elif not legal:
                failures.append("conversion disabled" if edge[0]=="conversion" and not cfg.convert else
                                "recomputation disabled" if edge[0]=="prologue" and not cfg.recompute else
                                "insufficient reuse or resource budget")
        if cfg.multi_consumer and i >= 3:
            merged = common_input(steps[i-3:i+1], resources)
            if merged and (resources.profile or (32 + cfg.extra_registers <= cfg.registers and cfg.extra_smem <= cfg.smem)):
                alternatives = list(designs(merged, resources, policy, True))
                if not alternatives:
                    failures.append("common input residency")
                for alt in alternatives:
                    offer(i-3, alt)
        if selected is None:
            from ifsim.serving.schedule import Incompatible
            raise Incompatible("no feasible joint launch")
        if failures:
            selected[1].detail["fusion_rejected"] = failures
        if scorer:
            from heapq import nsmallest
            counts.append(sum(counts[start] for start,_,_ in offers))
            frontier.append(nsmallest(cfg.replay_top,
                ((total+fee,path+(option,)) for start,option,fee in offers
                 for total,path in frontier[start]),key=lambda row:row[0]))
        best.append(cost)
        picks.append(selected)
    if scorer:
        scores=[scorer(path) for _,path in frontier[-1]]
        chosen=min(range(len(scores)),key=scores.__getitem__)
        best[-1],path=frontier[-1][chosen]
        stats.update(replay_candidates=len(scores),replay_selected=chosen,
                     replay_ms=scores[chosen],replay_gain_ms=scores[0]-scores[chosen],
                     replay_exhaustive=int(len(scores)==counts[-1]))
        picks=[(i,x) for i,x in enumerate(path)]
    out = []
    i = len(picks)
    while i:
        i, x = picks[i-1]
        if x.detail.get("fusion"):
            stats.update(fusions=1, fusion_saved_bytes=x.detail["saved_bytes"],
                         recompute_flops=x.detail["recompute_flops"])
        if x.op.cta and "tile_signature" in x.op.cta:
            cta = dict(x.op.cta, tile_signature=x.op.cta["tile_signature"] + (x.origin,))
            x.op = x.op._replace(cta=cta)
        out.append(x)
    stats.update(joint_launches=len(out), joint_search_ms=best[-1])
    return out[::-1]
