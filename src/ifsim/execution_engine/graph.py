"""Work-conserving DAG scheduling with dependencies and stream ordering."""

from collections import Counter, defaultdict

from ifsim.hardware.core import positive
from .arbitration import rates
from ifsim.execution_engine.accounting import charge


def serial_graph(program):
    """Materialize real operator dependencies for one serial forward pass."""
    return [dict(id=i, deps=[i-1] if i else [], ms=op.ms, operator=op.name,
                 stage=stage, layer=layer,stream="comm" if op.local or op.remote else "compute")
            for i,(stage,layer,op) in enumerate(program)]


def schedule(nodes):
    return replay_schedule(nodes)


def replay_schedule(nodes, segments=None):
    pending = {}
    edges = defaultdict(list)
    tails = {}
    left = {}
    for row in nodes:
        key = row["id"]
        if key in left:
            raise ValueError("duplicate node")
        deps = set(row.get("deps", ()))
        stream = row.get("stream")
        if stream is not None:
            if stream in tails:
                deps.add(tails[stream])
            tails[stream] = key
        left[key] = row["ms"]
        positive(ms=left[key])
        for x in row.get("load", {}).values():
            if not 0 <= x <= 1:
                raise ValueError("resource load outside [0,1]")
        pending[key] = deps
        for dep in deps:
            edges[dep].append(key)
    ready = {k: 0.0 for k in pending if not pending[k]}
    loads = {r["id"]: r.get("load", {}) for r in nodes}
    prev = {}
    done = {}
    usage = Counter()
    now = 0.0
    while ready:
        keys = list(ready)
        speeds = rates([loads[k] for k in keys])
        dt = min(left[k] / v for k, v in zip(keys, speeds))
        if segments is not None:
            load=Counter()
            for k,v in zip(keys,speeds):
                for res,x in loads[k].items():load[res]+=x*v
            segments.append(dict(start=now,end=now+dt,load=dict(load)))
        now += dt
        finished = []
        for k, v in zip(keys, speeds):
            left[k] -= dt * v
            for res, x in loads[k].items():
                usage[res] += dt * v * x
            if left[k] <= 1e-12:
                finished.append(k)
        for k in finished:
            start = ready.pop(k)
            done[k] = {"start_ms": start, "end_ms": now, "elapsed_ms": now - start}
            for child in edges[k]:
                pending[child].remove(k)
                if not pending[child]:
                    ready[child] = now
                    prev[child] = k
    if len(done) != len(nodes):
        raise ValueError("cycle or missing predecessor")
    path = []
    if done:
        key = next(reversed(done))
        while key is not None:
            path.append(key)
            key = prev.get(key)
    return {
        "ms": now,
        "events": done,
        "critical_path": path[::-1],
        "resource_ms": dict(usage),
    }


def apply(r, m, o, prefill=None, decode=None):
    report = {}
    deltas = []
    for phase, spec, ledger in [
        ("prefill", prefill, r.prefill_ms),
        ("decode", decode, r.decode_ms),
    ]:
        if spec is None:
            nodes = [
                {"id": k, "ms": v, "stream": "serial"}
                for k, v in ledger.items()
                if v > 0
            ]
            removed = sum(x["ms"] for x in nodes)
        else:
            nodes = []
            used = set()
            for item in spec:
                row = dict(item)
                op = row.pop("operator", None)
                if op is not None:
                    if op not in ledger or op in used:
                        raise ValueError("missing or duplicated phase operator " + op)
                    row["ms"] = ledger[op]
                    used.add(op)
                nodes.append(row)
            removed = sum(ledger[k] for k in used)
        report[phase] = schedule(nodes)
        deltas.append(report[phase]["ms"] - removed)
    return charge(r, o, "graph", report, *deltas)


def price_round_graph(cost, lanes, config):
    """Reprice each rank before choosing the EP critical rank."""
    kinds = {lane.decode for lane in lanes}
    phase = "mixed" if len(kinds) > 1 else "decode" if True in kinds else "prefill"
    nodes = config.get(phase)
    if nodes is None:
        return
    ledger = cost["ops_ms"]
    used = set()
    dag = []
    for node in nodes:
        row = dict(node)
        op = row.pop("operator", None)
        if op is not None:
            if op in used or op not in ledger:
                raise ValueError(f"missing or duplicated {phase} operator {op}")
            used.add(op)
            row["ms"] = ledger[op]
        dag.append(row)
    report = schedule(dag)
    serial = sum(ledger[x] for x in used)
    delta = report["ms"] - serial
    cost["ms"] += delta
    ledger["graph_delta"] = delta
    cost["graph"] = dict(report, phase=phase, replaced_ms=serial, delta_ms=delta)
