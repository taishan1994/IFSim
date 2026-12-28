"""One capacity-constrained dispatch plan per layer and committed shape."""

from collections import Counter
from dataclasses import dataclass
from math import ceil
from ifsim.hardware.core import positive
from ifsim.serving.schedule import Incompatible


def normalize(routes):
    return tuple(tuple(tuple(item) for item in rank) for rank in routes)


@dataclass(frozen=True)
class Pattern:
    routes: tuple
    layer: int | None = None
    step: int | None = None
    phase: str = "all"

    def __post_init__(self):
        object.__setattr__(self, "routes", normalize(self.routes))
        if self.phase not in ("all", "prefill", "decode", "mixed") or any(
            n is not None and (type(n) is not int or n < 0) for n in (self.layer, self.step)):
            raise ValueError("invalid expert route scope")


@dataclass(frozen=True)
class Routing:
    routes: tuple = ()
    patterns: tuple = ()
    replicas: tuple = ()
    capacity_factor: float = 1.
    overflow: str = "drop"
    repeat: bool = True
    phase: str = "all"
    request_routes: object = ()

    def __post_init__(self):
        from collections.abc import Mapping
        table=self.request_routes
        if isinstance(table,Mapping):
            table=tuple((k,tuple(tuple(row) for row in v)) for k,v in table.items())
        if any(not v or not k for k,v in table):
            raise ValueError("expected nonempty request routes")
        object.__setattr__(self,"request_routes",tuple(table))
        positive(capacity=self.capacity_factor)
        if self.overflow not in ("drop", "reroute") or type(self.repeat) is not bool:
            raise ValueError("invalid expert overflow or repeat")
        object.__setattr__(self, "routes", Pattern(self.routes, phase=self.phase).routes)
        object.__setattr__(self, "replicas", tuple(tuple(r) for r in self.replicas))
        object.__setattr__(self, "patterns", tuple(
            Pattern(**p) if isinstance(p, dict) else p for p in self.patterns))
        if not self.routes and not self.patterns and not self.request_routes:
            raise ValueError("routing needs ordered expert choices")

    def bind(self, owners, layer, step, phase):
        fallback=self.select(layer,step,phase)
        if not self.request_routes:
            return fallback
        if not owners:
            return fallback  # Preliminary model sizing precedes admission.
        specific=dict(self.request_routes)
        groups=[]
        for src,items in enumerate(owners):
            choices=[]
            for index,(request,pos,node) in enumerate(items):
                seq=specific.get(request)
                if seq:
                    at=pos
                elif src<len(fallback) and fallback[src]:
                    seq=fallback[src]
                    at=index
                else:
                    raise Incompatible(f"missing request_routes for {request}")
                if not self.repeat and at>=len(seq):
                    raise Incompatible("expert route sequence exhausted")
                choices.append(seq[at%len(seq)])
            groups.append(tuple(choices))
        return tuple(groups)

    def select(self, layer, step, phase):
        for p in self.patterns:
            if p.phase in ("all", phase) and p.layer in (None, layer) and p.step in (None, step):
                return p.routes
        return self.routes if self.phase in ("all", phase) else ()


def assign(cfg, routes, counts, experts, top, placement, chunks):
    ep = len(counts)
    local = experts//ep
    owners = [[e % ep if placement == "striped" else e//local] for e in range(experts)]
    if len(routes) != ep:
        raise Incompatible("need a route list per EP source")
    for expert, rank in cfg.replicas:
        if (type(expert) is not int or type(rank) is not int or expert not in range(experts)
                or rank not in range(ep) or rank in owners[expert]):
            raise ValueError("invalid replica")
        owners[expert].append(rank)
    cap = ceil(cfg.capacity_factor*sum(counts)*top/experts)
    overall, rank_load = Counter(), Counter()
    chunks = min(chunks, max(counts))
    blocks = [dict(rows=[[0]*experts for _ in counts], flow=[[0]*ep for _ in counts],
                   tokens=[0]*ep, capacity=cap, dropped=0, rerouted=0,
                   nonempty=[0]*ep, replicas=tuple(sum(rank in z[1:] for z in owners) for rank in range(ep)))
              for _ in range(chunks)]
    for src, size in enumerate(counts):
        seq = routes[src]
        if size and (not seq or not cfg.repeat and len(seq) != size):
            raise Incompatible("expert choices do not match source token count")
        for i in range(size):
            out = blocks[((i+1)*chunks - 1)//size]
            out["tokens"][src] += 1
            preferences = seq[i % len(seq)]
            if (len(set(preferences)) != len(preferences) or len(preferences) < top or
                    any(type(e) is not int or e not in range(experts) for e in preferences)):
                raise ValueError("invalid expert preferences")
            hits = 0
            for j, expert in enumerate(preferences):
                if hits == top or j >= top and cfg.overflow == "drop":
                    break
                targets = [r for r in owners[expert] if overall[r, expert] < cap]
                if not targets:
                    continue
                dst = min(targets, key=lambda r: (rank_load[r], r != src, r))
                overall[dst, expert] += 1
                rank_load[dst] += 1
                out["rows"][dst][expert] += 1
                out["flow"][src][dst] += 1
                out["rerouted"] += int(j >= top)
                hits += 1
            out["dropped"] += top-hits
            out["nonempty"][src] += bool(hits)
    for block in blocks:
        rows = tuple(map(tuple, block.pop("rows")))
        flow = tuple(map(tuple, block.pop("flow")))
        tokens = tuple(block.pop("tokens"))
        block.update(assignments=sum(tokens)*top, accepted=sum(map(sum, rows)), source_tokens=tokens,
                     expert_rows=tuple(map(sum, zip(*rows))))
        if block["assignments"] != block["accepted"] + block["dropped"]:
            raise ValueError("unbalanced expert routing")
        yield max(tokens), rows, flow, block


def summarize(rows):
    from collections import Counter
    totals = Counter()
    for row in rows:
        totals.update({k: row[k] for k in ("assignments","accepted","rerouted","dropped")})
    return dict(totals, blocks=rows)
