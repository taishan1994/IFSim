"""Dynamic proposal generation, tree verification and conditional acceptance."""

from dataclasses import replace
from math import ceil, isfinite
from random import Random


def coverage(widths, probabilities, correlation):
    """Balanced children per parent. Mix shared and independent Bernoulli trials."""
    result = []
    parents = 1
    for width, p in zip(widths, probabilities):
        full, extra = divmod(width, parents)

        def hit(n, p=p):
            if not n:
                return 0.0
            return correlation * p + (1 - correlation) * (1 - (1 - p) ** n)

        result.append((hit(full) * (parents - extra) + hit(full + 1) * extra) / parents)
        parents = width
    return result


class Proposals:
    def __init__(
        self,
        trace,
        model,
        plan,
        serving,
        k,
        heads=1,
        draft=None,
        draft_pool=None,
        tree=None,
        nodes=None,
        tree_policy=None,
        verify_kernel="dense",
        tree_tile=(1, 1),
        width_model=None,
        seed=0,
        acceptance=None,
        accepted=None,
        request_paths=None,
        rollback_us=0,
        _resources=None,
    ):
        self.resources = _resources
        self.verify_price = None
        if type(seed) is not int or not isfinite(rollback_us) or rollback_us < 0:
            raise ValueError("invalid seed or rollback_us")
        from ..model.tree import Tree

        self.struct = None
        self.trees = {}
        self.decisions = {}
        if nodes is not None:
            if any(
                x is not None
                for x in (tree, acceptance, accepted, request_paths, width_model)
            ):
                raise ValueError("nodes specify their own acceptance model")
            self.struct = Tree(nodes, k, tree_policy)
            acceptance = 0
        elif tree_policy is not None:
            raise ValueError("tree_policy requires nodes")
        if sum(x is not None for x in (acceptance, accepted, request_paths)) != 1:
            raise ValueError("provide exactly one acceptance model")
        self.heads, self.k, self.plan, self.model = heads, k, plan, model
        from itertools import accumulate

        self.tree = [1] * k if tree is None else tree
        if (
            not isinstance(self.tree, (list, tuple))
            or len(self.tree) != k
            or any(type(x) is not int or x < 1 for x in self.tree)
        ):
            raise ValueError("tree requires k positive level widths")
        self.nodes = list(accumulate(self.tree, initial=1))
        if verify_kernel not in ("dense", "sparse"):
            raise ValueError("unknown verify_kernel")
        from ifsim.hardware.core import dimensions

        if not isinstance(tree_tile, (list, tuple)) or len(tree_tile) != 2:
            raise ValueError("tree_tile needs Q and K dimensions")
        dimensions(tree_q=tree_tile[0], tree_k=tree_tile[1])
        self.sparse = verify_kernel == "sparse"
        if width_model is not None and (
            not isinstance(width_model, dict)
            or set(width_model) - {"correlation"}
            or not 0 <= width_model.get("correlation", 0) <= 1
        ):
            raise ValueError("width_model requires correlation in [0,1]")
        self.width_model = width_model
        self.independent = draft
        self.oracle = serving.estimator == "oracle"
        self.rollback = rollback_us / 1000
        self.seed = seed
        self.ready = {}
        self.depth = {}
        self.draft_ms = 0
        self.paths = {r.id: [] for r in trace}
        self.rng = {key: Random(f"{seed}/{key}") for key in self.paths}
        if request_paths is None:
            request_paths = [
                {"accepted": accepted}
                if accepted is not None
                else {"acceptance": acceptance}
            ] * len(trace)
        if isinstance(request_paths, dict):
            if set(request_paths) != set(self.paths):
                raise ValueError("request_paths requires all request IDs")
            request_paths = [request_paths[r.id] for r in trace]
        if len(request_paths) != len(trace):
            raise ValueError("one path per request")
        self.dist = {}
        for r, path in zip(trace, request_paths):
            if set(path) == {"accepted"}:
                a = path["accepted"]
                if any(type(x) is not int or not 0 <= x <= k for x in a):
                    raise ValueError("invalid accepted counts")
                self.dist[r.id] = (a, None)
            elif set(path) == {"acceptance"}:
                a = path["acceptance"]
                a = a if isinstance(a, (list, tuple)) else [a] * k
                if len(a) != k or any(not 0 <= x <= 1 for x in a):
                    raise ValueError("invalid conditional probabilities")
                if width_model is not None:
                    a = coverage(self.tree, a, width_model.get("correlation", 0))
                self.dist[r.id] = (None, a)
            else:
                raise ValueError("provide accepted or acceptance per request")

    def draft(self, chosen, record, clock, dma, budget):
        p = self.plan
        d = record["replica"]
        ranks = [[] for _ in range(p.ep)]
        for j, lane in chosen:
            self.depth.pop(lane.id, None)
            if self.independent and self.independent.cards:
                if lane.id in record["finished"]:
                    self.independent.release(lane.id)
                elif lane.id in self.independent.allocated:
                    dr = self.independent
                    worker, _ = dr.allocated[lane.id]
                    dr.allocated[lane.id] = (
                        worker,
                        ceil(min(j.context, dr.prefix[lane.id][1]) / dr.block),
                    )
            if not lane.emit or lane.id in record["finished"]:
                continue
            n = min(self.k, budget - 1, self.model.context - j.context - 1)
            if self.independent:
                n = min(n, self.independent.limit - j.context - 1)
            if self.oracle:
                n = min(n, j.request.output - len(j.times) - 1)
            limit = min(budget, self.model.context - j.context)
            if self.independent:
                limit = min(limit, self.independent.limit - j.context)
            if self.struct:
                decision = self.struct.select(
                    n, limit, j.context, self.model.hidden, len(chosen),
                    (lambda widths, expected, j=j: self.quote(j, widths, expected))
                    if self.verify_price and self.resources else None
                )
                if not decision:
                    continue
                self.decisions[lane.id] = decision
                record.setdefault("tree_decisions", {})[lane.id] = decision
                self.trees[lane.id] = list(map(len, decision["levels"]))
                n = len(self.trees[lane.id])
            else:
                self.trees[lane.id] = self.tree
                while n > 0 and self.nodes[n] > limit:
                    n -= 1
            if n > 0:
                self.depth[lane.id] = n
                ranks[j.source].append(lane.id)
        if not any(ranks):
            return
        h = self.model.hidden
        v = ceil(self.model.vocab / p.tp)
        hw = dma.fabric.hw
        start = t = max(clock[-1], record["end_ms"])
        depths = {key: self.depth[key] for g in ranks for key in g}
        if self.independent and self.independent.cards:
            events = self.independent.dispatch(
                {l.id: j for j, l in chosen}, depths, record["end_ms"], self.trees, dma, d
            )
            for e in events:
                self.ready.update(dict.fromkeys(e["ids"], e["end_ms"]))
                self.draft_ms += e["compute_ms"]
            record["draft"] = {
                "start_ms": record["end_ms"],
                "end_ms": max(e["end_ms"] for e in events),
                "workers": events,
                "depths": depths,
            }
            return
        if self.independent:
            t, passes = self.independent.run(
                ranks,
                {l.id: j for j, l in chosen},
                depths,
                d,
                p.pp - 1,
                dma,
                start,
                self.trees,
            )
        else:
            t, passes = self.linear(p, ranks, h, v, hw, dma, d, start)
        record["draft"] = {
            "start_ms": start,
            "end_ms": t,
            "depths": depths,
            "passes": passes,
        }
        if hasattr(dma, "local_draft"):
            dma.local_draft(d, record, self, p.pp - 1)
            return
        self.draft_ms += t - start
        clock[-1] = t
        self.ready.update(dict.fromkeys(depths, t))

    def linear(self, p, ranks, h, v, hw, dma, d, t):
        passes = []
        for offset in range(
            0, max(self.depth[key] for g in ranks for key in g), self.heads
        ):
            traffic = []
            service = 0
            quotes = []
            for group in ranks:
                widths = [
                    max(0, min(self.heads, self.depth[key] - offset)) for key in group
                ]
                rows = sum(
                    sum(self.trees[key][offset : offset + width])
                    for key, width in zip(group, widths)
                )
                size = 2 * (max(widths, default=0) * h * v + rows * (h + v))
                if self.resources:
                    from .mtp import projection
                    from ifsim.planner.integration import current

                    groups = tuple(
                        sum(
                            self.trees[key][offset + i]
                            for key, width in zip(group, widths)
                            if i < width
                        )
                        for i in range(max(widths, default=0))
                    )
                    info = projection(groups, self.model, p, self.resources, current())
                    quotes.append(info)
                    size = info["hbm_bytes"]
                    service = max(service, info["ms"])
                else:
                    service = max(
                        service, 1000 * max(2 * rows * h * v / hw.tensor, size / hw.hbm)
                    )
                traffic.append([(0, 0, 0)] * (p.pp - 1) + [(size, 0, 0)])
            end, spans = dma.stage(d, p.pp - 1, t, service, traffic)
            dma.reserved.extend(spans)
            passes.append(
                {
                    "start_ms": t,
                    "end_ms": end,
                    "service_ms": service,
                    "segments": spans,
                    **({"projections": quotes} if quotes else {}),
                }
            )
            t = end
        return t, passes

    def quote(self, job, widths, expected):
        """Read-only one-request trial including draft, return path and verification."""
        from ifsim.serving.continuous import Lane
        from .mtp import projection
        from ifsim.planner.integration import current
        from ifsim.distributed.paths import path
        ctx, key = job.context, job.request.id
        rows = sum(widths)+1
        lane = Lane(key,ctx,rows,False,rows,0,widths if self.sparse else ())
        target = self.verify_price(job,lane)
        if target is None:
            return None
        proposer = link = 0.
        if self.independent:
            from copy import copy
            draft = copy(self.independent)
            draft.prefix = draft.prefix.copy()
            draft.trial = True
            draft.pages = max(draft.pages,ceil((ctx+1+sum(widths[:-1]))/draft.block))
            proposer, _ = draft.run([[key]],{key:job},{key:len(widths)},0,0,None,0.,{key:widths})
            if draft.cards:
                prev = draft.sent.get(key, (None,0))
                pos = prev[1] if prev[0] == (job.preemptions,job.migrations) else 0
                for kind,n in (("draft_tx",4*max(0,ctx+1-pos)),("draft_rx",4*(rows-1))):
                    rates = [v for _,v in path(current().network, kind, 0, 0)]
                    rate = min([draft.speed,draft.shared or draft.speed,*rates])
                    link += draft.delay/1000 + n/(rate*1e6)
        else:
            for i in range(0,len(widths),self.heads):
                proposer += projection(widths[i:i+self.heads],self.model,self.plan,self.resources,current())["ms"]
        rollback = (rows-expected)*self.rollback
        return dict(widths=widths, expected=expected, draft_ms=proposer, transfer_ms=link,
                    verify_ms=target, rollback_ms=rollback, ms=target+rollback+link+proposer)

    def expand(self, lane, width):
        depth = min(self.depth.get(lane.id, 0), width - 1)
        tree = self.trees.get(lane.id, ())
        while depth > 0 and 1 + sum(tree[:depth]) > width:
            depth -= 1
        if lane.decode and depth > 0:
            return replace(
                lane,
                query=1 + sum(tree[:depth]),
                decode=False,
                emit=1 + sum(tree[:depth]),
                tree=tuple(tree[:depth]) if self.sparse else (),
            )
        return lane

    def verify(self, chosen, cost):
        outcomes = {}
        for job, lane in chosen:
            if lane.emit <= 1:
                continue
            key = lane.id
            from itertools import accumulate

            tree = self.trees[key]
            n = list(accumulate(tree, initial=1)).index(lane.query)
            counts, prob = self.dist[key]
            path = []
            if self.struct:
                path, prob = self.struct.sample(
                    self.decisions[key]["levels"][:n], self.rng[key]
                )
                a = len(path)
            elif counts is not None:
                index = len(self.paths[key])
                if index >= len(counts):
                    raise ValueError("accepted trace exhausted")
                a = min(n, counts[index])
            else:
                a = 0
                while a < n and self.rng[key].random() < prob[a]:
                    a += 1
            remaining = job.request.output - len(job.times)
            commit = min(1 + a, remaining)
            expected = 1
            reach = 1
            if prob is not None:
                for value in prob[: min(n, remaining - 1)]:
                    reach *= value
                    expected += reach
            x = {
                "history": lane.history,
                "rows": lane.query,
                "widths": tree[:n],
                "node_path": path,
                "visible_pairs": lane.query * lane.history
                + 1
                + sum((i + 2) * w for i, w in enumerate(tree[:n])),
                "conditional": prob[:n] if prob is not None else None,
                "expected_commit": expected if prob is not None else commit,
                "accepted": a,
                "committed": commit,
                "discarded": lane.query - commit,
            }
            outcomes[key] = x
            self.paths[key].append(x)
        cost["speculation"] = outcomes
        return self.rollback * sum(x["discarded"] for x in outcomes.values())

    def report(self):
        return {
            "draft_reserved_bytes": self.independent.memory if self.independent else 0,
            "scaling": self.independent.events if self.independent else [],
            "pool_cards": self.independent.cards if self.independent else 0,
            "total_cards": self.plan.cards
            + (self.independent.cards if self.independent else 0),
            "width_model": self.width_model,
            "seed": self.seed,
            "paths": self.paths,
            "draft_ms": self.draft_ms,
            "rounds": {key: len(path) for key, path in self.paths.items()},
            "discarded": sum(
                x["discarded"] for path in self.paths.values() for x in path
            ),
        }
