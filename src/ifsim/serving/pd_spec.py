"""Draft and verify events on the same clock as PD payloads and prefix traffic."""
from collections import Counter, defaultdict
from math import ceil
from types import SimpleNamespace

from ifsim.distributed.dma import Engines
from ifsim.distributed.fabric import Fabric
from ifsim.distributed.paths import demand
from ifsim.execution_engine.cuda import Kernel
from ifsim.execution_engine.auxiliary import resolve
from ifsim.model.draft import Draft
from ifsim.model.proposals import Proposals
from ifsim.planner.integration import current
from .continuous import Lane
from . import ServingConfig


class Pool:
    def __init__(self, config, model, plan, device, options, block, trace, budget):
        from ifsim.planner.pricing import applied
        spec = dict(config)
        self.block, self.budget = block, budget
        resources = resolve(device, options)
        self.plan = plan
        self.network = current().network if current() else None
        if "draft" in spec:
            spec["draft"] = Draft(spec["draft"], plan, device, model, block, trace,
                                  spec.get("draft_pool"), resources=resources)
        self.driver = Proposals(trace,model,plan,ServingConfig(),**spec,_resources=resources if current() else None)
        self.proposer = self.driver.independent
        self.cards = self.proposer.cards if self.proposer else 0
        self.device = (spec.get("draft_pool") or {}).get("device")
        self.dma = Engines(None, ServingConfig(), Fabric(plan,resources.compute(),None))
        self.state = defaultdict(Counter)
        self.transfers, self.decisions, self.record = [],[],[]
        self.free, self.busy = defaultdict(float),defaultdict(float)
        self.pending, self.prepared = set(),set()
        self.driver.verify_price = self.verify_price
        applied("speculation")

    def bind(self, unit, capacities, push):
        self.unit, self.cap, self.push = unit,capacities,push

    def verify_price(self, job, lane):
        self.unit.evaluate.replica = job.replica
        pages = ceil((job.context+lane.query)/(self.block*self.plan.kv_ranks))
        parts = [([lane],pages,0) if i == job.source else ([],0,0) for i in range(self.plan.ep)]
        v = self.unit.evaluate(parts,self.unit.steps[job.replica]+1,self.unit.algorithm)
        return v["ms"] if v else None

    @staticmethod
    def view(j):
        return SimpleNamespace(request=j.req, source=j.dr, replica=j.d, times=j.token_ms or [],
                               context=j.req.prompt+j.generated-1, preemptions=0,
                               migrations=getattr(j,"migrations",0))

    def issue(self, group, worker, now):
        batch = []
        for j in group:
            key = j.req.id
            if key in self.pending or key in self.prepared:
                continue
            if j.generated+1 >= j.req.output:
                self.driver.depth.pop(key,None)
                continue
            view = self.view(j)
            batch.append((view, Lane(key,view.context,1,True,True,0)))
            self.prepared.add(key)
        if batch:
            cost = dict(replica=worker, end_ms=now, finished=[])
            self.driver.draft(batch,cost,[now]*self.plan.pp,self.dma,
                              max(1,self.budget//max(1,len(group))))
            if cost.get("tree_decisions"):
                self.decisions.append(cost["tree_decisions"])
            if "draft" in cost:
                t = cost["draft"]
                self.pending.update(t["depths"])
                if self.cards:
                    for e in t["workers"]:
                        task = dict(worker=e["worker"], target=worker, ids=e["ids"],
                                    queued_ms=now, compute_ms=e["compute_ms"],
                                    input_bytes=e["input_bytes"], output_bytes=e["output_bytes"])
                        self.record.append(task)
                        self.push(e["start_ms"]+self.proposer.delay/1000,"proposal",("draft_tx",task))
                else:
                    keys = list(t["depths"])
                    self.busy[worker] = t["end_ms"]
                    self.unit.busy += t["end_ms"]-now
                    self.record.append(dict(start_ms=now,end_ms=t["end_ms"],worker=worker,ids=keys))
                    self.push(t["end_ms"],"proposal",("local",keys))
        if self.busy[worker] > now:
            return []
        return [j for j in group if j.req.id not in self.pending]

    def start(self, data, now):
        kind, item = data
        if kind == "local":
            self.pending.difference_update(item)
            return
        w = item["worker"]
        key = "draft/shared" if self.proposer.shared else f"draft/worker/{w}"
        self.cap[key] = min(self.proposer.shared or self.proposer.speed, self.proposer.speed)*1e6
        loads = {key:1.}
        size = item["input_bytes" if kind == "draft_tx" else "output_bytes"]
        a,b = item["target"],w
        if kind == "draft_rx":
            a,b = b,a
        demand(self.network,kind,a,b,1.,loads,self.cap)
        item[kind+"_start_ms"] = now
        self.transfers.append([item,size,loads,kind])

    def advance(self, rates, dt, end):
        for i in reversed(range(len(self.transfers))):
            e = self.transfers[i]
            item, left, _, kind = e
            if not rates[i] or left/rates[i] > dt+1e-10:
                e[1] -= dt*rates[i]
                continue
            self.transfers.pop(i)
            item[kind+"_end_ms"] = end
            worker = item["worker"]
            if kind == "draft_tx":
                item["compute_start_ms"] = max(self.free[worker],end)
                self.free[worker] = item["compute_start_ms"]+item["compute_ms"]
                self.push(self.free[worker]+self.proposer.delay/1000,"proposal",("draft_rx",item))
            else:
                item["end_ms"] = end
                self.pending.difference_update(item["ids"])

    def expand(self, jobs, lanes, store=None):
        remaining = self.budget - sum(q.query for q in lanes)
        trial = []
        for j, lane in zip(jobs,lanes):
            width = remaining+1
            if store and store.layout.capture and j.req.generated_ids and any(store.limit):
                width = min(width, store.width - lane.history % store.width)
            new = self.driver.expand(lane,width) if lane.decode else lane
            remaining -= new.query - lane.query
            trial.append(new)
        return trial

    def verify(self, jobs, lanes, bill):
        chosen = [(self.view(j),q) for j,q in zip(jobs,lanes) if q.emit > 1]
        if not chosen:
            return
        rollback = self.driver.verify(chosen,bill)
        for job,q in chosen:
            row = self.state[q.id]
            row.update(proposed=q.query, pending=q.query)
            row["peak_pending"] = max(row["pending"],row["peak_pending"])
            bill["speculation"][q.id]["reserved_rows"] = q.query
        bill["rollback_ms"] = rollback
        if rollback:
            bill["ops_ms"]["rollback"] = rollback
            bill["ms"] += rollback
            self.unit.busy += rollback
            if "_program" in bill:
                bill["_program"] = list(bill["_program"]) + [(self.plan.pp-1,-1,
                    Kernel("rollback",rollback,0,0,0,()))]

    def commit(self,j,clock,now,cancel):
        key = j.req.id
        self.prepared.discard(key)
        row = self.state[key]
        v = clock.event.get("speculation",{}).get(key)
        if v:
            if cancel:
                v.update(cancelled=True,committed=0,discarded=v["rows"])
            row["pending"] -= v["rows"]
            row["verified"] += v["committed"]
            row["rolled_back"] += v["discarded"]
            v["commit_ms"] = now
            n = v["committed"]
        else:
            n = 1
        row["committed"] += n
        return n

    def release(self,j):
        if self.proposer:
            self.proposer.release(j.req.id)

    def report(self,cards):
        states = {k:dict(v) for k,v in self.state.items()}
        for row in self.state.values():
            if row["proposed"] != row["verified"]+row["rolled_back"] or row["pending"]:
                raise ValueError("unsettled speculative rows")
        return dict(self.driver.report(),total_cards=cards+self.cards, states=states,
                    transfers=self.record, decisions=self.decisions)
