"""Discrete-event replay of a finite arrival trace. Times are in milliseconds."""
from bisect import insort
from collections import Counter
from dataclasses import dataclass, field, replace
from math import ceil, isfinite
from statistics import fmean

from ifsim.execution_engine.cuda import commands, price_round, record
from ifsim.serving import ServingConfig, rebalance
from ifsim.distributed.plan import Plan
from ifsim.serving.ep_schedule import assign, joint_round
from ifsim.hardware.core import dimensions
from ifsim.serving.schedule import Incompatible


@dataclass(frozen=True)
class Request:
    id: str
    prompt: int
    output: int
    arrival_ms: float = 0
    priority: int = 0
    predicted_output: int | None = None
    token_ids: tuple[int, ...] | None = None
    cache_namespace: str = "default"
    parent_id: str | None = None
    think_ms: float = 0.
    generated_ids: tuple[int, ...] | None = None
    ttft_budget_ms: float | None = None
    parent_ids: tuple[str, ...] = ()
    context_limit: int | None = None
    keep_first: int = 0
    tool_delays: dict | None = field(default=None, hash=False)
    tool_seed: int = 0
    task_budget_ms: float | None = None

    @property
    def parents(self):
        return (self.parent_id,) if self.parent_id else self.parent_ids

    @property
    def needs_graph(self):
        return bool(self.parents or self.context_limit or self.task_budget_ms or self.generated_ids is not None)

    def __post_init__(self):
        if self.predicted_output is not None:
            dimensions(predicted_output=self.predicted_output)
        dimensions(prompt=self.prompt, output=self.output)
        if self.parent_id is not None and (not isinstance(self.parent_id, str) or not self.parent_id):
            raise ValueError("invalid parent_id")
        if (not isinstance(self.parent_ids, (tuple, list)) or (self.parent_ids and self.parent_id)
                or any(not isinstance(x, str) or not x.strip() for x in self.parent_ids)
                or len(set(self.parent_ids)) != len(self.parent_ids)):
            raise ValueError("expected distinct parent_ids or one parent_id")
        object.__setattr__(self, "parent_ids", tuple(self.parent_ids))
        if self.context_limit is not None:
            dimensions(context_limit=self.context_limit)
            if self.context_limit <= self.output:
                raise ValueError("context_limit must leave room for the prompt")
        if type(self.keep_first) is not int or not 0 <= self.keep_first <= (
                self.context_limit-self.output if self.context_limit else 0):
            raise ValueError("invalid keep_first")
        if self.task_budget_ms is not None and not 0 < self.task_budget_ms < float("inf"):
            raise ValueError("invalid task budget")
        if type(self.tool_seed) is not int:
            raise ValueError("tool_seed must be an integer")
        if self.tool_delays is not None:
            if not isinstance(self.tool_delays, dict) or not self.tool_delays or set(self.tool_delays)-set(self.parents):
                raise ValueError("tool_delays keys must name parents")
            for pairs in self.tool_delays.values():
                if (not isinstance(pairs,(tuple,list)) or not pairs or any(
                        not isinstance(p,(tuple,list)) or len(p)!=2 or
                        any(type(v) not in (int,float) or not isfinite(v) for v in p)
                        or p[0]<0 or p[1]<=0 for p in pairs)):
                    raise ValueError("expected [nonnegative delay_ms, positive weight] pairs")
        if not 0 <= self.think_ms < float("inf") or (self.think_ms and not self.parents):
            raise ValueError("think_ms needs a parent and a finite nonnegative delay")
        if self.ttft_budget_ms is not None and not 0 < self.ttft_budget_ms < float("inf"):
            raise ValueError("invalid request TTFT budget")
        if self.generated_ids is not None:
            if (not isinstance(self.generated_ids, (list, tuple)) or len(self.generated_ids) != self.output
                    or any(type(x) is not int or x < 0 for x in self.generated_ids)):
                raise ValueError("generated_ids must cover all sampled tokens")
            object.__setattr__(self, "generated_ids", tuple(self.generated_ids))
        if not isinstance(self.cache_namespace, str) or not self.cache_namespace:
            raise ValueError("expected nonempty cache namespace")
        if self.token_ids is not None:
            if (not isinstance(self.token_ids, (tuple, list)) or len(self.token_ids) > self.prompt
                    or any(type(t) is not int or t < 0 for t in self.token_ids)):
                raise ValueError("token_ids must be a nonnegative token prefix within prompt")
            object.__setattr__(self, "token_ids", tuple(self.token_ids))
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("request id must be a nonempty string")
        if type(self.priority) is not int:
            raise ValueError("priority must be an integer")
        if (type(self.arrival_ms) not in (float, int) or not isfinite(self.arrival_ms)
                or self.arrival_ms < 0):
            raise ValueError("arrival_ms must be finite and nonnegative")


@dataclass(frozen=True)
class Lane:
    id: str
    history: int
    query: int
    decode: bool
    emit: bool | int
    replay: int
    tree: tuple = ()


@dataclass
class Job:
    request: Request
    replica: int
    source: int = 0
    context: int = 0
    high: int = 0
    times: list = field(default_factory=list)
    first_start: float | None = None
    waiting_since: float | None = None
    wait: float = 0
    preemptions: int = 0
    replay: int = 0
    cached: int = 0
    prediction: int = 0
    initial_prediction: int = 0
    initial_rank: int | None = None
    initial_replica: int | None = None
    last_dp_move: int | None = None
    migrations: int = 0
    last_move: int | None = None

    @property
    def planned_context(self):
        return self.request.prompt+self.prediction-1

    def lane(self, limit):
        start = self.context or self.cached
        remaining = self.request.prompt + len(self.times) - start
        q = min(limit, remaining)
        decode = bool(self.times) and remaining == 1 and self.context == self.high
        return Lane(self.request.id, start, q, decode, q == remaining,
                    min(q, max(0, self.high-start)))

    def report(self):
        r = self.request
        return dict(**vars(r), replica=self.replica, ep_rank=self.source, start_ms=self.first_start,
                    initial_prediction=self.initial_prediction, initial_rank=self.initial_rank, initial_replica=self.initial_replica,
                    migrations=self.migrations, queue_ms=self.first_start-r.arrival_ms, wait_ms=self.wait,
                    token_ms=self.times, completion_ms=self.times[-1],
                    latency_ms=self.times[-1]-r.arrival_ms, ttft_ms=self.times[0]-r.arrival_ms,
                    tpot_ms=(self.times[-1]-self.times[0])/(r.output-1) if r.output > 1 else None,
                    preemptions=self.preemptions, recomputed_tokens=self.replay)


@dataclass(frozen=True)
class ContinuousResult:
    plan: Plan
    fits: bool
    prefill_chunk_size: int | None
    elapsed_ms: float
    output_tps: float
    ttft_ms: float
    tpot_ms: float | None
    mixed_max_ms: float | None
    peak_bytes: float
    preemptions: int
    recomputed_tokens: int
    metrics: dict
    requests: list
    timeline: list
    tpot_slo: dict | None = None
    ttft_slo: dict | None = None
    joint_slo: dict | None = None
    execution: dict | None = None


def distribution(values):
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    return dict(count=len(v), mean=fmean(v), max=v[-1],
                **{f"p{p}": v[ceil(p*len(v)/100)-1] for p in (50, 95, 99)})


@dataclass
class Candidate:
    lanes: list
    pages: int
    reserved: int
    cost: dict


def forecast_tail(job, query, cap, page_count, max_pages, evaluate, cache):
    """Project remaining prompt chunks in isolation. Cache suffixes across rounds."""
    end = job.request.prompt
    history = (job.context or job.cached)+query
    missing = []
    while history < end and (end, history) not in cache:
        missing.append(history)
        history += min(cap, end-history)
    total = cache.get((end, history), 0.0)
    for start in reversed(missing):
        q = min(cap, end-start)
        pages = page_count(start+q)
        lane = Lane(job.request.id, start, q, False, start+q == end, 0)
        if total is not None and (max_pages is None or pages <= max_pages):
            cost = evaluate([lane], pages, 0)
            total = total+cost["ms"] if cost else None
        else:
            total = None
        cache[end, start] = total
    return total


def protect_first_token(cohort, selected, remaining, now, deadline, maximum, probe, tail):
    """Preserve decoder service, then protect the earliest admitted prompt."""
    index = next((i for i, j in enumerate(cohort) if not j.times), None)
    if index is None or index >= len(selected.lanes):
        return selected, dict(status="blocked" if index is not None else "no_prompt")
    job = cohort[index]
    available = job.request.arrival_ms+deadline-now
    best = None
    # Keep the lead prompt at its largest feasible advance for each prefix.
    # Only trim lower-ranked rows, so its forecast suffix stays unchanged.
    for active in range(len(cohort), index, -1):
        trial = maximum(active, remaining)
        if not trial:
            continue
        lane = trial.lanes[index]
        reserve = tail(job, lane.query)
        if reserve is None:
            continue
        minimum = sum(x.query-1 for x in trial.lanes[:index+1])
        tight = probe(active, minimum)
        if not tight:
            continue
        if tight.cost["ms"]+reserve <= available+1e-9:
            choice = maximum(active, available-reserve if remaining is None else
                             min(available-reserve, remaining))
            if choice and choice.lanes[index].query == lane.query:
                best = (choice.cost["ms"]+reserve, choice, reserve)
                break
        estimate = tight.cost["ms"]+reserve
        if best is None or estimate < best[0]:
            best = estimate, tight, reserve
    info = dict(request=job.request.id, remaining_ms=available,
                before_adjustment_ms=selected.cost["ms"])
    if best is None:
        return selected, dict(info, status="forecast_unavailable")
    estimate, choice, reserve = best
    status = "at_risk" if estimate > available+1e-9 else "on_track"
    return choice, dict(info, status=status, tail_ms=reserve, projected_slack_ms=available-estimate,
                        adjusted=choice.lanes != selected.lanes)


def choose_round(ready, slots, budget, chunk, block, window, max_pages, preemption,
                 evaluate, now, target, ttft, cache):
    """Fix the cohort first. Probe real operator costs without committing job state."""
    cohort = ready[:slots]
    trials = {}

    def page_count(length):
        return ceil(min(length, window or length)/block)

    def probe(active, extra):
        key = len(cohort), active, extra
        if key not in trials:
            trials[key] = estimate(active, extra)
        return trials[key]

    def estimate(active, extra):
        lanes = []
        for job in cohort[:active]:
            lane = job.lane(min(extra+1, chunk or budget))
            lanes.append(lane)
            extra -= lane.query-1
        paused = [j for j in cohort[active:] if j.context]
        pages = sum(page_count(x.history+x.query) for x in lanes)
        pages += sum(page_count(j.context) for j in paused)
        required = pages
        if preemption == "none":
            required = sum(page_count(j.planned_context)
                           for j in cohort[:active]+paused)
        if max_pages is not None and required > max_pages:
            return None
        cost = evaluate(lanes, required, len(paused))
        if cost:
            return Candidate(lanes, pages, required, cost)

    def maximum(active, limit=None):
        # Each lane gets one row. Discretionary rows follow queue order.
        upper = min(budget-active, sum(j.lane(chunk or budget).query-1 for j in cohort[:active]))
        full = probe(active, upper)
        if target is None and ttft is None:
            # Preserve the original fixed-chunk capacity backoff.
            while not full and upper:
                upper //= 2
                full = probe(active, upper)
            return full

        def fits(candidate):
            return candidate and (limit is None or candidate.cost["ms"] <= limit+1e-9)

        if fits(full):
            return full
        if not upper:
            return None
        best = probe(active, 0)
        if not fits(best):
            return None
        # Fixed lane ordering makes work and workspace nondecreasing with extra rows.
        lower = 0
        while upper-lower > 1:
            mid = (upper+lower)//2
            trial = probe(active, mid)
            if fits(trial):
                lower, best = mid, trial
            else:
                upper = mid
        return best

    while cohort:
        baseline = maximum(len(cohort))
        if baseline:
            break
        if preemption == "none" and cohort[-1].context:
            raise Incompatible("resident batch cannot advance without preemption")
        cohort.pop()
    if not cohort:
        raise Incompatible(f"insufficient memory or cache pages for {ready[0].request.id}")
    if target is None and ttft is None:
        return baseline, (), {}

    # Decode lanes are a prefix. Recovery prefills must still make progress when
    # no decoder can emit. Every real gap, including recovery, is audited later.
    decoders = sum(x.decode for x in baseline.lanes)
    remaining = min((j.times[-1]+target-now for j in cohort[:decoders]), default=None) if target else None
    selected = baseline
    action = "prefill" if not decoders else "within_budget"
    if remaining is not None and baseline.cost["ms"] > remaining+1e-9:
        for active in range(len(cohort), decoders-1, -1):
            candidate = maximum(active, remaining)
            if candidate:
                selected = candidate
                action = "decode_only" if active == decoders else "shrink"
                break
        else:
            # Never drop a decoder just to hide a missed deadline.
            selected = maximum(decoders)
            action = "decode_overrun"
    details = {}
    if ttft is not None:
        def tail(job, query):
            return forecast_tail(job, query, min(chunk or budget, budget), page_count,
                                 max_pages, evaluate, cache)

        selected, info = protect_first_token(cohort, selected, remaining, now, ttft,
                                              maximum, probe, tail)
        info["blocked_by"] = None
        info["budgets_ms"] = {j.request.id: j.request.arrival_ms+ttft-now
                              for j in ready if not j.times}
        if info["budgets_ms"] and info["status"] == "no_prompt":
            info["status"] = "blocked"
        if info["status"] == "blocked":
            if len(cohort) < min(slots, len(ready)):
                info["blocked_by"] = "capacity"
            elif len(selected.lanes) < len(cohort):
                info["blocked_by"] = "decode_budget"
            else:
                info["blocked_by"] = "slots"
        if info.get("adjusted"):
            action = "ttft_adjust"
        details["ttft_decision"] = info
    paused = [j.request.id for j in cohort[len(selected.lanes):] if j.context]
    decision = dict(action=action, remaining_ms=remaining, probes=len(trials),
                    unconstrained_ms=baseline.cost["ms"], unconstrained_tokens=baseline.cost["tokens"],
                    prefill_tokens=sum(x.query for x in selected.lanes if not x.decode),
                    decode_tokens=decoders, paused=paused)
    decision["remaining_by_request_ms"] = {j.request.id: j.times[-1]+target-now
                                           for j in ready if j.times and target is not None}
    return selected, set(paused), dict(details, chunk_decision=decision)


def simulate(requests, plan, model, evaluate, *, budget, chunk, policy, preemption,
             max_pages, block, target=None, ttft=None, closed_loop=False,
             background=None, streaming=None, speculation=None, import_cost=None, cached=0, ep_policy="least_loaded", auto_cp=False, cp_chunks=None, dynamic=False, serving=ServingConfig(), transfer=None, fabric=None, cuda=None, pools=None):
    for name, value in (("target_tpot_ms", target), ("target_ttft_ms", ttft)):
        if value is not None and (type(value) not in (int, float) or not isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be finite and positive")
    if policy not in ("fcfs", "priority") or preemption not in ("none", "recompute"):
        raise ValueError("invalid scheduling or preemption policy")
    if ep_policy not in ("least_loaded", "round_robin"):
        raise ValueError("unknown EP request policy")
    if not isinstance(requests, (list, tuple)) or not requests:
        raise ValueError("requests must be a nonempty array")
    trace = [r if isinstance(r, Request) else Request(**r) for r in requests]
    if any(r.needs_graph or r.ttft_budget_ms is not None for r in trace):
        raise ValueError("agent traces and individual TTFT budgets require PD or prefix cache replay")
    if closed_loop and any(r.arrival_ms for r in trace):
        raise ValueError("closed_loop assigns arrival times; initial arrival_ms must be zero")
    if len({r.id for r in trace}) != len(trace):
        raise ValueError("duplicate request id")
    if any(cached >= r.prompt for r in trace):
        raise ValueError("cached_tokens must leave uncached input for every request")
    if any(r.prompt+r.output > model.context for r in trace):
        raise ValueError("request exceeds model context")
    for name, value in dict(budget=budget, chunk=chunk, max_pages=max_pages).items():
        if value is not None:
            dimensions(**{name: value})
    budget = budget or plan.batch*(chunk or model.context)+(background.batch if background else 0)
    slots = min(plan.batch, budget)
    jobs = [Job(r, i % plan.dp, (i//plan.dp) % plan.ep, cached=cached) for i, r in enumerate(sorted(trace, key=lambda r: r.arrival_ms))]
    timeline = []


    def rank(j):
        priority = j.request.priority if policy == "priority" else 0
        # Protect resident decoders first. A displaced stream cannot repeatedly
        # evict the job that is currently making progress under page pressure.
        group = 0
        if target is not None or ttft is not None:
            group = 0 if j.lane(1).decode else 1 if j.times else 2
        first = ttft is not None and not j.times
        return (preemption == "none" and not j.context, group,
                j.request.arrival_ms+ttft if first else 0, -priority,
                j.request.prompt-(j.context or j.cached) if first else 0, j.request.arrival_ms)

    distributed = serving.dp_policy != "round_robin" or serving.dp_migration != "off"
    dp_report = None
    graph_cache = [set() for _ in range(plan.dp)]

    def run_round(replica, pending, history, step, now, caches, evaluate, allow_ep=True,
                  budget=budget, max_pages=max_pages, slots=slots):
        if hasattr(evaluate, "__dict__"):
            evaluate.replica = replica
        bg = background.state(replica,now) if background else None
        if bg:
            budget -= bg["rows"]
            slots = min(slots,budget)
            if max_pages is not None:
                max_pages -= bg["pages"]
                if max_pages<1:
                    raise Incompatible("background KV leaves no foreground pages")
        if cuda or auto_cp or import_cost or bg:
            raw = evaluate

            def evaluate(parts, step):
                transfer_cost = import_cost(parts, replica) if import_cost else None
                if bg:
                    parts = background.merge(parts,bg)
                result = raw(parts, step)
                choices = result["_layouts"] if auto_cp else {None: result}
                priced = {}
                for name, option in choices.items():
                    if not option:
                        continue
                    if auto_cp:
                        option["cp_layout"] = name
                    if cuda:
                        price_round(cuda, option, parts, graph_cache[replica])
                        if pools and not pools[replica].price(option):
                            continue
                    if transfer_cost:
                        option["reshard"] = transfer_cost
                        option["ops_ms"]["kv_reshard"] = transfer_cost["ms"]
                        option["ms"] += transfer_cost["ms"]
                    priced[name] = option
                if not priced:
                    return None
                best = min(priced.values(), key=lambda x: (x["ms"], x["peak_bytes"]))
                if auto_cp:
                    best["cp_candidates_ms"] = {n: v["ms"] for n, v in priced.items()}
                return best
        for job in pending:
            job.prediction = serving.forecast(job, history, model.context)
            if not job.initial_prediction:
                job.initial_prediction = job.prediction
        ready = sorted(pending, key=rank)
        service_start = now
        from ifsim.planner.integration import current
        policy_cfg = current()
        bound_cache = policy_cfg and policy_cfg.transactions and policy_cfg.transactions.state != "phase"
        if dynamic or cuda or background or bound_cache:
            caches = [{} for _ in range(plan.ep)]
        def choose_cap(launch):
            if not cp_chunks:
                return launch(chunk, caches)
            choices = {}
            for cap in cp_chunks:
                try:
                    choices[cap] = launch(cap, [{} for _ in range(plan.ep)])
                except Incompatible:
                    continue
            if not choices:
                raise Incompatible("no feasible CP chunk for this cohort")

            def score(cap):
                proposal, _, info = choices[cap]
                cost = proposal.cost
                gap = info.get("chunk_decision", {}).get("remaining_ms")
                late = gap is not None and cost["ms"] > gap+1e-9
                risk = info.get("ttft_decision", {}).get("status") in ("at_risk", "blocked")
                return late, risk, -len(proposal.lanes), -cost["tokens"]/cost["ms"], cost["ms"]

            cap = min(choices, key=score)
            chosen = choices[cap]
            chosen[2]["cp_chunk"] = dict(cap=cap, candidates=[
                dict(cap=n, tokens=x.cost["tokens"], ms=x.cost["ms"], layout=x.cost.get("cp_layout"))
                for n, (x, _, _) in choices.items()])
            return chosen

        if plan.ep == 1:
            def single(ls, pages, held):
                return evaluate([(ls, pages, held)], step)
            proposal, paused, details = choose_cap(lambda cap, cache: choose_round(
                ready, slots, budget, cap, block, 0 if model.o_groups else model.window, max_pages, preemption,
                single, now, target, ttft, cache[0]))
        else:
            queues = assign(ready, plan.ep, slots, ep_policy)
            def launch(groups, when):
                return choose_cap(lambda cap, cache: joint_round(
                    groups, slots, budget, cap, block, 0 if model.o_groups else model.window,
                    max_pages, preemption, evaluate, when, target, ttft, cache, step))
            result = launch(queues, now)
            if serving.migration != "off" and allow_ep:
                result, queues, decision = rebalance(
                    ready, queues, result, launch, transfer, serving, slots, step, now, target, ttft)
                result[2]["migration"] = decision
                if decision["event"]:
                    service_start += decision["event"]["ms"]
            proposal, paused, details = result
        if serving.estimator != "oracle" or serving.migration != "off" or distributed:
            details.update(predicted_outputs={j.request.id: j.prediction for j in ready},
                           history_count=len(history), service_start_ms=service_start)
        lanes, cost = proposal.lanes, proposal.cost
        by_id = {j.request.id: j for j in ready}
        ids = {x.id for x in lanes}
        chosen = [by_id[x.id] for x in lanes]
        waiting = [j for j in ready if j.request.id not in ids]
        end = now+cost["ms"]
        end = (yield end, proposal) or end
        if "_cache_pending" in cost:
            from ifsim.hardware.cache_state import commit
            commit(cost)
        if bg:
            background.commit(replica,end,bg)
            cost["background"]=bg
        if cuda:
            if pools:
                pools[replica].commit(cost.pop("_pool_pending"))
            key = cost.pop("_graph_key")
            if key is not None:
                graph_cache[replica].add(key)
            if cuda.kernel_trace and not distributed:
                tick = now
                for stage, layer, stream, op in commands(cost, cuda):
                    record(cost, cuda, stage, layer, stream, op, tick, tick+op.ms, 0)
                    tick += op.ms
            cost.pop("_program")
        victims = {}
        for pos, j in enumerate(waiting, len(chosen)):
            if plan.ep > 1:
                pos = queues[j.source].index(j)
            if j.request.id in paused:
                if j.waiting_since is None:
                    j.waiting_since = now
            elif j.context:
                victims[j.request.id] = ("capacity" if pos < slots else
                                          "deadline" if ttft is not None else "priority")
                j.preemptions += 1
                j.context = 0
                if j.waiting_since is None:
                    j.waiting_since = now
        finished = []
        if target is not None:
            details["missed_intervals_ms"] = {}
        if ttft is not None:
            details["missed_ttft_ms"] = {}
            details["ttft_miss_phase"] = {}
        for j, lane in zip(chosen, lanes):
            if j.first_start is None:
                j.initial_replica = replica
                j.initial_rank = j.source
                j.first_start = service_start
                j.wait += service_start-j.request.arrival_ms
            elif j.waiting_since is not None:
                j.wait += service_start-j.waiting_since
                j.waiting_since = None
            j.context = lane.history+lane.query
            j.high = max(j.high, j.context)
            j.replay += lane.replay
            if lane.emit:
                stamp = end
                if "pipeline" in cost:
                    flow = cost["pipeline"]
                    stamp -= flow["ms"] - flow["release_ms"][lane.id]
                if target is not None and j.times and stamp-j.times[-1] > target+1e-9:
                    details["missed_intervals_ms"][j.request.id] = stamp-j.times[-1]
                if ttft is not None and not j.times and stamp-j.request.arrival_ms > ttft+1e-9:
                    details["missed_ttft_ms"][j.request.id] = stamp-j.request.arrival_ms
                    deadline = j.request.arrival_ms+ttft
                    phase = ("queue" if j.first_start >= deadline else
                             "prior_rounds" if now >= deadline else "final_chunk")
                    details["ttft_miss_phase"][j.request.id] = phase
                j.times.append(stamp)
                if len(j.times) == j.request.output:
                    finished.append(j.request.id)
                    if serving.estimator == "online":
                        insort(history, len(j.times))
        timeline.append(dict(replica=replica, start_ms=now, end_ms=end, **cost,
                             pages=proposal.pages, reserved_pages=proposal.reserved,
                             preempted=victims, **details,
                             waiting=[j.request.id for j in waiting], finished=finished,
                             lanes=[dict(vars(x), ep_rank=j.source) if plan.ep > 1 else vars(x)
                                    for j, x in zip(chosen, lanes)]))
        pending[:] = [j for j in pending if j.request.id not in finished]

    streaming_moves = []
    if streaming:
        from ifsim.serving.streaming import replay
        spec = None
        if speculation is not None:
            from ifsim.model.proposals import Proposals
            spec = Proposals(trace, model, plan, serving, **speculation)
        streaming_moves, async_imports = replay(jobs, plan, evaluate, streaming, slots, budget, chunk, model, block,
               max_pages, closed_loop, rank, ep_policy, timeline, cuda, pools, serving, cp_chunks, preemption, policy, transfer, import_cost, background, fabric, spec, target, ttft)
        from .fleet import running, Empty
        if running.get() is not None:
            jobs=[j for j in jobs if j.times]
            trace=[j.request for j in jobs]
            if not jobs:
                raise Empty
    elif distributed:
        from ifsim.serving.dp_schedule import replay_dp
        dp_report = replay_dp(jobs, plan, serving, model, slots, closed_loop, transfer,
                              run_round, evaluate, max_pages, target, ttft, timeline, fabric, cuda)
    else:
        for replica in range(min(plan.dp, len(jobs))):
            arrivals = iter(jobs[replica::plan.dp])
            upcoming = next(arrivals, None)
            pending = []
            history = []
            step = 0
            caches = [{} for _ in range(plan.ep)]
            now = 0
            while pending or upcoming:
                if not pending:
                    now = max(now, upcoming.request.arrival_ms)
                while (upcoming and upcoming.request.arrival_ms <= now
                       and (not closed_loop or len(pending) < plan.batch*plan.ep)):
                    if closed_loop:
                        upcoming.request = replace(upcoming.request, arrival_ms=now)
                    pending.append(upcoming)
                    upcoming = next(arrivals, None)
                launch = run_round(replica, pending, history, step, now, caches, evaluate)
                end, _ = next(launch)
                next(launch, None)
                step += 1
                now = end
    timeline.sort(key=lambda row: row["start_ms"])
    reports = [j.report() for j in jobs]
    metrics = {k: distribution(r[k] for r in reports)
               for k in ("queue_ms", "wait_ms", "ttft_ms", "tpot_ms", "latency_ms")}
    if streaming:
        metrics["pipeline"] = {"max_inflight": max(r["pipeline"]["inflight"] for r in timeline),
                               "stage_busy_ms": [sum(row["pipeline"]["events"][i]["end_ms"] -
                                                     row["pipeline"]["events"][i]["start_ms"]
                                                     for row in timeline) for i in range(plan.pp)]}
    if streaming and spec:
        metrics["speculation"] = spec.report()
        if not metrics["speculation"]["pool_cards"]:
            metrics["pipeline"]["stage_busy_ms"][-1] += spec.draft_ms
    if import_cost:
        imports = [x["reshard"] for x in timeline if "reshard" in x] + (async_imports if streaming else [])
        metrics["reshard"] = {key: sum(e[key] for e in imports) for key in ("requests", "bytes", "ms")}
    if auto_cp:
        metrics["cp_layout_rounds"] = dict(Counter(x["cp_layout"] for x in timeline))
    if cp_chunks:
        metrics["cp_chunk_sizes"] = cp_chunks
    metrics["itl_ms"] = distribution(b-a for j in jobs for a, b in zip(j.times, j.times[1:]))
    mixed = [r["ms"] for r in timeline if any(not l["decode"] for l in r["lanes"])
             and (r.get("background", {}).get("rows") or any(l["decode"] for l in r["lanes"]))]
    elapsed = max(j.times[-1] for j in jobs)-jobs[0].request.arrival_ms
    if background:
        tokens = sum(background.next)*plan.ep*background.batch
        metrics["background"] = dict(tokens=tokens,steps=background.next,
                                     combined_output_tps=1000*(sum(r.output for r in trace)+tokens)/elapsed)
    errors = [j.initial_prediction-len(j.times) for j in jobs]
    metrics["forecast"] = dict(estimator=serving.estimator, mae=fmean(map(abs, errors)),
                               bias=fmean(errors), underpredicted=sum(e < 0 for e in errors))
    moves = [row["migration"]["event"] for row in timeline if row.get("migration", {}).get("event")]
    if cuda:
        metrics["cuda"] = dict(kernels=sum(row["cuda"]["kernels"] for row in timeline),
                               captures=sum(row["cuda"]["captured"] for row in timeline),
                               overhead_ms=sum(row["cuda"]["overhead_ms"] for row in timeline),
                               replays=sum(row["cuda"]["mode"] == "graph" for row in timeline))
    if pools:
        metrics["cuda"]["pool_bytes_by_replica"] = [pool.reserved for pool in pools]
    if cuda and cuda.schedule_sms:
        metrics["sm"] = {k: sum(row["work"].get(k, 0) for row in timeline)
                         for k in ("cta_blocks", "cta_waves", "sm_preemptions", "sm_delay_ms", "checkpoint_traffic")}
        metrics["sm"]["checkpoint_bytes"] = max(row["work"].get("checkpoint_bytes", 0) for row in timeline)
    if streaming:
        from ifsim.distributed.dma import summary
        metrics["pipeline"]["copies"] = streaming_moves
        metrics["pipeline"]["compute_stall_ms"] = sum(e["resource_wait_ms"] for r in timeline for e in r["pipeline"]["events"])
        metrics["pipeline"]["imports"] = async_imports
        from ifsim.planner.integration import current
        if current() and current().arena and current().arena.mode != "legacy":
            from ifsim.execution_engine.calendar import pins
            metrics["residency"] = dict(source_pins=pins(streaming_moves),
                                        wait_ms=sum(row.get("memory_wait_ms", 0) for row in timeline))
        if current() and current().timeline and serving.dma_policy == "kernel":
            from ifsim.execution_engine.clock import report
            metrics["resource_clock"] = report(timeline, metrics["pipeline"], current().timeline)
        metrics["pipeline"]["dma"] = summary(streaming_moves + async_imports + [r["reshard"] for r in timeline if "reshard" in r])
        moves.extend(e for e in streaming_moves if e["src_replica"] == e["dst_replica"])
    if plan.dp > 1 or dp_report is not None:
        if dp_report is None:
            dp_report = dict(events=[], rejected={}, count=0, bytes=0, copy_ms=0, hidden_ms=0, exposed_ms=0,
                             copy_wall_ms=0, peak_inflight=0, link_wait_ms=0, hbm_wait_ms=0, compute_stall_ms=0,
                             dma_wall_ms=0, peak_dma=0, stream_wait_ms=0, engine_wait_ms=0)
        if streaming:
            cross = [e for e in streaming_moves if e["src_replica"] != e["dst_replica"]]
            ms = sum(e["ms"] for e in cross)
            stats = summary(cross)
            dp_report.update(**stats, events=cross, count=len(cross), bytes=sum(e["bytes"] for e in cross),
                             copy_ms=ms, copy_wall_ms=stats["dma_wall_ms"], peak_inflight=stats["peak_dma"],
                             hidden_ms=ms*serving.copy_overlap,
                             exposed_ms=ms*(1-serving.copy_overlap))
        for metric_name, key in (("active_ms", "ms"), ("tokens", "tokens"), ("rounds", None)):
            values = [0]*plan.dp
            ends = [0]*plan.dp
            for row in timeline:
                i = row["replica"]
                if streaming and key == "ms":
                    values[i] += row["end_ms"]-max(row["start_ms"], ends[i])
                    ends[i] = row["end_ms"]
                else:
                    values[i] += row[key] if key else 1
            dp_report[metric_name] = values
        metrics["dp"] = dp_report
        moves.extend(dp_report["events"])
    metrics["migration"] = dict(count=len(moves), bytes=sum(e["bytes"] for e in moves),
                                ms=sum(e["ms"] for e in moves))
    if "ep" in timeline[0]:
        metrics["ep"] = dict(
            imbalance=distribution(row["ep"]["imbalance"] for row in timeline),
            assignments=sum(row["work"]["moe_assignments"] for row in timeline),
            remote_assignments=sum(row["work"]["moe_remote_assignments"] for row in timeline),
            hidden_ms=sum(row["work"]["moe_hidden_ms"] for row in timeline),
            exposed_ms=sum(row["work"]["moe_exposed_ms"] for row in timeline),
            source_tokens=[sum(row["ep"]["source_tokens"][i] for row in timeline) for i in range(plan.ep)],
            rank_assignments=[sum(row["ep"]["rank_assignments"][i] for row in timeline) for i in range(plan.ep)])
    slo = None
    if target is not None:
        for report in reports:
            times = report["token_ms"]
            report["missed_intervals"] = sum(b-a > target+1e-9 for a, b in zip(times, times[1:]))
        missed = sum(r["missed_intervals"] for r in reports)
        count = sum(r.output-1 for r in trace)
        slo = dict(target_ms=target, intervals=count, missed=missed, met=not missed,
                   attainment=1-missed/count if count else None,
                   actions=dict(Counter(r["chunk_decision"]["action"] for r in timeline)))
    first_slo = joint = None
    if ttft is not None:
        for report in reports:
            report["ttft_slack_ms"] = ttft-report["ttft_ms"]
            report["missed_ttft"] = report["ttft_slack_ms"] < -1e-9
        missed = sum(r["missed_ttft"] for r in reports)
        first_slo = dict(target_ms=ttft, requests=len(trace), missed=missed, met=not missed,
                         attainment=1-missed/len(trace))
        if target is not None:
            for report in reports:
                report["joint_met"] = not (report["missed_ttft"] or report["missed_intervals"])
            failures = [r["id"] for r in reports if not r["joint_met"]]
            joint = dict(met=not failures, failed_requests=failures,
                         attainment=1-len(failures)/len(trace))
    return ContinuousResult(plan, True, chunk, elapsed, 1000*sum(len(j.times) for j in jobs)/elapsed,
                            metrics["ttft_ms"]["mean"], (metrics["tpot_ms"] or {}).get("mean"),
                            max(mixed, default=None), max(max(r["peak_bytes"] for r in timeline),
                                                       max((e["destination_peak_bytes"] for e in moves), default=0)),
                            sum(j.preemptions for j in jobs), sum(j.replay for j in jobs),
                            metrics, reports, timeline, slo, first_slo, joint)
