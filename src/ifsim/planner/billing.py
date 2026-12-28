"""Common card-time, cost and energy arithmetic for Planner decisions."""

from collections import Counter, defaultdict
from math import isclose, isfinite
from ifsim.serving.schedule import Incompatible
from ifsim.serving.activity import activity, states
from .meter import device_name, recording

METRICS = ("cost_per_good", "joules_per_good", "joules_per_token", "cost_per_token")
STATES = {"busy", "idle", "loading", "transfer"}


def check(data):
    if isinstance(data, dict):
        for k, v in data.items():
            if not isinstance(k, str):
                raise ValueError("expected device, role or state key")
            check(v)
    elif type(data) not in (float, int) or not isfinite(data) or data < 0:
        raise ValueError("power and hourly rates must be finite and nonnegative")


def settings(value):
    if not isinstance(value, dict) or set(value) - {
        "basis",
        "inventory",
        "watts",
        "hourly",
    }:
        raise ValueError("invalid billing inputs")
    if value.get("basis", "inventory") not in ("rented", "inventory"):
        raise ValueError("billing basis must be inventory or rented")
    for k in ("watts", "hourly"):
        if k in value:
            check(value[k])
    if "inventory" in value:
        inv = value["inventory"]
        if not isinstance(inv, dict) or any(
            type(v) is not int or v < 0 for v in inv.values()
        ):
            raise ValueError("expected card counts by device")
    return dict(value)


def resolve(data, device, role, state=None):
    if isinstance(data, dict):
        if state and set(data) <= STATES:
            return data.get(state, data.get("busy") if state == "transfer" else None)
        for k in (role, device, "default"):
            if k in data:
                return resolve(data[k], device, role, state)
        from ifsim.hardware.device import DEVICES

        for k, v in data.items():
            if k in DEVICES and device_name(k) == device:
                return resolve(v, device, role, state)
        return None
    return data


def draft_time(pool, spec, span):
    n = pool.get("workers", 1)
    tp = pool.get("tp", 1)
    live = pool.get("min_workers", n)
    total = begin = loading = 0.0
    for e in spec.get("scaling", ()):
        t = min(span, e["time_ms"])
        total += (t - begin) * live
        live, begin = e["active"], t
        if e["action"] == "start":
            loading += min(span - t, pool.get("startup_ms", 0))
    return tp * (total + (span - begin) * live), tp * loading


def group(out, role, device, n, span, leased, work, loading=0.0):
    ms = states(leased, work, loading)
    ms.update(off=max(0.0, n * span - leased))
    out.append(dict(role=role, device=device, count=n, ms=ms))


def occupancy(result, options, run):
    from ifsim.serving.client import request_samples

    p = result.plan
    device = device_name(options.get("device", "h100"))
    traffic = getattr(result, "traffic", None)
    pool = ((options.get("experiment") or {}).get("speculation") or {}).get(
        "draft_pool"
    )
    spec = run.get("speculation", {})
    tp = (pool or {}).get("tp", 1)
    count = spec.get("pool_cards", 0)
    if not count and pool is not None and traffic and not run["arrivals"]:
        count = tp * pool.get("workers", 1)
    draft = 0.0
    rows = []
    if "gpu_meter" in run:
        meter = run["gpu_meter"]
        span = meter["span_ms"]
        rows = [dict(row, count=1) for row in meter["cards"]]
        draft = sum(e.get("compute_ms", 0) * tp for e in spec.get("transfers", ()))
    elif traffic:
        span = run["end_ms"]
        n = p.cards * traffic.max_replicas
        draft = run.get("busy_by_role", {}).get("draft_pool", 0.0)
        group(
            rows,
            "target",
            device,
            n,
            span,
            run["card_ms"] - span * count,
            run["busy_card_ms"] - draft,
            run["loading_card_ms"],
        )
    elif hasattr(result, "stages"):
        samples = request_samples(result, options.get("output", 128))
        span = max(a["completion_ms"] for a in samples)
        client = result.extensions.get("client", {})
        busy = max(
            a.get("device_token_ms", a["token_ms"])[-1] for a in samples
        ) - client.get("first_ready_ms", 0)
        group(rows, "target", device, p.cards, span, p.cards * span, p.cards * busy)
    else:
        span = result.elapsed_ms
        work = activity(result, p, tp)
        draft = work.pop("draft_pool")
        group(rows, "target", device, p.cards, span, p.cards * span, sum(work.values()))
    if count:
        pool = pool or {}
        leased, loading = draft_time(pool, spec, span)
        group(
            rows,
            "Draft",
            device_name(pool.get("device") or device),
            count,
            span,
            leased,
            draft,
            loading,
        )
        if spec.get("transfers"):
            from ifsim.serving.activity import busy as union

            compute, all_spans = defaultdict(list), defaultdict(list)
            for e in spec["transfers"]:
                i = e["worker"]
                t = e["compute_start_ms"]
                compute[i].append((t, t + e["compute_ms"]))
                for step in ("draft_tx", "draft_rx"):
                    all_spans[i].append((e[step + "_start_ms"], e[step + "_end_ms"]))
            dma = tp * sum(
                union(spans + compute[i]) - union(compute[i])
                for i, spans in all_spans.items()
            )
            ms = rows[-1]["ms"]
            if dma > ms["idle"] + 1e-8:
                raise Incompatible("draft occupancy exceeds leased time")
            ms["transfer"] = min(dma, ms["idle"])
            ms["idle"] -= ms["transfer"]
    return rows, span


def population(x, opts, run):
    if getattr(x, "traffic", None):
        cfg = x.traffic
        req = getattr(x, "tasks", x.requests)
        good = [
            r
            for r in req
            if r["seed"] == run["seed"]
            and cfg.warmup_ms <= r["arrival_ms"] < cfg.horizon
            and r.get("met")
        ]
        return run["good"], sum(r.get("final_tokens", r["output"]) for r in good)
    if hasattr(x, "stages"):
        from ifsim.serving.client import request_samples

        good = [
            r
            for r in request_samples(x, opts.get("output", 128))
            if not r.get("cancelled")
        ]
        return len(good), sum(len(r["token_ms"]) for r in good)
    if hasattr(x, "pd"):
        if "tasks" in run:
            return run["good_tasks"], sum(
                t["final_tokens"] for t in run["tasks"] if t["met"]
            )
        return run.get(
            "good_tasks", len(x.requests) - len(x.joint_slo["missed_ids"])
        ), run["good_tokens"]
    good = [r for r in x.requests if not r.get("cancelled")]
    return len(good), sum(len(r["token_ms"]) for r in good)


def integrate(x, opts, run, config, cards):
    rows, span = occupancy(x, opts, run)
    stock = Counter()
    for r in rows:
        stock[r["device"]] += r["count"]
    if "inventory" in config:
        available = Counter()
        for k, v in config["inventory"].items():
            available[device_name(k) if k != "custom" else k] += v
        if cards is not None and sum(available.values()) != cards:
            raise ValueError("inventory does not sum to the card budget")
        if stock - available:
            raise Incompatible("inventory by device")
    else:
        available = stock.copy()
        if cards and sum(stock.values()) < cards:
            available[device_name(opts.get("device", "h100"))] += cards - sum(
                stock.values()
            )
    for device, n in (available - stock).items():
        group(rows, "spare", device, n, span, 0.0, 0.0)
    basis = config.get("basis", "inventory")
    good, tokens = population(x, opts, run)
    duration = defaultdict(Counter)
    money = dict(inventory=run.get("tool_cost", 0.0), rented=run.get("tool_cost", 0.0))
    energy = dict(inventory=0.0, rented=0.0)
    pd = getattr(x, "pd", None)
    for r in rows:
        role, dev = r["role"], r["device"]
        fallback = getattr(getattr(x, "traffic", None), "gpu_hourly", None) or None
        if pd and role in ("P", "D", "pool"):
            fallback = (
                pd.prefill_hourly if role == "P" else pd.decode_hourly
            ) or fallback
        price = resolve(config.get("hourly", fallback), dev, role)
        if not isclose(
            sum(r["ms"].values()), span * r["count"], rel_tol=1e-8, abs_tol=1e-8
        ):
            raise Incompatible("card time does not close")
        for state, ms in r["ms"].items():
            if ms <= 0:
                continue
            watts = resolve(
                config.get("watts"), dev, role, "idle" if state == "off" else state
            )
            for mode in ("inventory", "rented"):
                if state == "off" and mode == "rented":
                    continue
                duration[mode]["idle" if state == "off" else state] += ms
                for dest, rate, unit in (
                    (energy, watts, 1000),
                    (money, price, 3600000),
                ):
                    if rate is None:
                        dest[mode] = None
                    elif dest[mode] is not None:
                        dest[mode] += ms * rate / unit

    def ratio(x, y):
        return x / y if y and x is not None else None

    return dict(
        seed=run.get("seed"),
        basis=basis,
        elapsed_ms=span,
        devices=rows,
        good=good,
        good_tokens=tokens,
        tool_cost=run.get("tool_cost", 0.0),
        card_ms={k: dict(duration[k]) for k in ("inventory", "rented")},
        cost=money,
        joules=energy,
        cost_per_good=ratio(money[basis], good),
        cost_per_token=ratio(money[basis], tokens),
        joules_per_good=ratio(energy[basis], good),
        joules_per_token=ratio(energy[basis], tokens),
    )


def measure(call, options, config, cards=None):
    from .pool_certificate import capture

    cfg = settings(config)
    t = recording.set(True)
    a = capture.set(True)
    try:
        x = call()
    finally:
        recording.reset(t)
        capture.reset(a)
    if not x.fits:
        return x
    dst = x.metrics if hasattr(x, "metrics") else x.extensions
    runs = (
        dst["runs"]
        if getattr(x, "traffic", None)
        else dst["monte_carlo"]["runs"]
        if hasattr(x, "pd") and "monte_carlo" in dst
        else [dst]
    )
    dst["billing"] = [integrate(x, options, r, cfg, cards) for r in runs]
    return x


def candidate(result,row,bill):
    """Common record. Keep cohort billing separate from in-window emissions."""
    cfg=getattr(result,"traffic",None)
    if cfg:
        span=cfg.duration_ms
        good=[r for r in getattr(result,"tasks",result.requests)
              if r["seed"]==bill["seed"] and r.get("met")]
        emitted=sum(sum(cfg.warmup_ms<=t<cfg.horizon for t in r["token_ms"])
                    if "token_ms" in r else
                    (r.get("final_tokens",r.get("output",0)) if cfg.warmup_ms<=r["end_ms"]<cfg.horizon else 0)
                    for r in good)
    else:
        span=bill["elapsed_ms"]
        emitted=bill["good_tokens"]
    basis=bill["basis"]
    out = dict(window_ms=span,physical_tps=row.get("output_tps"),good_tokens=emitted,
                good_token_tps=1000*emitted/span if span else 0.,
                card_ms=sum(bill["card_ms"][basis].values()),basis=basis,
                joules=bill["joules"][basis],cost=bill["cost"][basis])
    from .fine_audit import attach as attach_fine_audit

    out = attach_fine_audit(out, result)
    pricing = getattr(result, "pricing", {}) or {}
    out["evidence_contract"] = pricing.get("evidence_contract", {})
    out["fine_robust"] = pricing.get("fine_robust", {})
    out["fine_event_replay"] = pricing.get("fine_event_replay", {})
    if (
        out.get("fine_search", {}).get("enabled")
        and bill.get("cost_per_good") is not None
    ):
        out["fine_search"] = dict(
            out["fine_search"],
            cost=bill["cost_per_good"],
            cost_per_good=bill["cost_per_good"],
        )
    return out


def qualify(result, rows, objective, limits):
    bills = (result.metrics if hasattr(result, "metrics") else result.extensions)[
        "billing"
    ]
    for row, bill in zip(rows, bills, strict=True):
        record=candidate(result,row,bill)
        row.update(candidate=record,good_token_tps=record["good_token_tps"],billing=bill, **{k: bill[k] for k in METRICS})
        for k in METRICS:
            cap = limits.get("max_" + k)
            if (cap is not None or k == objective) and bill[k] is None:
                row["failures"].append("unknown_" + k)
            elif cap is not None and bill[k] > cap + 1e-12:
                row["failures"].append("max_" + k)


def unified_search(args, kwargs):
    """Normalize the four opt-in search surfaces before evaluation."""
    from .certificate import certify

    chosen = [
        k
        for k in ("certify", "capacity", "refinement", "frontier")
        if kwargs.get(k) is not None
    ]
    if len(chosen) > 1:
        raise ValueError("choose one search mode")
    key = chosen[0] if chosen else "certify"
    cfg = dict(kwargs.pop(key, {}))
    if "billing" in cfg and "billing" in kwargs:
        raise ValueError("duplicate billing")
    bill = settings(kwargs.pop("billing", cfg.pop("billing", {})))
    for k in ("hourly", "watts"):
        if k in cfg:
            if k in bill:
                raise ValueError("duplicate " + k)
            bill[k] = cfg.pop(k)
    if key == "capacity":
        if "qps" in cfg:
            kwargs["qps_values"] = cfg.pop("qps")
        if "holdout" in cfg:
            kwargs["holdout_seeds"] = cfg.pop("holdout")
        if "inventory" in cfg:
            bill["basis"] = "inventory" if cfg.pop("inventory") else "rented"
        for name in ("joules_per_good", "cost_per_good"):
            if name in cfg:
                cfg["max_" + name] = cfg.pop(name)
        if cfg.pop("risk", 0):
            raise ValueError("use traffic success limits for shared billing")
        if kwargs.get("objective", "capacity") == "capacity":
            kwargs["objective"] = (
                "sustainable_qps" if kwargs.get("traffic") else "concurrency"
            )
    if key=="refinement" and "top" in cfg:
        cfg["screening"]=dict(cfg.get("screening",{}),top=cfg.pop("top"))
    if key == "frontier":
        cfg["pareto"] = cfg.pop("only", True)
    if isinstance(cfg.get("variants"), (list, tuple)):
        cfg["variants"] = {str(i): v for i, v in enumerate(cfg["variants"])}
    rows = certify(*args, certify=dict(cfg, billing=bill), **kwargs)
    for x in rows:
        target = x.metrics if hasattr(x, "metrics") else x.extensions
        if key != "certify":
            target[key] = dict(target["certificate"])
    return rows
