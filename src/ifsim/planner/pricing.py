"""Per-prediction policy provenance, shared by deferred worker closures."""

from contextvars import ContextVar
from dataclasses import asdict, is_dataclass
from ifsim.serving.schedule import Incompatible

active = ContextVar("ifsim_price_record", default=None)
origin = ContextVar("ifsim_price_origin", default="omitted")


def plain(x):
    if is_dataclass(x):
        return asdict(x)
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    return x


def names(values):
    if not isinstance(values, (list, tuple)) or not all(isinstance(x, str) and x for x in values):
        raise ValueError("required must contain capability names")
    return tuple(dict.fromkeys(values))


class Missing(Incompatible):
    def __init__(self, report):
        self.report = report
        super().__init__("missing capabilities: " + ", ".join(report["missing"]))


def worker(resources, plan, dtype, kv_dtype, quant, overrides, mode, backend, cuda, requests):
    audit = active.get()
    if audit is None:
        return
    from ifsim.serving.pd import KERNEL_ENGINE, ROUND_ENGINE
    kind = ("kernel" if requests is KERNEL_ENGINE else "round" if requests is ROUND_ENGINE
            else "continuous" if requests is not None else "static")
    row = dict(device=plain(resources.device), plan=plain(plan), dtype=dtype, kv_dtype=kv_dtype,
               quant=plain(quant), overrides=plain(overrides), performance_model=mode,
               attention_backend=backend, cuda=plain(cuda), kind=kind,
               sfu_gops=resources.profile.sfu_gops if resources.profile else None)
    key = repr(row)
    entry = audit["workers"].setdefault(key, dict(**row, bindings=0, phases=set(), applied=set()))
    entry["bindings"] += 1
    audit["resources"][id(resources)] = entry
    if resources.profile:
        entry["applied"].add("hardware_aware")
    if cuda:
        entry["applied"].add("cuda")
    if backend != "ideal":
        entry["applied"].add(backend)


def applied(name):
    audit = active.get()
    if audit:
        audit["service"].add(name)


def priced(resources, phase, stats):
    report = active.get()
    if not report:
        return
    w = report["resources"].get(id(resources))
    if not w:
        return
    w["phases"].add(phase)
    fields = dict(access="access_kernels", operators="operator_kernels", joint="joint_launches", staged="staged_kernels", ledger="event_count", tensors="tensor_count", fusion="fusions", buffering="pipeline_kernels", transactions="transaction_bytes",
                  network="wire_bytes", kernel_us="setup_ms", events="forks")
    w["applied"].update(section for section, field in fields.items() if stats.get(field))
    if "deferred_bytes" in stats:
        w["applied"].add("cache_state")
    if stats.get("reservation_ms"):
        w["applied"].add("events")


def finish(result, policy, source, audit, options):
    if not hasattr(result, "plan") or not hasattr(result, "__dict__"):
        return result
    workers = []
    used = set(audit["service"])
    for worker in audit["workers"].values():
        used.update(worker["applied"])
        workers.append(dict(worker, applied=sorted(worker["applied"]), phases=sorted(worker["phases"])))
    ext = getattr(result, "metrics", None) or getattr(result, "extensions", {})
    execution = getattr(result, "execution", None) or {}
    if policy:
        used.add("integrated")
        if policy.arena and (execution.get("integrated_memory") or any(
                r.get("integrated_memory") for r in getattr(result, "timeline", ()))):
            used.add("arena")
        if policy.host and "client" in ext:
            used.add("host")
        if policy.trace and (execution.get("integrated_trace") or any(
                r.get("integrated_trace") for r in getattr(result, "timeline", ()))):
            used.add("trace")
    clock = ("client" if "host" in used else "arrival_window" if options.get("traffic")
             else "pool" if hasattr(result, "pd") else "token" if hasattr(result, "timeline") else "phase")
    cfg = policy.describe() if policy else {}
    unused = {k: "no eligible work or no observed charge" for k, v in cfg.items()
              if v and k not in used and k not in ("auto", "required")}
    report = dict(source=source, enabled=bool(policy), effective=cfg, workers=workers,
                  applied=sorted(used), unused=unused, clock=clock,
                  replacement="compiled kernel prices" if policy else "legacy",
                  missing=sorted(set(policy.required if policy else ()) - used))
    # Kept outside dataclass fields so legacy equality, asdict and signatures stay stable.
    object.__setattr__(result, "pricing", report)
    if report["missing"]:
        raise Missing(report)
    return result


def observe(fn, args, kw, policy, source):
    if active.get() is not None:
        return fn(*args, **kw)
    audit = dict(workers={}, resources={}, service=set())
    token = active.set(audit)
    try:
        result = fn(*args, **kw)
        if policy and policy.ledger and hasattr(result, "plan"):
            from ifsim.execution_engine.ownership import attach
            attach(result, kw, policy.ledger)
        return finish(result, policy, source, audit, kw)
    finally:
        active.reset(token)
