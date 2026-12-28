"""Bounds prove exclusions. Estimates only define evaluation order."""

from dataclasses import dataclass, replace
from ifsim.hardware.core import dimensions
from ifsim.hardware.device import DEVICES, UnsupportedPrecision
from ifsim.serving.schedule import Incompatible
from .integration import parse


@dataclass(frozen=True)
class Screening:
    top: int | None = None
    critical: tuple = ()
    priority: str = "fast"

    def __post_init__(self):
        if self.top is not None:
            dimensions(top=self.top)
        for n in self.critical:
            dimensions(batch=n)
        if self.priority not in ("fast", "grid", "capacity"):
            raise ValueError("unexpected screening order")

    def order(self, grid, model, options, variants, cards, limits, static, chunks):
        from .certificate import settings
        from .evaluate import predict

        seen = set()
        rows = []
        for i, (layout, v, b, qps, chunk) in enumerate(grid):
            p = replace(layout, batch=b) if b is not None else layout
            key = p, v, qps, chunk
            if key in seen:
                continue
            seen.add(key)
            opts = settings(options, variants[v], {})
            if chunks:
                opts["prefill_chunk_size"] = chunk
            info = dict(priority=self.priority)
            proof = bound(p, opts, cards, limits, static)
            if static and not opts.get("experiment"):
                policy = parse(opts.get("integrated"))
                delay = (
                    (policy.host.inbound_ms + policy.host.outbound_ms)
                    if policy and policy.host
                    else 0.0
                )
                if delay:
                    info["output_tps"] = (
                        p.requests * opts.get("output", 128) * 1000 / delay
                    )
            score = i
            if self.priority != "grid":
                score = -(qps or p.requests)
            if proof:
                info["proof"] = proof
            elif static and self.priority == "fast" and not opts.get("experiment"):
                try:
                    x = predict(model, p, **dict(opts, exact_decode=False))
                    info.update(midpoint_tps=x.output_tps, midpoint_fits=x.fits)
                    score = -x.output_tps
                except (Incompatible, UnsupportedPrecision) as e:
                    info["estimate_failed"] = str(e)
            rows.append((score, (p, v, None, qps, chunk), info))
        n = 0
        for _, item, info in sorted(rows, key=lambda r: r[0]):
            if "proof" not in info:
                info["critical"] = item[0].batch in self.critical
                if self.top is not None and n >= self.top and not info["critical"]:
                    info["pending"] = True
                n += 1
            yield item, info


def bound(p, opts, cards, limits, static):
    if p.cards > cards:
        return dict(
            metric="cards", lower=p.cards, upper=cards, source="physical_devices"
        )
    if not static:
        return None
    policy = parse(opts.get("integrated"))
    cap = min(
        limits.get("max_peak_bytes", float("inf")),
        opts.get("device", DEVICES["h100"]).gib * 2**30,
    )
    if policy and policy.arena and policy.arena.capacity_bytes:
        cap = min(cap, policy.arena.capacity_bytes)
    reserve = opts.get("reserve", 2.0) * 2**30
    if reserve > cap + 1e-9:
        return dict(metric="peak_bytes", lower=reserve, upper=cap, source="reserve")
    if policy and policy.host and not opts.get("experiment"):
        h = policy.host
        delay = h.inbound_ms + h.outbound_ms
        limit = limits.get("max_ttft_ms")
        if limit is not None and delay > limit + 1e-9:
            return dict(
                metric="ttft_ms", lower=delay, upper=limit, source="host_transport"
            )
    return None


def summarize(records):
    counts = {
        s: sum(r["status"] == s for r in records)
        for s in ("accepted", "rejected", "pruned", "pending")
    }
    pending = [r for r in records if r["status"] == "pending"]
    passed = [r for r in records if r["status"] == "accepted"]
    bounds = {}
    for k in ("qps", "concurrency", "output_tps"):
        lo = max((r["worst"][k] or 0 for r in passed), default=0)
        unknown = [r["screening"].get(k) for r in pending]
        if k == "qps" and all(r["qps"] is None for r in records):
            continue
        if any(v is None for v in unknown):
            hi = None
        else:
            hi = max([lo, *unknown])
        bounds[k] = [lo, hi]
    return dict(
        counts=counts,
        pending=len(pending),
        capacity_bounds=bounds,
        scope="reviewed_only" if pending else "finite_grid",
        proofs=[r["screening"]["proof"] for r in records if "proof" in r["screening"]],
    )
