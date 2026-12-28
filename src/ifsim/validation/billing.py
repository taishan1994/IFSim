"""Reconcile compiled timelines against their summaries and client observations."""

from collections import Counter
from itertools import pairwise
from math import isclose, isfinite


def same(a, b):
    return isclose(a, b, rel_tol=1e-9, abs_tol=1e-8)


def volume(a, b):
    return isclose(a, b, rel_tol=1e-13, abs_tol=1e-4)


def check_kernel_bill(trace):
    kernels, s = trace["kernels"], trace["summary"]
    if not (
        len(kernels) == s["kernels"]
        and all(
            isfinite(k["ms"]) and k["ms"] >= 0 and k["hbm_bytes"] >= 0 for k in kernels
        )
        and same(sum(k["ms"] for k in kernels), s["ms"])
        and same(s["base_ms"] + s["delta_ms"], s["ms"])
        and volume(sum(k["hbm_bytes"] for k in kernels), s["hbm_bytes"])
        and volume(sum(k.get("wire_bytes", 0) for k in kernels), s.get("wire_bytes", 0))
    ):
        return False
    if "transaction_bytes" in s:
        if not (
            volume(
                sum(k.get("sector_bytes", 0) for k in kernels), s["transaction_bytes"]
            )
            and volume(
                sum(k.get("l2_hit_bytes", 0) for k in kernels), s["l2_hit_bytes"]
            )
        ):
            return False
    forks = {}
    flow_ids = set()
    hidden = Counter()
    for k in kernels:
        if "accesses" in k and not volume(sum(v["issued"] for v in k["accesses"]), k["sector_bytes"]):
            return False
        if "hidden_ms" in k:
            if k["hidden_ms"] < -1e-9 or not same(k["network_raw_ms"], k["ms"] + k["hidden_ms"]):
                return False
            if k.get("overlap_chunk") is not None:
                window = k["stage"], k["layer"], k["overlap_chunk"]
                hidden[window] += k["hidden_ms"]
                if hidden[window] > k["overlap_window_ms"] + 1e-9:
                    return False
            elif k["hidden_ms"] > k["overlap_window_ms"] + 1e-9:
                return False
        if "flow_records" in k:
            tx, rx = Counter(), Counter()
            for f in k["flow_records"]:
                if f["id"] in flow_ids or f["src"] == f["dst"] or f["bytes"] <= 0:
                    return False
                flow_ids.add(f["id"])
                tx[f["src"]] += f["bytes"]
                rx[f["dst"]] += f["bytes"]
            if not (
                tx == {int(i): v for i, v in k["tx_bytes"].items()}
                and rx == {int(i): v for i, v in k["rx_bytes"].items()}
                and volume(sum(tx.values()), k["wire_bytes"])
                and volume(2 * sum(tx.values()), k["endpoint_bytes"])
                and volume(max((*tx.values(), *rx.values()), default=0), k["critical_bytes"])
            ):
                return False
        if "sector_bytes" in k and not volume(
            k["sector_bytes"] + k.get("writeback_bytes", 0),
            k["hbm_bytes"] + k["l2_hit_bytes"] + k.get("deferred_bytes", 0)
        ):
            return False
        if "fork" in k:
            forks.setdefault(k["fork"], []).append(k)
    for group in forks.values():
        if not (
            same(sum(k["ms"] - k.get("ownership_ms", 0) for k in group), group[0]["fork_ms"])
            and same(max(k["fork_end_ms"] for k in group), group[0]["fork_ms"])
        ):
            return False
        for k in group:
            if k["fork_end_ms"] + 1e-8 < k["fork_start_ms"] + k["isolated_ms"]:
                return False
    return True


def memory(row):
    return (
        min(
            row[k]
            for k in (
                "extra_live_bytes",
                "padding_bytes",
                "holes_bytes",
                "logical_bytes",
            )
        )
        >= 0
        and volume(
            row["extra_extent_bytes"], row["extra_live_bytes"] + row["holes_bytes"]
        )
        and volume(
            row["peak_bytes"],
            row["logical_bytes"] + row["padding_bytes"] + row["extra_extent_bytes"],
        )
    )


def tokens(row):
    ts = row["token_ms"]
    gpu = row.get("device_token_ms", ts)
    if not ts or len(ts) != len(gpu) or any(a > b + 1e-8 for a, b in zip(gpu, ts)):
        return False
    if any(a > b + 1e-8 for a, b in pairwise(gpu)):
        return False
    if not (
        same(ts[0] - row["arrival_ms"], row["ttft_ms"])
        and same(ts[-1] - row["arrival_ms"], row["latency_ms"])
        and same(ts[-1], row.get("end_ms", row.get("completion_ms", ts[-1])))
    ):
        return False
    if "tpot_ms" in row:
        return (
            same(row["tpot_ms"], (ts[-1] - ts[0]) / (len(ts) - 1))
            if len(ts) > 1
            else row["tpot_ms"] is None
        )
    return True


def reconcile(x, options):
    execution = getattr(x, "execution", None) or {}
    metrics = getattr(x, "metrics", {})
    ext = getattr(x, "extensions", {})
    timeline = getattr(x, "timeline", ())
    checks = {}

    def check(key, ok):
        checks["integrated." + key] = (
            "skipped" if ok is None else "checked" if ok else "failed"
        )

    from .attribution import schedule, phase, micro_summaries

    if hasattr(x, "stages"):
        records_by_phase = schedule(x)
        check(
            "attribution",
            all(r["reconciled"] for r in records_by_phase.values())
            if records_by_phase
            else None,
        )
    else:
        summaries = [s for t in timeline if "integrated" in t
                     for s in (micro_summaries(t) or [t["integrated"]])]
        check(
            "attribution",
            all(phase(r)["reconciled"] for r in summaries) if summaries else None,
        )
    traces = list(execution.get("integrated_trace", ()))
    traces.extend(trace for t in timeline if t.get("integrated_trace")
                  for trace in ((t.get("pipeline") or {}).get("micro_traces") or [t["integrated_trace"]]))
    check("kernels", all(map(check_kernel_bill, traces)) if traces else None)
    stages = execution.get("integrated_memory", [])
    pools = [row for t in timeline for row in t.get("integrated_memory", ())]
    pools.extend(stages)
    if pools:
        ok = all(map(memory, pools))
        if stages:
            ok &= len(stages) == len(x.stages) and all(
                volume(r["peak_bytes"], m.total) for r, m in zip(stages, x.stages)
            )
            ok &= not x.fits or x.peak.total <= execution["integrated_capacity_bytes"]
        check("residency", ok)
    else:
        check("residency", None)
    if "payload_bytes" in metrics and getattr(x, "pd", None) and x.pd.trace:
        moved = sum(
            (t["end_ms"] - t["start_ms"]) * sum(t["rates_gbs"]) * 1e6
            for t in timeline
            if t.get("kind") == "network"
        )
        check("pd_bytes", volume(moved, metrics["payload_bytes"]))
    records = ext.get("client", {}).get("requests", getattr(x, "requests", ()))
    if "pipeline" in ext and "client" not in ext:
        from ifsim.serving.client import request_samples

        records = request_samples(x, options.get("output", 128))
    rows = [r for r in records if "token_ms" in r]
    check("clocks", all(map(tokens, rows)) if rows else None)
    if hasattr(x, "traffic") and "runs" in metrics:
        c = x.traffic
        runs = metrics["runs"]
        if runs and all("busy_by_role" in r for r in runs):
            check(
                "card_ms",
                all(
                    same(sum(r["busy_by_role"].values()), r["busy_card_ms"])
                    and r["busy_card_ms"] + r["loading_card_ms"]
                    <= r["card_ms"] + max(1e-8, r["card_ms"] * 1e-9)
                    for r in runs
                ),
            )
        if (
            rows
            or getattr(x, "tasks", None)
            or metrics.get("integrated", {}).get("elastic")
        ):
            counts = {}
            for r in rows:
                seed = r["seed"]
                counts[seed] = counts.get(seed, 0) + sum(
                    c.warmup_ms <= t < c.horizon for t in r["token_ms"]
                )
            check(
                "window",
                all(
                    same(
                        counts.get(a["seed"], 0) * 1000 / c.duration_ms, a["output_tps"]
                    )
                    for a in metrics["runs"]
                )
                and same(
                    metrics["output_tps"],
                    sum(a["output_tps"] for a in metrics["runs"])
                    / len(metrics["runs"]),
                ),
            )
    elif rows:
        start = min(r["arrival_ms"] for r in rows)
        elapsed = max(r["token_ms"][-1] for r in rows) - start
        check(
            "throughput",
            same(elapsed, getattr(x, "elapsed_ms", elapsed))
            and same(
                x.output_tps, 1000 * sum(len(r["token_ms"]) for r in rows) / elapsed
            ),
        )
    elif hasattr(x, "stages") and x.decode_intervals:
        check(
            "decode",
            len(x.decode_intervals) == options.get("output", 128) - 1
            and same(sum(x.decode_intervals), len(x.decode_intervals) * x.tpot_ms),
        )
    return checks
