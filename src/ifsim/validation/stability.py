"""Finite-horizon feasibility evidence. Never extrapolate untested QPS."""

from dataclasses import dataclass
from ifsim.hardware.core import dimensions, positive
from .blind import diagnostics


@dataclass(frozen=True)
class Stability:
    windows_ms: tuple = ()
    min_tail: int = 100
    max_slope_qps: float | None = None
    max_p95_ms: float | None = None
    max_p99_ms: float | None = None

    def __post_init__(self):
        dimensions(min_tail=self.min_tail)
        for t in self.windows_ms:
            positive(window=t)
        for t in (self.max_p95_ms, self.max_p99_ms):
            if t is not None:
                positive(tail=t)
        if self.max_slope_qps is not None:
            from ifsim.planner.integration import nonnegative

            nonnegative(slope=self.max_slope_qps)

    def expand(self, cases, base):
        extra = {}
        for t in sorted(set(self.windows_ms) - {base}):
            name = f"window/{t}"
            if name in cases:
                raise ValueError("duplicate window case")
            cases[name] = {}
            extra[name] = t
        return extra

    def check(self, x, rows):
        for row, run in zip(rows, x.metrics["runs"], strict=True):
            detail = row["stability"] = diagnostics(run, self.min_tail)
            detail["duration_ms"] = x.traffic.duration_ms
            fail = row["failures"]
            if (
                self.max_slope_qps is not None
                and detail["backlog_slope_qps"] > self.max_slope_qps
            ):
                fail.append("backlog_slope")
            if detail["samples"] < self.min_tail:
                fail.append("insufficient_tail")
                row["latency_p99_ms"] = None
                continue
            for key, limit in (("p95", self.max_p95_ms), ("p99", self.max_p99_ms)):
                value = run["latency_ms"][key]
                detail[key + "_ms"] = value
                if limit is not None and value > limit:
                    fail.append("tail_" + key)

    def bounds(self, records):
        passed = {
            r["qps"]
            for r in records
            if r.get("status") == "accepted" and not r["reasons"]
        }
        pending = {
            r["qps"]
            for r in records
            if r.get("status") == "pending"
            or any("insufficient" in reason for reason in r["reasons"])
        } - passed
        for record in records:
            record["qps_grid"] = dict(
                feasible=max(passed, default=None),
                unresolved=sorted(pending),
                upper=max(passed | pending, default=None),
                finite_window=True,
            )
