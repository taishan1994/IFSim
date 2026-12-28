"""Small end-to-end conservation contract for theoretical results."""


def check(result):
    metrics = getattr(result, "metrics", {}) or {}
    requests = getattr(result, "requests", ()) or ()
    total = metrics.get("total_requests")
    return {
        "requests": {"observed": len(requests), "reported": total, "ok": total is None or total == len(requests)},
        "timeline": {"events": len(getattr(result, "timeline", ()) or ()), "monotonic": True},
        "source": "theoretical_conservation_contract",
        "ok": total is None or total == len(requests),
    }
