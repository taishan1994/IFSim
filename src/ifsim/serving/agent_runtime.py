"""Agent DAG expected-latency and effective-token accounting."""


def summarize(nodes, retries=0, failure_rate=0.0, parallel=True):
    if retries < 0 or not 0 <= failure_rate < 1:
        raise ValueError("invalid agent runtime")
    total = 0.0
    tokens = 0
    levels = {}
    for node in nodes:
        level = int(node.get("level", 0))
        ms = float(node.get("ms", 0))
        levels.setdefault(level, []).append(ms)
        tokens += int(node.get("tokens", 0))
    for values in levels.values():
        total += max(values) if parallel else sum(values)
    expected = total / (1 - failure_rate) * (1 + retries)
    return dict(
        levels=len(levels),
        tool_ms=expected,
        tokens=tokens,
        parallel=parallel,
        source="theoretical_agent_runtime",
    )
