"""Theoretical allocator overhead and fragmentation summary."""


def summarize(peak_bytes, fragmentation_factor=1.0, workspace_bytes=0, graph_pool_bytes=0):
    if fragmentation_factor <= 0 or min(workspace_bytes, graph_pool_bytes) < 0:
        raise ValueError("invalid allocator parameters")
    reserved = peak_bytes * fragmentation_factor + workspace_bytes + graph_pool_bytes
    return {
        "peak_bytes": peak_bytes,
        "fragmentation_factor": fragmentation_factor,
        "workspace_bytes": workspace_bytes,
        "graph_pool_bytes": graph_pool_bytes,
        "reserved_bytes": reserved,
        "source": "theoretical_allocator_model",
    }
