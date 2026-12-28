"""Deterministic theoretical attribution from committed spans to lowered kernels."""


def assign(lowering, spans=()):
    """Allocate committed span time over lowered kernels proportionally.

    The allocation is an analytical attribution rule. It preserves the input
    span total and never claims that a kernel trace was measured.
    """
    layers = (lowering or {}).get("layers", ()) if isinstance(lowering, dict) else ()
    kernels = [
        (int(layer.get("layer", index)), str(kind))
        for index, layer in enumerate(layers)
        for kind in layer.get("operators", ())
    ]
    total = 0.0
    for span in spans or ():
        if isinstance(span, dict):
            start = float(span.get("start_ms", 0))
            end = float(span.get("end_ms", start))
            total += max(0.0, end - start)
    rows = []
    share = total / len(kernels) if kernels else 0.0
    for layer, operator in kernels:
        rows.append(dict(layer=layer, operator=operator, attributed_ms=share))
    return dict(
        kernels=len(kernels),
        total_ms=share * len(rows),
        rows=rows,
        conservation_error=total - share * len(rows),
        source="theoretical_kernel_attribution",
    )
