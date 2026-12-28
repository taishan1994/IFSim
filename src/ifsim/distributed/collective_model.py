"""Physical-fabric collective cost model."""


def collective(volume, ranks, bandwidth, algorithm="ring", hops=1):
    if volume < 0 or ranks < 1 or bandwidth <= 0 or hops < 1:
        raise ValueError("invalid collective")
    factor = 2 * (ranks - 1) / ranks if algorithm == "ring" else 2
    ms = volume * factor * hops / (bandwidth * 1e6)
    return dict(
        volume=volume,
        ranks=ranks,
        algorithm=algorithm,
        hops=hops,
        ms=ms,
        source="theoretical_collective",
    )
