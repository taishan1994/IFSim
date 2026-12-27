"""Gaussian copula for request lengths, and nonhomogeneous Poisson arrivals."""

from math import isfinite, sqrt
from random import Random
from statistics import NormalDist


def uniforms(config, seed, n):
    rho = config.get("length_correlation", 0)
    lag = config.get("lag_correlation", 0)
    if not all(type(x) in (int, float) and -1 <= x <= 1 for x in (rho, lag)):
        raise ValueError("correlation outside [-1,1]")
    rng = Random(f"copula/{seed}")
    cdf = NormalDist().cdf
    a = b = 0
    for i in range(n):
        r = lag if i else 0
        a = r * a + sqrt(1 - r * r) * rng.gauss(0, 1)
        b = r * b + sqrt(1 - r * r) * rng.gauss(0, 1)
        yield cdf(a), cdf(rho * a + sqrt(1 - rho * rho) * b)


def piecewise(schedule):
    if not isinstance(schedule, (list, tuple)) or not schedule:
        raise ValueError("expected [start_ms,qps] pairs")
    last = -1
    for t, rate in schedule:
        if not isfinite(t) or not isfinite(rate) or t <= last or rate < 0:
            raise ValueError("invalid schedule")
        last = t
    if schedule[0][0] != 0 or schedule[-1][1] <= 0:
        raise ValueError("schedule must start at zero and finish with positive rate")

    def advance(t, hazard):
        for i, (start, rate) in enumerate(schedule):
            if i + 1 == len(schedule):
                return t + 1000 * hazard / rate
            end = schedule[i + 1][0]
            if end <= t:
                continue
            mass = (end - t) * rate / 1000
            if rate and mass >= hazard:
                return t + 1000 * hazard / rate
            hazard -= mass
            t = end
        raise ValueError("empty schedule")

    return advance
