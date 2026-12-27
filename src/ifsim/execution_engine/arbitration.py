"""Shared fluid-service allocator for DAGs, PP stages and copies."""
from collections import Counter

EPS=1e-12

def rates(demands, available=None):
    """Max-min fair fractions of isolated service rates, with unit resource caps."""
    speed = [0.0]*len(demands)
    active = set(range(len(speed)))
    residual = dict(available or {})
    while active:
        slope = Counter()
        for i in active:
            slope.update(demands[i])
        step = min(1-max(speed[i] for i in active),
                   min((residual.get(k, 1)/v for k, v in slope.items() if v > 0), default=1))
        for i in active:
            speed[i] += step
        for key, amount in slope.items():
            residual[key] = max(0, residual.get(key, 1)-amount*step)
        active = {i for i in active if speed[i] < 1-EPS and
                  not any(v and residual[k] < EPS for k, v in demands[i].items())}
    return speed


def arbitrate(demands, copies, priority):
    if priority == "fair" or not copies:
        return rates(demands)
    first, second = demands[:copies], demands[copies:]
    if priority == "compute_first":
        first, second = second, first
    speed = rates(first)
    residual = {}
    for v, use in zip(speed, first):
        for key, amount in use.items():
            residual[key] = max(0, residual.get(key, 1)-v*amount)
    rest = rates(second, residual)
    return rest+speed if priority == "compute_first" else speed+rest
