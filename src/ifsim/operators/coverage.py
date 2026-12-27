"""Analytic scenarios. All rates in SI units, times in seconds unless named otherwise."""
from math import expm1, log1p

from ..hardware.core import dimensions


def expert_coverage(experts, top, tokens):
    dimensions(experts=experts, top=top, tokens=tokens)
    if top > experts:
        raise ValueError("top exceeds experts")
    mean = experts if top == experts else -experts*expm1(tokens*log1p(-top/experts))
    return dict(minimum=top, uniform=mean, maximum=min(experts, top*tokens))
