"""Resolve conditional acceptance and reusable prefix blocks before pricing."""

from collections import OrderedDict
from math import fsum, isclose, isfinite

from ifsim.hardware.core import dimensions


def overlap(target, draft):
    def valid(x):
        return (
            x
            and all(isfinite(p) and p >= 0 for p in x)
            and isclose(fsum(x), 1, abs_tol=1e-10)
        )

    if len(target) != len(draft) or not valid(target) or not valid(draft):
        raise ValueError("two normalized distributions on the same vocabulary required")
    return min(1.0, fsum(min(x, y) for x, y in zip(target, draft)))


def reuse(history, current, capacity, block, available):
    dimensions(block=block)
    if type(capacity) is not int or capacity < 0:
        raise ValueError("capacity must count whole blocks")
    cache = OrderedDict()
    trie = {}

    def keys(tokens, n):
        parent = 0
        for i in range(block, n + 1, block):
            parent = trie.setdefault(
                (parent, tuple(tokens[i - block : i])), len(trie) + 1
            )
            yield parent

    for tokens in history:
        for key in keys(tokens, len(tokens)):
            cache[key] = None
            cache.move_to_end(key)
            if len(cache) > capacity:
                cache.popitem(last=False)
    hit = 0
    for key in keys(current, available):
        if key not in cache:
            break
        hit += block
    return {
        "cached_tokens": hit,
        "hit_rate": hit / len(current),
        "resident_blocks": len(cache),
        "capacity": capacity,
    }


def resolve(options, experiment, distributions=None, cache=None):
    report = {}
    if distributions is not None:
        spec = dict(experiment.get("speculation", {}))
        if (
            "acceptance" in spec
            or "accepted" in spec
            or len(distributions) != spec.get("k")
        ):
            raise ValueError(
                "provide one conditional distribution pair per speculative depth, without a second acceptance source"
            )
        values = [overlap(**pair) for pair in distributions]
        experiment["speculation"] = dict(spec, acceptance=values)
        report["acceptance"] = values
    if cache is not None:
        prompt = options.get("prompt", 512)
        if len(cache["current"]) != prompt or any(
            options.get(k) for k in ("prefix", "cached_tokens", "kv_source")
        ):
            raise ValueError("provide only a matching private prefix trace")
        n = prompt - (options.get("logits_to_keep", 1) or prompt)
        result = reuse(**cache, block=options.get("block", 1), available=n)
        options["cached_tokens"] = result["cached_tokens"]
        report["cache"] = result
    return report


def bounds(watts):
    pair = watts if isinstance(watts, (tuple, list)) else [watts, watts]
    if (
        len(pair) != 2
        or not all(isfinite(x) for x in pair)
        or not 0 <= pair[0] <= pair[1]
    ):
        raise ValueError("expected ordered nonnegative watts")
    return pair
