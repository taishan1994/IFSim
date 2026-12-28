"""Shared acceptance gate for required fine theoretical SLO bounds."""


def failures(result):
    pricing = getattr(result, "pricing", {}) or {}
    robust = pricing.get("fine_robust", {}) or {}
    if not robust.get("required"):
        return []
    if not robust.get("enabled"):
        return ["fine_robust:unavailable"]
    return ["fine_robust:" + str(x) for x in robust.get("violations", ())]


def records(result, scenario="base", seed=None):
    pricing = getattr(result, "pricing", {}) or {}
    robust = pricing.get("fine_robust", {}) or {}
    return tuple(
        {
            "scenario": scenario,
            "seed": seed,
            "constraint": item,
            "observed": robust.get(item.replace("max_", "").replace("min_", ""), {}),
            "source": "fine_robust",
        }
        for item in robust.get("violations", ())
    )
