"""Attach the shared fine-model evidence to search and billing rows."""


def attach(target, result):
    pricing = getattr(result, "pricing", {}) or {}
    target["fine_search"] = pricing.get("fine_search", {})
    target["fine_robust"] = pricing.get("fine_robust", {})
    target["fine_charge"] = pricing.get("fine_charge", {})
    target["fine_contract"] = pricing.get("fine_contract", {})
    target["fine_event_replay"] = pricing.get("fine_event_replay", {})
    target["fine_multi_search"] = pricing.get("fine_multi_search", {})
    target["calibration"] = pricing.get("calibration", {})
    target["cost_basis"] = pricing.get("cost_basis", {})
    return target
