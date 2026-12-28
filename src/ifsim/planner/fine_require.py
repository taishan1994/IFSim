"""Strict checks for explicitly requested fine theoretical charges."""


def missing(charge, projection, effects):
    if not charge.get("enabled"):
        return ["fine_charge@enabled"]
    rows = (effects or {}).get("models", {})
    result = []
    for name in charge.get("selected", ()):
        if name not in rows:
            result.append("fine_charge:" + name)
    if projection.get("supported") is False:
        result.append("fine_charge@prediction")
    return result
