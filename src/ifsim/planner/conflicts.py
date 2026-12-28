"""Minimal explanation for rejected theoretical candidates."""


def explain(failures):
    items = sorted(set(str(x) for x in failures if x))
    return dict(
        minimal=items,
        count=len(items),
        satisfiable=not items,
        source="planner_constraint_explanation",
    )
