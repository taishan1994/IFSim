"""Conditional sibling outcomes and prefix-closed tree selection."""

from collections import defaultdict
from math import isfinite


class Tree:
    def __init__(self, nodes, k, policy):
        if not isinstance(nodes, (list, tuple)) or not nodes:
            raise ValueError("expected nonempty nodes")
        self.children = defaultdict(list)
        self.p = {0: 1}
        depths = {0: 0}
        for i, (parent, p) in enumerate(nodes, 1):
            if type(parent) is not int or parent not in depths or not 0 <= p <= 1:
                raise ValueError("invalid parent or probability")
            depths[i] = depths[parent] + 1
            if depths[i] > k:
                raise ValueError("node exceeds k")
            self.p[i] = p
            self.children[parent].append(i)
        for siblings in self.children.values():
            if sum(self.p[i] for i in siblings) > 1 + 1e-12:
                raise ValueError("sibling mass exceeds one")
            siblings.sort(key=lambda i: -self.p[i])
        if policy is not None and (
            not isinstance(policy, dict)
            or set(policy) - {"fixed_rows", "level_rows"}
            or any(not isfinite(v) or v < 0 for v in policy.values())
        ):
            raise ValueError("invalid tree policy")
        self.policy = policy
        self.width = max(map(len, self.children.values()))

    def select(self, n, budget, history, hidden, pressure, quote=None):
        choices = []
        caps = range(1, self.width + 1) if self.policy is not None else [self.width]
        cfg = self.policy or {}
        for cap in caps:
            levels = []
            reach = {0: 1}
            expected = rows = 1
            for depth in range(1, n + 1):
                reach = {
                    i: r * self.p[i]
                    for parent, r in reach.items()
                    for i in self.children.get(parent, [])[:cap]
                }
                rows += len(reach)
                if not reach or rows > budget:
                    break
                expected += sum(reach.values())
                levels.append(list(reach))
                service = (
                    cfg.get("fixed_rows", 16) / pressure
                    + rows * (1 + history / hidden)
                    + depth * cfg.get("level_rows", 1)
                )
                bill = None
                if quote and self.policy is not None:
                    bill = quote(tuple(map(len,levels)),expected)
                    if not bill:
                        continue
                    service = bill["ms"]
                choices.append(
                    {
                        **({"price":bill} if bill else {}),
                        "cap": cap,
                        "levels": levels.copy(),
                        "expected": expected,
                        "score": expected / service,
                    }
                )
        if not choices:
            return None
        best = (
            max(choices, key=lambda x: x["score"])
            if self.policy is not None
            else choices[-1]
        )
        return dict(
            best, trials=[(v["cap"], len(v["levels"]), v["score"]) for v in choices],
            **({"bills":[v["price"] for v in choices]} if "price" in best else {})
        )

    def sample(self, levels, rng):
        path = []
        prev = 0
        reach = {0: 1}
        probabilities = []
        for level in levels:
            children = {
                i: r * self.p[i]
                for parent, r in reach.items()
                for i in self.children.get(parent, [])
                if i in level
            }
            mass = sum(reach.values())
            probabilities.append(sum(children.values()) / mass if mass else 0)
            reach = children
            if prev is None:
                continue
            u = rng.random()
            for i in self.children.get(prev, []):
                if i in level:
                    u -= self.p[i]
                    if u < 0:
                        path.append(i)
                        prev = i
                        break
            else:
                prev = None
        return path, probabilities
