"""Resident Decode cohorts. Advance only committed submissions per replica."""

from math import ceil

from ifsim.serving.continuous import Lane
from ifsim.serving.schedule import Incompatible


class Background:
    def __init__(self, batch, history, steps, plan, model, block):
        self.batch = batch
        self.history = history
        self.steps = steps
        self.window = model.window or model.context
        self.context = model.context
        self.block = block
        self.next = [0] * plan.dp
        self.ready = [0.0] * plan.dp

    def state(self, d, now):
        done = self.next[d]
        waiting = now < self.ready[d]
        if not waiting and self.steps is not None and done >= self.steps:
            return None
        start = self.history + done
        b = 0 if waiting else self.batch
        if b and start + 1 > self.context:
            raise Incompatible("resident decode exceeds context")
        return {
            "rows": b,
            "history": start,
            "pages": self.batch
            * ceil(min(self.window, start + int(bool(b))) / self.block),
        }

    def merge(self, parts, state):
        if not state:
            return parts
        bg = [
            Lane(f"bg-{i}", state["history"], 1, True, True, 0)
            for i in range(state["rows"])
        ]
        return [
            (list(g) + bg, n + state["pages"], held + self.batch - len(bg))
            for g, n, held in parts
        ]

    def commit(self, d, end, state):
        if state and state["rows"]:
            self.next[d] += 1
            self.ready[d] = end
