"""Safe independent linear projections, all other boundaries serialize."""

GDN = ("gdn_qkv", "gdn_z", "gdn_a", "gdn_b")
LATENT = ("q_down", "q_up", "kv_down", "index_query", "index_key", "index_weight")
GROUPS = {name: set(group) for group in (GDN, LATENT) for name in group}


def forks(steps):
    start = 0
    while start < len(steps):
        head = steps[start]
        names = GROUPS.get(head.op.name)
        if not names or not head.demand or not head.op.shape:
            start += 1
            continue
        owners = {}
        members = []
        i = start
        while i < len(steps):
            x = steps[i]
            name = x.op.name
            if (
                name not in names
                or name in owners
                or x.stage != head.stage
                or x.layer != head.layer
                or not x.op.shape
                or not x.demand
            ):
                break
            # A compiled projection starts only when its low-rank input is ready.
            deps = (
                [owners["q_down"]]
                if name in ("q_up", "index_query") and "q_down" in owners
                else []
            )
            members.append((i, deps))
            owners[name] = i
            i += 1
        if len(members) > 1:
            yield members
        start = i
