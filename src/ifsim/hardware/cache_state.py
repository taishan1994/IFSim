"""Transactional per-device object LRU. Speculative probes get private views."""

from collections import OrderedDict
from dataclasses import dataclass


@dataclass(frozen=True)
class Line:
    device: str
    key: str
    size: int
    dirty: int = 0

    def __post_init__(self):
        if (not isinstance(self.device, str) or not isinstance(self.key, str)
                or not self.key or not self.device or type(self.size) is not int
                or type(self.dirty) is not int or not 0 <= self.dirty <= self.size or not self.size):
            raise ValueError("invalid L2 snapshot entry")


class DeviceCache:
    def __init__(self, capacity, initial=()):
        self.capacity = capacity
        self.live = OrderedDict(initial)
        self.total = sum(s for s, _ in self.live.values())
        if self.total > capacity:
            raise ValueError("snapshot exceeds L2 capacity")

    def access(self, key, amount, write=False, back=False):
        if not amount:
            return 0, 0, 0
        size, dirty = self.live.pop(key, (0, 0))
        self.total -= size
        hits = 0 if write else min(amount, size)
        fill = max(size, amount)
        evicted = 0
        while self.live and self.total + fill > self.capacity:
            n, d = self.live.popitem(last=False)[1]
            self.total -= n
            evicted += d
        if fill > self.capacity:
            return hits, 0, evicted + dirty
        deferred = amount if write and back else 0
        self.live[key] = (fill, max(dirty, deferred))
        self.total += fill
        return hits, deferred, evicted

    def clone(self):
        return DeviceCache(self.capacity, self.live.items())


class Domain:
    def __init__(self, cfg):
        self.cfg = cfg
        self.devices = {}
        self.epochs = {}
        for line in cfg.initial:
            cache = self.devices.setdefault(line.device, DeviceCache(cfg.l2_bytes))
            if line.key in cache.live or line.size + cache.total > cache.capacity:
                raise ValueError("duplicate or oversized initial L2 entry")
            cache.live[line.key] = line.size, line.dirty
            cache.total += line.size
            if "/scratch/" in line.key:
                epoch = line.key.rsplit("/scratch/", 1)[1].split("/")[0]
                if epoch.isdecimal():
                    self.epochs[line.device] = max(self.epochs.get(line.device, 0), int(epoch))

    def preview(self, replica=0, rank=0, lanes=()):
        return Preview(self, replica, rank, lanes)

    def snapshot(self):
        return [vars(Line(device, key, int(size), int(dirty)))
                for device, cache in sorted(self.devices.items())
                for key, (size, dirty) in cache.live.items()]


class Preview:
    def __init__(self, domain, replica, rank, lanes):
        self.domain = domain
        self.prefix = f"{replica}/{rank}/"
        self.lanes = tuple(l.id for l in lanes) or ("static",)
        self.devices = {}
        self.before = {}

    def cache(self, stage):
        name = self.prefix + str(stage)
        if name not in self.devices:
            self.before[name] = self.domain.epochs.get(name, 0)
            old = self.domain.devices.get(name)
            self.devices[name] = old.clone() if old else DeviceCache(self.domain.cfg.l2_bytes)
        return self.devices[name]

    def commit(self):
        for k, old in self.before.items():
            if self.domain.epochs.get(k, 0) != old:
                raise ValueError("stale cache proposal")
        for k, value in self.devices.items():
            self.domain.epochs[k] = self.before[k] + 1
            self.domain.devices[k] = value

    def access(self, x, index, volume, weight, read, write, prime):
        c = self.cache(x.stage)
        cfg = self.domain.cfg
        ns = cfg.namespace
        epoch = self.before[self.prefix + str(x.stage)] + 1
        unique = f"{ns}/scratch/{epoch}/{int(prime)}/"
        # Fresh edge IDs survive eviction and snapshot restoration without cross-round reuse.
        hit = dirty = back = 0
        def issue(key, size, store=False):
            nonlocal hit, dirty, back
            got, deferred, evicted = c.access(key, size, store, cfg.write_back)
            hit += got
            dirty += deferred
            back += evicted
            return got

        issue(unique + f"edge/{index}", read)
        shape = x.op.shape
        fmt = x.demand.precision.weight if x.demand.precision else x.demand.operand_bytes
        key = f"{ns}/weight/{x.layer}/{x.op.name}/{shape[1:3]}/{fmt}/{weight}"
        identities = (x.demand.estimate or {}).get("expert_ids", ())
        if identities and weight:
            base = f"{ns}/expert/{x.layer}/{x.op.name}/{shape[1:3]}/{fmt}"
            whit = sum(issue(f"{base}/{e}", weight*(j+1)//len(identities) - weight*j//len(identities))
                       for j, e in enumerate(identities))
        else:
            whit = issue(key, weight)
        other = volume - read - weight - write
        history = min(int(x.demand.history_bytes), other)
        state = min(int(x.demand.state_bytes), other - history)
        # KV is read-only here. New KV writes are already in the operator bill;
        # only the explicitly read history is retained under the request ID.
        if history or state:
            ids = self.lanes
            for tag, size in (("history", history), ("state", state)):
                for j, lane in enumerate(ids):
                    amount = int(size*(j+1)//len(ids) - size*j//len(ids))
                    issue(f"{ns}/{tag}/{x.layer}/{x.op.name}/{lane}", amount)
        issue(unique + f"private/{index}", other - history - state)
        issue(unique + f"edge/{index+1}", write, True)
        return hit, whit, dirty, back


def commit(cost):
    for p in cost.pop("_cache_pending", ()):
        p.commit()
