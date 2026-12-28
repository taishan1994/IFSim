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


def partition(total, weights):
    """Stable integer apportionment, independent of lane order."""
    weight=sum(weights.values())
    before=0
    for key,n in sorted(weights.items()):
        yield key,total*(before+n)//weight-total*before//weight if weight else 0
        before+=n


class Sets:
    def __init__(self,cfg):
        self.cfg=cfg
        self.groups=[DeviceCache(cfg.l2_bytes//cfg.sets) for _ in range(cfg.sets)]

    def group(self,key):
        from zlib import crc32
        return self.groups[crc32(key.encode())%len(self.groups)]

    def access(self,key,size,write,back):
        group=self.group(key)
        hits,deferred,evicted=group.access(key,size,write,back)
        if self.cfg.ways and len(group.live)>self.cfg.ways:
            n,d=group.live.popitem(last=False)[1]
            group.total-=n
            evicted+=d
        return hits,deferred,evicted

    def clone(self):
        from copy import copy
        new=copy(self)
        new.groups=[g.clone() for g in self.groups]
        return new


def allocate(cfg):
    return Sets(cfg) if cfg.sets>1 or cfg.ways else DeviceCache(cfg.l2_bytes)


class Domain:
    def __init__(self, cfg):
        self.cfg = cfg
        self.devices = {}
        self.epochs = {}
        for line in cfg.initial:
            cache = self.devices.setdefault(line.device, allocate(cfg))
            if isinstance(cache,Sets):
                cache=cache.group(line.key)
                if cfg.ways and len(cache.live)>=cfg.ways:
                    raise ValueError("snapshot conflicts exceed ways")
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
                for device, entry in sorted(self.devices.items())
                for cache in (entry.groups if isinstance(entry,Sets) else [entry])
                for key, (size, dirty) in cache.live.items()]


class Preview:
    def __init__(self, domain, replica, rank, lanes):
        self.domain = domain
        self.prefix = f"{replica}/{rank}/"
        self.history = {l.id:getattr(l,"history",1) for l in lanes} or {"static":1}
        self.lanes = tuple(l.id for l in lanes) or ("static",)
        self.devices = {}
        self.before = {}

    def cache(self, stage):
        name = self.prefix + str(stage)
        if name not in self.devices:
            self.before[name] = self.domain.epochs.get(name, 0)
            old = self.domain.devices.get(name)
            self.devices[name] = old.clone() if old else allocate(self.domain.cfg)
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
            ids = x.demand.owners or self.lanes
            for tag, size in (("history", history), ("state", state)):
                weights={k:self.history[k] for k in ids}
                if tag!="history" or not any(weights.values()):
                    weights=dict.fromkeys(ids,1)
                for lane,amount in partition(int(size),weights):
                    base=f"{ns}/{tag}/{x.layer}/{x.op.name}/{lane}"
                    if amount:
                        x.detail.setdefault("lane_"+tag,{})[lane]=amount
                    if tag=="history" and cfg.history_page_bytes:
                        width=cfg.history_page_bytes
                        for j in range(0,amount,width):
                            issue(base+f"/page/{j//width}",min(width,amount-j))
                    else:
                        issue(base,amount)
        issue(unique + f"private/{index}", other - history - state)
        issue(unique + f"edge/{index+1}", write, True)
        return hit, whit, dirty, back


def commit(cost):
    for p in cost.pop("_cache_pending", ()):
        p.commit()
