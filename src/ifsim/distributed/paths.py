"""Optional directed switch links shared by kernel, transfer and cache schedulers."""
from collections import Counter
from dataclasses import dataclass
from math import isfinite

from ifsim.execution_engine.cuda import Kernel


@dataclass(frozen=True)
class Path:
    kind: str
    links: tuple
    src: int | str = "*"
    dst: int | str = "*"

    def __post_init__(self):
        if self.kind not in ("tp", "pp", "ep", "cp", "pd", "return", "draft_tx", "draft_rx",
                             "migrate", "import", "prefetch", "offload", "peer", "*"):
            raise ValueError("unknown path kind")
        if isinstance(self.links, str) or not self.links or len(set(self.links)) != len(self.links):
            raise ValueError("path requires distinct links")
        if any(v != "*" and (type(v) is not int or v < 0) for v in (self.src, self.dst)):
            raise ValueError("invalid endpoint")
        object.__setattr__(self, "links", tuple(self.links))


def configure(cfg):
    links = dict(cfg.links)
    if len(links) != len(cfg.links) or any(not isinstance(k, str) or not k or type(v) not in (float, int)
                                          or v <= 0 or not isfinite(v) for k, v in links.items()):
        raise ValueError("invalid link name or rate")
    routes = tuple(r if isinstance(r, Path) else Path(**r) for r in cfg.paths)
    if bool(links) != bool(routes) or any(set(r.links) - links.keys() for r in routes):
        raise ValueError("each path requires defined links")
    if len({(r.kind, r.src, r.dst) for r in routes}) != len(routes):
        raise ValueError("duplicate route")
    object.__setattr__(cfg, "links", tuple(sorted(links.items())))
    object.__setattr__(cfg, "paths", routes)


def path(cfg, kind, src, dst):
    if not cfg or not getattr(cfg, "paths", None):
        return ()
    chosen = max((r for r in cfg.paths if r.kind in (kind, "*") and r.src in (src, "*")
                  and r.dst in (dst, "*")), default=None,
                 key=lambda r: (r.kind == kind, (r.src == src) + (r.dst == dst)))
    if not chosen:
        return ()
    rates = dict(cfg.links)
    return tuple(("path/" + link, rates[link]) for link in chosen.links)


def demand(cfg, kind, src, dst, portion, loads, capacity):
    for key, gbs in path(cfg, kind, src, dst):
        capacity[key] = gbs * 1e6
        loads[key] = loads.get(key, 0.) + portion


def service(cfg, kind, flows, initial):
    volumes, rates = Counter(), {}
    for a, b, size in flows:
        demand(cfg, kind, a, b, size, volumes, rates)
    elapsed = max([initial] + [n / rates[key] for key, n in volumes.items()])
    return elapsed, {k: n/(elapsed*rates[k]) for k,n in volumes.items() if n}, dict(volumes)


def imported(cfg, e):
    if not cfg or not getattr(cfg, "paths", None):
        return e
    edges = [(f["src"], f["dst"] - e["target_offset"], f["bytes"]) for f in e["flows"]]
    t, usage, volumes = service(cfg, "import", edges, e["link_ms"])
    return dict(e, ms=e["ms"] + t - e["link_ms"], link_ms=t, path_bytes=volumes,
                path_load=usage, port_share=e["link_ms"]/t if t else 1.)


class Routed(Kernel):
    """Preserve Kernel's tuple layout, equality and unpacking for old clients."""


def attach(step, volumes):
    if not volumes:
        return
    k = Routed(*step.op)
    k.path_bytes = dict(volumes)
    step.op = k
    step.detail["path_bytes"] = k.path_bytes


def family(name):
    if name == "pipeline":
        return "pp"
    if name in ("dispatch", "combine"):
        return "ep"
    if name.startswith(("gdn_", "cp_", "pcp_", "dcp_", "ulysses_")):
        return "cp"
    return "tp"
