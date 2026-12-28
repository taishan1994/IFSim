"""Lower dynamic experiments before worker construction, preserving the caller's objects."""

from dataclasses import replace
from .integration import Host


def output(
    top_k=1,
    top_p=1.0,
    temperature=False,
    penalties=False,
    cpu_cores=1,
    tokenize_tps=None,
    detokenize_tps=None,
    queue_ms=0.0,
    scheduler_ms=0.0,
    rtt_ms=0.0,
    network_gbs=None,
    bytes_per_token=4,
    stream_tokens=1,
    sample=True,
):
    from ifsim.hardware.core import positive
    from .integration import nonnegative

    nonnegative(queue=queue_ms, rtt=rtt_ms, scheduler=scheduler_ms)
    for rate in (tokenize_tps, detokenize_tps, network_gbs):
        if rate is not None:
            positive(rate=rate)
    return Host(
        workers=cpu_cores,
        output_workers=cpu_cores,
        tokenize_us=1e6 / tokenize_tps if tokenize_tps else 0,
        detokenize_us=1e6 / detokenize_tps if detokenize_tps else 0,
        schedule_us=1000 * scheduler_ms,
        inbound_ms=queue_ms + rtt_ms / 2,
        outbound_ms=rtt_ms / 2,
        feedback="sync" if sample else "async",
        top_k=top_k if sample else 1,
        top_p=top_p if sample else 1.0,
        temperature=temperature and sample,
        penalties=penalties and sample,
        bytes_per_token=bytes_per_token if network_gbs else 0,
        mbps=8000 * network_gbs if network_gbs else None,
        stream_tokens=stream_tokens,
    )


def lower(options, policy, audit):
    exp = dict(options["experiment"])
    updates = {}
    if (
        options.get("traffic") is not None
        and options.get("requests") is None
        and "multimodal" in exp
    ):
        audit["open_inputs"] = exp.pop("multimodal")
    if "output_path" in exp:
        if policy.host:
            raise ValueError("duplicate output service ownership")
        updates["host"] = output(**exp.pop("output_path"))
    if "lifetime" in exp:
        from .integration import Arena

        life = dict(exp.pop("lifetime"))
        blocks = life.pop("allocations")
        align = life.pop("alignment", 256)
        axis = life.pop("axis", "round")
        if (
            life.pop("replace_workspace", False)
            or life
            or axis not in ("round", "clock")
        ):
            raise ValueError(
                "dynamic lifetime requires round or clock axis and additive allocations"
            )
        arena = policy.arena or Arena()
        if arena.allocations or arena.leases:
            raise ValueError("duplicate allocation authority")
        blocks = [
            dict(a, stage=a.get("stage", 0), page=a.get("page", align)) for a in blocks
        ]
        if axis == "clock":
            updates["arena"] = replace(arena, mode="simultaneous", leases=blocks)
            updates["timeline"] = policy.timeline or True
        else:
            updates["arena"] = replace(arena, allocations=blocks)
    for key in ("formats", "locality"):
        if key in exp:
            audit.setdefault("round_work", {})[key] = exp.pop(key)
    if "network" in exp:
        cfg = dict(exp.pop("network"))
        if set(cfg) - {"phase", "flows", "links"} or cfg.get(
            "phase", "prefill"
        ) not in ("prefill", "decode", "mixed"):
            raise ValueError("dynamic network needs additive flows, links and phase")
        ids = [f["id"] for f in cfg["flows"]]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("duplicate or missing dynamic transfers")
        common = dict(policy.network.links) if policy.network else {}
        if any(k in common and common[k] != v for k, v in cfg["links"].items()):
            raise ValueError("conflicting bandwidth on shared link")
        cfg["shared"] = set(cfg["links"]) & common.keys()
        if cfg["shared"] and not policy.timeline:
            updates["timeline"] = True
        audit.setdefault("round_work", {})["network"] = cfg
    if "graph" in exp and not any(
        "operator" in n for nodes in exp["graph"].values() for n in nodes
    ):
        if set(exp["graph"]) - {"prefill", "decode", "mixed"}:
            raise ValueError("expected dynamic phase graphs")
        audit.setdefault("round_work", {})["graph"] = exp.pop("graph")
    if "batches" in exp.get("pipeline", {}):
        pipe = dict(exp.pop("pipeline"))
        groups = tuple(pipe.pop("batches"))
        if not groups or any(type(x) is not int or x <= 0 for x in groups) or pipe:
            raise ValueError(
                "pipeline.batches needs positive sizes without competing stream policy"
            )
        audit["batches"] = groups
        if not any(options.get(k) is not None for k in ("pd", "prefix_cache", "agent")):
            exp["pipeline"] = dict(microbatch_size=max(groups), streaming=True)
    if updates:
        updates.update({k: False for k in policy._explicit_off if k not in updates})
        policy = replace(policy, **updates)
    return dict(options, experiment=exp or None), policy


class RoundWork:
    """A stage-zero dependency for each eligible batch. Commit through InputDomain."""

    def __init__(self, config, device):
        self.config = config
        self.device = device
        if "formats" in config:
            from ifsim.operators.formats import transport

            self.rows, self.pre, self.dec, self.resident = transport(
                device, **config["formats"]
            )

    def quote(self, lanes, worker, state, weights, scratch):
        from ifsim.execution_engine.cuda import Kernel

        extra, report = [], {}
        first = sum(1 for x in lanes if not x.decode and not x.history)
        tokens = sum(x.query for x in lanes if x.decode)
        if "formats" in self.config:
            weights[0] += self.resident
            for t, row in zip(self.config["formats"]["tensors"], self.rows):
                count = tokens if t.get("per_token") else first
                if count:
                    size = row["source"]["bytes"] + row["target"]["bytes"]
                    scratch[0] = max(scratch[0], row["wire"]["bytes"])
                    extra.append(
                        Kernel(
                            "transport/" + row["name"],
                            count * row["ms"],
                            count * size,
                            0,
                            count * row["wire"]["bytes"],
                            (),
                        )
                    )
                    report.setdefault("formats", []).append(dict(row, count=count))
        cfg = self.config.get("locality")
        if (
            cfg
            and lanes
            and any(
                x.decode == (cfg.get("phase", "prefill") == "decode") for x in lanes
            )
        ):
            from ifsim.hardware.locality import trace

            rows, _ = trace(
                dict(device=self.device), **cfg, cache=state[0], dirty=state[1]
            )
            for i, row in enumerate(rows):
                extra.append(
                    Kernel(f"locality/{i}", row["ms"], row["hbm_bytes"], 0, 0, ())
                )
            report["locality"] = rows
        phase = (
            "mixed"
            if len({x.decode for x in lanes}) > 1
            else "decode"
            if tokens
            else "prefill"
        )
        nodes = self.config.get("graph", {}).get(phase)
        ops = [(0, -1, k) for k in extra]
        if nodes and lanes:
            from ifsim.execution_engine.graph import schedule

            stages = {node.get("stage", 0) for node in nodes}
            if len(stages) != 1 or not stages <= set(range(len(weights))):
                raise ValueError("one valid PP stage per dynamic graph")
            graph = report["graph"] = schedule(nodes)
            ops.append(
                (stages.pop(), -1, Kernel("graph/" + phase, graph["ms"], 0, 0, 0, ()))
            )
        net = self.config.get("network")
        if net and lanes and phase == net.get("phase", "prefill"):
            from ifsim.distributed.network import route

            paths = report["network"] = route(net["links"], net["flows"])
            from ifsim.distributed.paths import Routed

            op = Routed(
                "explicit_flows",
                paths["ms"],
                0,
                0,
                sum(x["bytes"] for x in net["flows"]),
                (),
            )
            op.path_bytes = {
                "path/" + name: volume
                for name, volume in paths["link_bytes"].items()
                if name in net["shared"]
            }
            ops.append((0, -1, op))
        return ops, report
