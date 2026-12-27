"""Physical rank strides and link traffic."""
from dataclasses import dataclass
from ..hardware.core import dimensions, positive
from ifsim.serving.schedule import Incompatible

@dataclass(frozen=True)
class Topology:
    """TP-first or CP-first local groups, then EP, PP and DP."""
    per_node: int
    node_gbs: float
    gpu_gbs: float
    rank_order: str = "tp_first"

    def strides(self, plan):
        return (1, plan.tp) if self.rank_order == "tp_first" else (plan.prefill_ranks, 1)

    def __post_init__(self):
        if self.rank_order not in ("tp_first", "cp_first"):
            raise ValueError("rank_order must be tp_first or cp_first")
        dimensions(per_node=self.per_node)
        positive(node_gbs=self.node_gbs, gpu_gbs=self.gpu_gbs)

    def traffic(self, plan, name, volume, count):
        """Split the existing per-rank collective traffic into serial fabric legs."""
        if not volume or not count:
            return 0, 0
        tp_stride, cp_stride = self.strides(plan)
        g = self.per_node
        if name in ("cp_ring_kv", "gdn_handoff", "gdn_broadcast"):
            # Synchronous steps wait for the slowest edge, including ring wrap.
            amount = volume*count
            return (0, amount) if cp_stride*plan.prefill_ranks > g else (amount, 0)
        if name == "pipeline":
            # Count crossings of contiguous stage boundaries within a DP replica.
            span = plan.tp*plan.prefill_ranks*plan.ep
            cross = min(count, (plan.pp*span-1)//g)
            return volume*(count-cross), volume*cross
        if name in ("ulysses_qkv", "ulysses_out", "pcp_cache_gather"):
            copies = name == "pcp_cache_gather"
            ranks = plan.pcp if copies else plan.prefill_ranks
            stride = cp_stride*(plan.cp if copies else 1)
            local = min(ranks, max(1, g//stride))
            remote = (ranks-local)/(ranks-1)
        elif name in ("dispatch", "combine"):
            ranks = plan.ep
            local = min(ranks, max(1, g//(plan.tp*plan.prefill_ranks)))
            remote = (ranks-local)/(ranks-1)
        else:
            ranks, stride = plan.tp, tp_stride
            if name == "pcp_output_gather":
                ranks, stride = plan.pcp, cp_stride*plan.cp
            elif name == "cp_output_gather":
                ranks, stride = plan.prefill_ranks, cp_stride
            elif name in ("dcp_query_gather", "dcp_history_gather", "dcp_partial_gather", "dcp_topk_gather"):
                ranks = plan.dcp
            elif name in ("cp_partial_gather", "cp_topk_gather"):
                ranks, stride = plan.cp, cp_stride
            local = min(max(1, g//stride), ranks)
            remote = (ranks-local)/(local*(ranks-1))
        return volume*count*(1-remote), volume*count*remote

    def network_rate(self, plan):
        return min(self.gpu_gbs, self.node_gbs/min(self.per_node, plan.tp*plan.prefill_ranks*plan.ep))*1e9

    def placement(self,plan):
        tp,cp=self.strides(plan)
        group=plan.tp*plan.prefill_ranks
        for span in (tp*plan.dcp,tp*plan.tp,cp*plan.cp,group,group*plan.ep,group*plan.ep*plan.pp):
            g=self.per_node
            if (span>g and span%g) or (span<g and plan.cards>g and g%span):
                raise Incompatible("topology requires aligned TP/EP/PP groups")
        return dict(rank_order=self.rank_order,tp_stride=tp,cp_stride=cp,per_node=self.per_node)
