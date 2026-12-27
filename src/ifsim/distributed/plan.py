"""Physical deployment shape and invariant checks."""
from dataclasses import dataclass
from ..hardware.core import dimensions
from ifsim.serving.schedule import Incompatible

@dataclass(frozen=True)
class Plan:
    tp: int = 1
    pp: int = 1
    dp: int = 1
    ep: int = 1
    batch: int = 1
    cp: int = 1
    pcp: int = 1
    dcp: int = 1

    @property
    def prefill_ranks(self):
        return self.cp*self.pcp

    @property
    def kv_ranks(self):
        return self.cp*self.dcp

    @property
    def context_parallel(self):
        return self.prefill_ranks > 1 or self.dcp > 1

    def __post_init__(self):
        dimensions(**vars(self))

    @property
    def cards(self):
        return self.tp*self.pp*self.dp*self.ep*self.prefill_ranks

    @property
    def requests(self):
        return self.batch*self.dp*self.ep


def validate(m, p):
    if m.layer_types and (m.key_heads % p.tp or m.value_heads % p.tp):
        raise Incompatible("TP must split GDN key and value heads evenly")
    if p.pp > m.layers or m.heads % p.tp:
        raise Incompatible("PP exceeds layers or TP cannot split attention heads")
    if not m.latent and max(p.tp, m.kv_heads) % min(p.tp, m.kv_heads):
        raise Incompatible("KV heads cannot be split or replicated evenly")
    if (not m.experts and p.ep > 1) or m.experts % p.ep:
        raise Incompatible("Experts cannot be split across EP ranks")
    dense = m.intermediate if not m.experts or m.dense_first or m.frequency > 1 else 0
    if any(d % p.tp for d in (dense, m.expert_dim, m.shared_dim)):
        raise Incompatible("TP must divide FFN dimensions")
