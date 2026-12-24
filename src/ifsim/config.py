"""Deployment inputs. All shapes describe the unsharded model."""
import json
from dataclasses import dataclass
from pathlib import Path

from .core import Hardware, dimensions, positive


@dataclass(frozen=True)
class Device:
    gib: float
    bf16: float
    bandwidth: float
    link: float
    scalar: float
    fp8: float | None = None

    def __post_init__(self):
        positive(gib=self.gib, bf16=self.bf16, bandwidth=self.bandwidth,
                 link=self.link, scalar=self.scalar)
        if self.fp8 is not None:
            positive(fp8=self.fp8)

    def hardware(self, dtype="bf16"):
        rates = {"bf16": self.bf16, "fp16": self.bf16, "fp8": self.fp8,
                 "int4": self.bf16, "int8": self.bf16}
        if not rates.get(dtype):
            raise ValueError(f"Unsupported compute precision: {dtype}")
        return Hardware(rates[dtype]*1e12, self.bandwidth*1e9,
                        self.link*1e9, self.scalar*1e12)


DEVICES = {
    "a100": Device(80, 312, 2039, 300, 19.5),
    "h100": Device(80, 989, 3350, 450, 67, 1978),
    "h200": Device(141, 989, 4800, 450, 67, 1978),
}
WIDTH = {"bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "int4": 0.5}


@dataclass(frozen=True)
class Model:
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    dim: int
    intermediate: int
    vocab: int
    context: int
    tied: bool = False
    experts: int = 0
    top: int = 0
    expert_dim: int = 0
    shared_dim: int = 0
    dense_first: int = 0
    frequency: int = 1
    latent: int = 0
    q_rank: int = 0
    rope: int = 0
    nope: int = 0
    value: int = 0
    index_heads: int = 0
    index_dim: int = 0
    index_top: int = 0
    window: int = 0

    def __post_init__(self):
        for key, x in vars(self).items():
            if key != "tied" and (type(x) is not int or x < 0):
                raise ValueError(f"Invalid model field: {key}")
        dimensions(hidden=self.hidden, layers=self.layers, heads=self.heads,
                   kv_heads=self.kv_heads, dim=self.dim, intermediate=self.intermediate,
                   vocab=self.vocab, context=self.context, frequency=self.frequency)
        if type(self.tied) is not bool:
            raise ValueError("tied must be boolean")
        if self.heads % self.kv_heads:
            raise ValueError("Invalid KV head grouping")
        if self.experts and not (0 < self.top <= self.experts and self.expert_dim):
            raise ValueError("Invalid expert dimensions or routing")
        if self.experts and not any(self.routed(i) for i in range(self.layers)):
            raise ValueError("No routed layers in expert configuration")
        if self.latent:
            dimensions(rope=self.rope, nope=self.nope, value=self.value)
        if self.index_top:
            dimensions(latent=self.latent, index_heads=self.index_heads, index_dim=self.index_dim)

    def routed(self, layer):
        return bool(self.experts and layer >= self.dense_first and layer % self.frequency == 0)

    @classmethod
    def from_hf(cls, source):
        """Read a mapping, local config.json or checkpoint directory, never model code."""
        if isinstance(source, dict):
            config = source
        else:
            path = Path(source)
            if path.is_dir():
                path = path / "config.json"
            config = json.loads(path.read_text(encoding="utf-8-sig"))
        c = config.get("text_config", config)
        if c.get("model_type") not in ("llama", "mistral", "qwen2", "qwen3",
                "mixtral", "deepseek_v2", "deepseek_v3", "deepseek_v32", None):
            raise ValueError("Unsupported architecture. Supply a supported decoder config.")
        if c.get("hidden_act", "silu") not in ("silu", "swish"):
            raise ValueError("Only gated SiLU decoders are supported")
        if len(set(c.get("layer_types") or [])) > 1 or (
                c.get("use_sliding_window") and c.get("sliding_window")
                and 0 < c.get("max_window_layers", 0) < c["num_hidden_layers"]):
            raise ValueError("Mixed attention layer types are unsupported")
        h, a = c["hidden_size"], c["num_attention_heads"]
        dimensions(hidden=h, heads=a)
        if not c.get("head_dim") and h % a:
            raise ValueError("Specify head_dim")
        e = c.get("n_routed_experts") or c.get("num_local_experts") or c.get("num_experts", 0)
        i = c["intermediate_size"]
        expert_dim = c.get("moe_intermediate_size", i) if e else 0
        return cls(h, c["num_hidden_layers"], a, c.get("num_key_value_heads") or a,
                   c.get("head_dim") or h//a, i, c["vocab_size"], c["max_position_embeddings"],
                   tied=c.get("tie_word_embeddings", False), experts=e,
                   top=c.get("num_experts_per_tok", 0), expert_dim=expert_dim,
                   shared_dim=(c.get("n_shared_experts") or 0)*expert_dim,
                   dense_first=c.get("first_k_dense_replace", 0), frequency=c.get("moe_layer_freq", 1),
                   latent=c.get("kv_lora_rank") or 0, q_rank=c.get("q_lora_rank") or 0,
                   rope=c.get("qk_rope_head_dim", 0), nope=c.get("qk_nope_head_dim", 0),
                   value=c.get("v_head_dim", 0), index_heads=c.get("index_n_heads", 0),
                   index_dim=c.get("index_head_dim", 0), index_top=c.get("index_topk", 0),
                   window=(c.get("sliding_window") or 0) if c.get("use_sliding_window", True) else 0)


@dataclass(frozen=True)
class Plan:
    tp: int = 1
    pp: int = 1
    dp: int = 1
    ep: int = 1
    batch: int = 1

    def __post_init__(self):
        dimensions(**vars(self))

    @property
    def cards(self):
        return self.tp*self.pp*self.dp*self.ep

    @property
    def requests(self):
        return self.batch*self.dp*self.ep
