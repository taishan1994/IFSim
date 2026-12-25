"""Deployment inputs. All shapes describe the unsharded model."""
import json
from dataclasses import dataclass
from pathlib import Path

from .core import Hardware, dimensions, positive
from .systems import ALIASES, SYSTEMS


@dataclass(frozen=True)
class Device:
    gib: float
    bf16: float
    bandwidth: float
    link: float
    scalar: float
    fp8: float | None = None
    fp4: float | None = None
    int8: float | None = None
    int4: float | None = None
    conversion: float | None = None

    def __post_init__(self):
        positive(gib=self.gib, bf16=self.bf16, bandwidth=self.bandwidth,
                 link=self.link, scalar=self.scalar)
        for name in ("fp8", "fp4", "int8", "int4", "conversion"):
            if getattr(self, name) is not None:
                positive(**{name: getattr(self, name)})

    def hardware(self, dtype="bf16"):
        rates = {"bf16": self.bf16, "fp16": self.bf16, "fp8": self.fp8,
                 "int4": self.bf16, "int8": self.bf16, "nvfp4": self.fp4,
                 "int8_native": self.int8, "int4_native": self.int4}
        if not rates.get(dtype):
            raise ValueError(f"Unsupported compute precision: {dtype}")
        return Hardware(rates[dtype]*1e12, self.bandwidth*1e9,
                        self.link*1e9, self.scalar*1e12,
                        self.conversion*1e12 if self.conversion else None)


# Explicit scalar assumptions where AISim has no fp32_flops. These are not TC rates.
SCALAR_DEFAULTS = {"a100_sxm": 19.5, "a100_pcie": 19.5, "a30": 10.3,
                   "h100_pcie": 51, "l4": 30.3, "l40s": 91.6, "b60": 12.28}
DEVICES = {
    name: Device(s.gib, s.bf16, s.bandwidth, s.link, s.scalar or SCALAR_DEFAULTS[name],
                 None if name == "b60" else s.fp8, s.fp4,
                 4500 if name == "b200_sxm" else None)
    for name, s in SYSTEMS.items()
}
DEVICES.update({alias: DEVICES[name] for alias, name in ALIASES.items()})
WIDTH = {"bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "int4": 0.5, "nvfp4": 0.5}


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
    layer_types: tuple[str, ...] = ()
    key_heads: int = 0
    value_heads: int = 0
    key_dim: int = 0
    value_dim: int = 0
    conv_kernel: int = 0
    rotary_dim: int = 0

    @property
    def gdn_layers(self):
        return self.layer_types.count("linear_attention")

    def __post_init__(self):
        for key, x in vars(self).items():
            if key not in ("tied", "layer_types") and (type(x) is not int or x < 0):
                raise ValueError(f"Invalid model field: {key}")
        dimensions(hidden=self.hidden, layers=self.layers, heads=self.heads,
                   kv_heads=self.kv_heads, dim=self.dim, intermediate=self.intermediate,
                   vocab=self.vocab, context=self.context, frequency=self.frequency)
        if self.layer_types:
            if (len(self.layer_types) != self.layers or self.experts or self.latent or self.window
                    or set(self.layer_types) != {"linear_attention", "full_attention"}):
                raise ValueError("expected dense mixed GDN and full attention layers")
            dimensions(key_heads=self.key_heads, value_heads=self.value_heads,
                       key_dim=self.key_dim, value_dim=self.value_dim,
                       conv_kernel=self.conv_kernel, rotary_dim=self.rotary_dim)
            if self.value_heads % self.key_heads or self.rotary_dim % 2 or self.rotary_dim > self.dim:
                raise ValueError("invalid GDN groups or rotary dimensions")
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
        hybrid = c.get("model_type") == "qwen3_5_text"
        if not hybrid and c.get("model_type") not in ("llama", "mistral", "qwen2", "qwen3",
                "mixtral", "deepseek_v2", "deepseek_v3", "deepseek_v32", None):
            raise ValueError("Unsupported architecture. Supply a supported decoder config.")
        if c.get("hidden_act", "silu") not in ("silu", "swish"):
            raise ValueError("Only gated SiLU decoders are supported")
        extra = {}
        if hybrid:
            if not c.get("attn_output_gate", True) or c.get("mamba_ssm_dtype", "float32") != "float32":
                raise ValueError("expected gated attention and FP32 recurrent state")
            types = c.get("layer_types")
            if types is None:
                interval = c.get("full_attention_interval", 4)
                dimensions(interval=interval)
                types = ["full_attention" if (i+1) % interval == 0 else "linear_attention"
                         for i in range(c["num_hidden_layers"])]
            if not types:
                raise ValueError("empty hybrid layer_types")
            fraction = c.get("partial_rotary_factor", (c.get("rope_parameters") or {}).get(
                "partial_rotary_factor", 0.25))
            extra = dict(layer_types=tuple(types), key_heads=c["linear_num_key_heads"],
                         value_heads=c["linear_num_value_heads"], key_dim=c["linear_key_head_dim"],
                         value_dim=c["linear_value_head_dim"], conv_kernel=c["linear_conv_kernel_dim"],
                         rotary_dim=int(c["head_dim"]*fraction))
        if (not hybrid and len(set(c.get("layer_types") or [])) > 1) or (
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
                   window=(c.get("sliding_window") or 0) if c.get("use_sliding_window", True) else 0,
                   **extra)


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
