"""Unsharded model and configuration loader."""
import json
from dataclasses import dataclass, field
from pathlib import Path
from ..hardware.core import dimensions

V41_METADATA_FIELDS = (
    "o_groups", "o_lora_rank", "candidate_source_layer",
    "compress_ratios", "kv_source_layers", "index_source_layers",
    "candidate_topk_blocks", "candidate_block_size", "engram_layer_ids",
    "engram_num_embeddings", "engram_max_ngram_size", "engram_vocab_size",
    "engram_n_heads", "engram_head_dim", "engram_hc_mult",
    "engram_compressed_vocab_size", "dspark_target_layer_ids",
    "dspark_block_size", "dspark_markov_rank", "dspark_experts", "dspark_top",
)


def preserve_metadata(source, target):
    """Copy non-init model metadata across dataclass ``replace`` operations."""
    for name in V41_METADATA_FIELDS:
        object.__setattr__(target, name, getattr(source, name, ()))
    return target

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
    # DeepSeek-V4.1 metadata. These fields preserve the official structure so
    # Planner extensions can price Engram and DSpark without changing legacy
    # model construction calls.
    o_groups: int = field(default=0, init=False)
    o_lora_rank: int = field(default=0, init=False)
    candidate_source_layer: int = field(default=0, init=False)
    compress_ratios: tuple[int, ...] = field(default=(), init=False)
    kv_source_layers: tuple[int, ...] = field(default=(), init=False)
    index_source_layers: tuple[int, ...] = field(default=(), init=False)
    candidate_topk_blocks: int = field(default=0, init=False)
    candidate_block_size: int = field(default=0, init=False)
    engram_layer_ids: tuple[int, ...] = field(default=(), init=False)
    engram_num_embeddings: tuple[int, ...] = field(default=(), init=False)
    engram_max_ngram_size: int = field(default=0, init=False)
    engram_vocab_size: int = field(default=0, init=False)
    engram_n_heads: int = field(default=0, init=False)
    engram_head_dim: int = field(default=0, init=False)
    engram_hc_mult: int = field(default=0, init=False)
    engram_compressed_vocab_size: int = field(default=0, init=False)
    dspark_target_layer_ids: tuple[int, ...] = field(default=(), init=False)
    dspark_block_size: int = field(default=0, init=False)
    dspark_markov_rank: int = field(default=0, init=False)
    dspark_experts: int = field(default=0, init=False)
    dspark_top: int = field(default=0, init=False)

    @property
    def gdn_layers(self):
        return self.layer_types.count("linear_attention")

    def __post_init__(self):
        for key, x in vars(self).items():
            if key not in ("tied", "layer_types", "compress_ratios", "kv_source_layers",
                           "index_source_layers", "engram_layer_ids", "engram_num_embeddings",
                           "dspark_target_layer_ids") and (type(x) is not int or x < 0):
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
                "mixtral", "deepseek_v2", "deepseek_v3", "deepseek_v32", "deepseek_v41", "deepseek_v41_text", None):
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
        i = c.get("intermediate_size") or c.get("moe_intermediate_size", 0)
        expert_dim = c.get("moe_intermediate_size", i) if e else 0
        is_v41 = c.get("model_type") in ("deepseek_v41", "deepseek_v41_text")
        result = cls(h, c["num_hidden_layers"], a, c.get("num_key_value_heads") or a,
                   c.get("head_dim") or h//a, i, c["vocab_size"], c["max_position_embeddings"],
                   tied=c.get("tie_word_embeddings", False), experts=e,
                   top=c.get("num_experts_per_tok", 0), expert_dim=expert_dim,
                   shared_dim=(c.get("n_shared_experts") or 0)*expert_dim,
                   dense_first=c.get("first_k_dense_replace", 0), frequency=c.get("moe_layer_freq", 1),
                   latent=c.get("kv_lora_rank") or c.get("latent_dim") or (512 if is_v41 else 0),
                   q_rank=c.get("q_lora_rank") or 0,
                   rope=c.get("qk_rope_head_dim", c.get("rope_head_dim", 0)),
                   nope=c.get("qk_nope_head_dim", c.get("nope_head_dim",
                           (c.get("head_dim", h//a) - c.get("qk_rope_head_dim", 0)) if is_v41 else 0)),
                   value=c.get("v_head_dim", c.get("head_dim", 0) if is_v41 else 0),
                   index_heads=c.get("index_n_heads", 0),
                   index_dim=c.get("index_head_dim", 0), index_top=c.get("index_topk", 0),
                   window=(c.get("sliding_window") or 0) if c.get("use_sliding_window", True) else 0,
                   **extra)
        for key, value in {
            "o_groups": c.get("o_groups", 8) if is_v41 and c.get("compress_ratios") else 0,
            "o_lora_rank": c.get("o_lora_rank", 1024 if is_v41 else 0),
            "candidate_source_layer": c.get("candidate_source_layer_id", c.get("candidate_source_layer", 0)),
            "compress_ratios": tuple(c.get("compress_ratios", ())),
            "kv_source_layers": tuple(c.get("kv_source_layers", c.get("kv_source_layer_ids", ()))),
            "index_source_layers": tuple(c.get("index_source_layers", c.get("index_source_layer_ids", ()))),
            "candidate_topk_blocks": c.get("candidate_topk_blocks", 0),
            "candidate_block_size": c.get("candidate_block_size", 0),
            "engram_layer_ids": tuple(c.get("engram_layer_ids", ())),
            "engram_num_embeddings": tuple(c.get("engram_num_embeddings", ())),
            "engram_max_ngram_size": c.get("engram_max_ngram_size", 0),
            "engram_vocab_size": c.get("engram_vocab_size", 0),
            "engram_n_heads": c.get("engram_n_heads", 0),
            "engram_head_dim": c.get("engram_head_dim", 0),
            "engram_hc_mult": c.get("hc_mult", 0),
            "engram_compressed_vocab_size": c.get("engram_compressed_vocab_size", 0),
            "dspark_target_layer_ids": tuple(c.get("dspark_target_layer_ids", ())),
            "dspark_block_size": c.get("dspark_block_size", 0),
            "dspark_markov_rank": c.get("dspark_markov_rank", 0),
            "dspark_experts": c.get("dspark_n_routed_experts", 0),
            "dspark_top": c.get("dspark_num_experts_per_tok", 0),
        }.items():
            object.__setattr__(result, key, value)
        if result.o_groups:
            ratios = result.compress_ratios
            if (len(ratios) < result.layers or not result.o_lora_rank
                    or result.heads % result.o_groups or not result.index_top
                    or any(type(x) is not int or x < 0 for x in ratios)):
                raise ValueError("Invalid V4.1 attention dimensions or compression schedule")
            kv, index = set(result.kv_source_layers), set(result.index_source_layers)
            if (not kv <= index or not index <= set(range(result.layers))
                    or any(not ratios[j] for j in index)
                    or any(ratios[j] and (not j or ratios[j-1] != ratios[j]) and j not in kv
                           for j in range(result.layers))
                    or (result.candidate_topk_blocks and not result.candidate_block_size)):
                raise ValueError("Invalid V4.1 KV/index source schedule")
        return result
