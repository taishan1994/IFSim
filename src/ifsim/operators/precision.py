"""Quantized linear operators. Inputs/outputs at graph boundaries are 16-bit."""
from dataclasses import dataclass
from math import ceil

from ifsim.hardware.core import Work, dimensions, positive
from ifsim.hardware.device import WIDTH


def kv_width(model, dtype, group):
    if group is None:
        return WIDTH[dtype]
    dimensions(kv_group_size=group)
    if dtype not in ("fp8", "int8"):
        raise ValueError("kv_group_size requires int8 or fp8 KV")
    if model.latent:
        latent = model.latent+model.rope
        return 1 + 2*(ceil(latent/group)+ceil(model.index_dim/group))/(latent+model.index_dim)
    dim = model.dim
    return 1 + 2*ceil(dim/group)/dim


@dataclass(frozen=True)
class Quantization:
    weight: str
    activation: str = "bf16"
    layout: str = "auto"
    group_size: int | None = None
    block_size: int = 128
    scale_bytes: int | None = None
    zero_point: bool = False
    mode: str = "fused"

    def __post_init__(self):
        if self.weight not in ("bf16", "fp16", "fp8", "int8", "int4", "nvfp4"):
            raise ValueError("unsupported weight format")
        if self.activation not in ("bf16", self.weight):
            raise ValueError("activation must be bf16 or match weights")
        if self.layout not in ("auto", "tensor", "channel", "group", "block"):
            raise ValueError("invalid scale layout")
        if self.mode not in ("fused", "separate", "bandwidth"):
            raise ValueError("invalid conversion mode")
        if self.group_size is None:
            object.__setattr__(self, "group_size", 16 if self.weight == "nvfp4" else 128)
        if self.scale_bytes is None:
            object.__setattr__(self, "scale_bytes", 1 if self.weight == "nvfp4" else 2)
        dimensions(group_size=self.group_size, block_size=self.block_size, scale_bytes=self.scale_bytes)
        if self.scale_bytes not in (1, 2, 4) or type(self.zero_point) is not bool:
            raise ValueError("invalid scale or zero point")
        if self.zero_point and self.weight not in ("int4", "int8"):
            raise ValueError("zero points require integer weights")
        if self.weight == "nvfp4" and (self.layout != "auto" or self.group_size != 16
                                      or self.scale_bytes != 1 or self.block_size != 128):
            raise ValueError("NVFP4 uses fixed groups of 16, E4M3 and FP32 scales; leave layout defaults")
        if self.granularity not in ("group", "block", "nvfp4") and self.group_size != 128:
            raise ValueError("set layout=group or block to change group_size")
        if self.granularity != "block" and self.block_size != 128:
            raise ValueError("set layout=block to change block_size")
        if self.weight in ("bf16", "fp16") and self.layout != "auto":
            raise ValueError("unquantized weights have no scales")

    @property
    def native(self):
        return self.activation in ("fp8", "int8", "int4", "nvfp4")

    @property
    def compute(self):
        if not self.native:
            return "bf16"
        return self.activation + ("_native" if self.activation.startswith("int") else "")

    @property
    def granularity(self):
        if self.weight == "nvfp4":
            return "nvfp4"
        if self.layout != "auto":
            return self.layout
        return "group" if self.weight == "int4" else "channel"

    def storage(self, k, n):
        """Packed payload, scales and zero points of one local [K,N] weight."""
        dimensions(k=k, n=n)
        if self.weight in ("bf16", "fp16"):
            return 2*k*n, 0, 0
        if self.weight == "nvfp4":
            blocks = ceil(k/16)*n
            return 8*blocks, blocks+4, 0
        groups = {"tensor": 1, "channel": n, "group": ceil(k/self.group_size)*n,
                  "block": ceil(k/self.group_size)*ceil(n/self.block_size)}[self.granularity]
        payload = n*ceil(k/2) if self.weight == "int4" else n*k
        return payload, groups*self.scale_bytes, groups if self.zero_point else 0

    def activation_storage(self, m, k):
        dimensions(m=m, k=k)
        if not self.native:
            return 2*m*k, 0
        if self.weight == "nvfp4":
            return 8*m*ceil(k/16), m*ceil(k/16)+4
        width = ceil(k/2) if self.weight == "int4" else k
        return m*width, m*self.scale_bytes


PRESETS = {q: Quantization(q) for q in ("bf16", "fp16", "int4", "int8")}
PRESETS.update(fp8=Quantization("fp8", "fp8"), nvfp4=Quantization("nvfp4", "nvfp4"),
               fp8_w8a16=Quantization("fp8"), nvfp4_w4a16=Quantization("nvfp4"),
               int8_w8a8=Quantization("int8", "int8"), int4_w4a4=Quantization("int4", "int4"))
PRESETS.update(w4a16=PRESETS["int4"], w8a16=PRESETS["int8"],
               w8a8=PRESETS["fp8"], w4a4=PRESETS["nvfp4"])


def policy(value):
    if isinstance(value, Quantization):
        return value
    if isinstance(value, dict):
        return Quantization(**value)
    if not isinstance(value, str) or value not in PRESETS:
        raise ValueError(f"unknown quantization preset: {value}")
    return PRESETS[value]


def quantize(m, k, quant):
    """Symmetric dynamic quantization. One abs, max reduction, scale, multiply, cast."""
    q = policy(quant)
    if not q.native:
        raise ValueError("quantize needs a low precision activation")
    payload, scales = q.activation_storage(m, k)
    groups = m*ceil(k/16) if q.weight == "nvfp4" else m
    # One scalar-equivalent issue per abs, comparison, scale, multiply and cast.
    aux = 4*m*k + (m*ceil(k/2) if q.weight in ("int4", "nvfp4") else 0)
    if q.weight == "nvfp4":
        aux += 2*groups  # tensor scale reduction and block scale conversion
    return Work(hbm_bytes=2*m*k+payload+scales, scalar=True, auxiliary_ops=aux,
                special=(("absmax_groups", groups), ("cast", m*k)))


def dequantize(k, n, quant):
    """Expand one compressed weight matrix to BF16. Scales reused on chip."""
    q = policy(quant)
    if q.weight in ("bf16", "fp16"):
        raise ValueError("dequantize needs compressed weights")
    packed = sum(q.storage(k, n))
    unpack = k*n if q.weight in ("nvfp4", "int4") else 0
    aux = 2*k*n + unpack + int(q.zero_point)*k*n
    if q.weight == "nvfp4":
        aux += ceil(k/16)*n
    return Work(hbm_bytes=packed+2*k*n, scalar=True, auxiliary_ops=aux,
                special=(("unpack", unpack), ("cast", k*n)))


@dataclass(frozen=True)
class LinearCost:
    gemm: Work
    conversion: Work
    payload: int
    scales: int
    zeros: int
    scratch: int
    compute: str


def quantized_linear(m, k, n, quant, active=1):
    """One execution with active weight copies, e.g. expected local MoE coverage."""
    dimensions(m=m, k=k, n=n)
    positive(active=active)
    q = policy(quant)
    data, scales, zeros = q.storage(k, n)
    traffic = (data+scales+zeros)*active + 2*m*(k+n)
    aux = scratch = 0
    pre = Work()
    special = ()
    if q.weight not in ("bf16", "fp16") and q.mode != "bandwidth":
        if q.native:
            convert = quantize(m, k, q)
            # Per-row/per-column descale of accumulators. Native NVFP4 block
            # scaling belongs to the tensor instruction, not a BF16 expansion.
            groups = ceil(k/q.group_size) if q.granularity in ("group", "block") else 1
            aux = m*n*(2*groups-1) + (m*n*groups if q.zero_point else 0)
            scratch = sum(q.activation_storage(m, k))
            separate_io = traffic - 2*m*k + scratch
        else:
            d = dequantize(k, n, q)
            convert = Work(hbm_bytes=d.hbm_bytes*active, scalar=True,
                           auxiliary_ops=d.auxiliary_ops*active,
                           special=tuple((name, value*active) for name, value in d.special))
            scratch = 2*k*n*ceil(active)
            separate_io = 2*m*(k+n)+2*k*n*active
        if q.mode == "separate":
            pre, traffic = convert, separate_io
        else:
            aux += convert.auxiliary_ops
            special = convert.special
            scratch = 0
    gemm = Work(2*m*k*n, traffic, special=special, auxiliary_ops=aux)
    return LinearCost(gemm, pre, data, scales, zeros, scratch, q.compute)


def tensor_crossover(k, n, q, hw):
    """First continuous M where tensor time covers both HBM and auxiliary time.

    A separate conversion is outside this GEMM's Roofline. All terms are affine
    in M for a single matrix, including padded input row sizes.
    """
    a = quantized_linear(1, k, n, q).gemm
    b = quantized_linear(2, k, n, q).gemm
    rows = 0
    for field, rate in (("hbm_bytes", hw.hbm), ("auxiliary_ops", hw.conversion or hw.scalar)):
        first = getattr(a, field)
        slope = getattr(b, field)-first
        margin = a.flops*rate/hw.tensor-slope
        intercept = first-slope
        if margin < 0 or (margin == 0 and intercept > 0):
            return None
        if margin > 0:
            rows = max(rows, intercept/margin)
    return rows
