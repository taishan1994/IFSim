"""Pure analytical kernel selection. Bandwidth units are decimal GB/s."""
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from math import ceil, isfinite

from ifsim.hardware.device import DEVICES
from ifsim.hardware.core import Work, dimensions
from ifsim.serving.schedule import Incompatible
from ifsim.hardware.residency import capacity, schedule_grid
from ifsim.hardware.roofline import tiling


@dataclass(frozen=True)
class Tile:
    m: int
    n: int
    k: int
    threads: int = 128
    registers: int = 96  # 32-bit registers per thread
    stages: int = 2

    def __post_init__(self):
        dimensions(**vars(self))
        if self.threads % 32:
            raise ValueError("tile threads must be a multiple of 32")


# Example kernel designs, not measurements of vendor libraries.
DEFAULT_TILES = (Tile(16, 64, 32), Tile(32, 128, 32), Tile(64, 128, 64),
                 Tile(128, 128, 64, 256), Tile(128, 256, 64, 256, 160),
                 Tile(256, 128, 64, 256, 160))


@dataclass(frozen=True)
class ExecutionProfile:
    sms: int
    l2_gbs: float
    smem_gbs: float
    threads_per_sm: int = 2048
    threads_per_cta: int = 1024
    registers_per_sm: int = 65536
    registers_per_thread: int = 255
    smem_per_sm: int = 228*1024
    smem_per_cta: int = 227*1024
    ctas_per_sm: int = 32
    alignment: tuple = (16, 8, 16)
    tiles: tuple = DEFAULT_TILES
    sfu_gops: float | None = None

    def __post_init__(self):
        for key, value in vars(self).items():
            if key in ("alignment", "tiles"):
                continue
            if key in ("l2_gbs", "smem_gbs", "sfu_gops"):
                if key == "sfu_gops" and value is None:
                    continue
                if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                    raise ValueError(f"invalid {key}")
            else:
                dimensions(**{key: value})
        if len(self.alignment) != 3 or not self.tiles:
            raise ValueError("expected three alignment dimensions and at least one tile")
        dimensions(**dict(zip("mnk", self.alignment)))
        object.__setattr__(self, "alignment", tuple(self.alignment))
        object.__setattr__(self, "tiles", tuple(
            t if isinstance(t, Tile) else Tile(**t) if isinstance(t, dict) else Tile(*t)
            for t in self.tiles))


# Assumed aggregate cache rates for sensitivity studies. These are NOT specs.
PROFILES = {"b200_sxm": ExecutionProfile(148, 24000, 40000),
            "h100_sxm": ExecutionProfile(132, 16000, 30000),
            # Blackwell RTX PRO 6000 Server Edition analytical profile. The
            # SM count follows the public 24,064 CUDA-core configuration. L2
            # and shared-memory rates are explicit theory assumptions and can
            # be overridden with --execution-profile.
            "rtx_pro_6000_server": ExecutionProfile(188, 16000, 32000)}


@dataclass(frozen=True)
class Scenario:
    tensor_efficiency: float = 1
    scalar_efficiency: float = 1
    hbm_efficiency: float = 1
    l2_efficiency: float = 1
    smem_efficiency: float = 1
    l2_reuse: float = 1  # fraction of redundant CTA input traffic absorbed by L2

    def __post_init__(self):
        for key, value in vars(self).items():
            if (type(value) not in (int, float) or not 0 <= value <= 1
                    or (value == 0 and key != "l2_reuse")):
                raise ValueError(f"invalid {key}")


def resolve_execution(device, mode, profile, scenario):
    if mode not in ("ideal", "hardware_aware", "scenario"):
        raise ValueError("unknown performance_model")
    if mode != "scenario" and scenario is not None:
        raise ValueError("scenario parameters require performance_model='scenario'")
    if mode == "ideal":
        if profile is not None:
            raise ValueError("execution_profile requires hardware_aware or scenario")
        return None, None
    if profile is None:
        profile = next((p for name, p in PROFILES.items() if DEVICES[name] == device), None)
    if isinstance(profile, dict):
        profile = ExecutionProfile(**profile)
    if not isinstance(profile, ExecutionProfile):
        raise ValueError("provide execution_profile for this device")
    if isinstance(scenario, dict):
        scenario = Scenario(**scenario)
    if scenario is not None and not isinstance(scenario, Scenario):
        raise ValueError("expected Scenario or dictionary")
    return profile, scenario or Scenario()


def residency(tile, profile, operand_bytes, extra_smem=0):
    """Analytic upper bound; no register bank or allocation granularity model."""
    if any(d % a for d, a in zip((tile.m, tile.n, tile.k), profile.alignment)):
        return None
    shared = ceil(tile.stages*tile.k*(tile.m+tile.n)*operand_bytes + extra_smem)
    if (tile.threads > profile.threads_per_cta or shared > profile.smem_per_cta
            or tile.registers > profile.registers_per_thread):
        return None
    count = min(profile.ctas_per_sm, profile.threads_per_sm//tile.threads,
                profile.registers_per_sm//(tile.threads*tile.registers),
                profile.smem_per_sm//shared)
    if count:
        return count, shared


def _cost(work, hw, profile, scenario, flops, hbm, l2, smem, *, scalar_ops=0, parallel=1):
    # Keep the Work scalar/auxiliary overlap convention. Link-only operations
    # are priced by the planner's topology, outside this function.
    scalar = hw.scalar*scenario.scalar_efficiency
    aux = work.auxiliary_ops/((hw.conversion or hw.scalar)*scenario.scalar_efficiency)
    specials = sum(v for k, v in work.special if k in ("exp", "rsqrt", "sigmoid", "softplus", "reciprocal"))
    times = dict(tensor=0 if work.scalar else flops/(hw.tensor*scenario.tensor_efficiency),
                 scalar=aux+(scalar_ops+(flops if work.scalar else 0))/scalar,
                 sfu=specials/(profile.sfu_gops*1e9) if profile and profile.sfu_gops else 0,
                 hbm=hbm/(hw.hbm*scenario.hbm_efficiency),
                 l2=l2/(profile.l2_gbs*1e9*scenario.l2_efficiency) if profile else 0,
                 smem=smem/(profile.smem_gbs*1e9*scenario.smem_efficiency) if profile else 0)
    if parallel != 1:
        times = {k: v/parallel for k, v in times.items()}
    return dict(resource_us={k: v*1e6 for k, v in times.items()},
                dominant=max(times, key=times.get), us=max(times.values())*1e6,
                hbm_bytes=hbm, l2_bytes=l2, smem_bytes=smem)


def gemm_candidates(m, k, n, hw, profile, *, scenario=Scenario(), work=None,
                    active=1, input_bytes=None, operand_bytes=2, group_rows=None, cuda=None, name="gemm"):
    """Legacy enumeration without an integrated buffer policy."""
    return _candidates(m, k, n, hw, profile, scenario=scenario, work=work, active=active,
                       input_bytes=input_bytes, operand_bytes=operand_bytes, group_rows=group_rows,
                       cuda=cuda, name=name)


def _candidates(m, k, n, hw, profile, *, scenario=Scenario(), work=None,
                    active=1, input_bytes=None, operand_bytes=2, group_rows=None, cuda=None, name="gemm", buffering=None, fusion=None):
    """Enumerate feasible designs. M counts total rows across active weight groups."""
    dimensions(m=m, k=k, n=n)
    if (not isfinite(active) or active <= 0 or not isfinite(operand_bytes)
            or operand_bytes <= 0):
        raise ValueError("invalid GEMM grouping or width")
    if group_rows is not None:
        if (not group_rows or any(type(r) is not int or r < 0 for r in group_rows)
                or sum(group_rows) != m):
            raise ValueError("group_rows must contain nonnegative integers summing to m")
        active = sum(r > 0 for r in group_rows)
    a = (2 if work else operand_bytes)*m*k if input_bytes is None else input_bytes
    c = 2*m*n
    work = work or Work(2*m*k*n, a+operand_bytes*k*n*active+c)
    b = work.hbm_bytes-a-c
    if not isfinite(a) or b < 0 or a < 0:
        raise ValueError("operand traffic exceeds total GEMM traffic")
    groups = ceil(active)
    results = []
    for tile in profile.tiles:
        if buffering:
            if buffering.tile_k and buffering.tile_k != tile.k:
                continue
            # Recompute occupancy for the buffers that can actually be live.
            live = min(buffering.buffers or tile.stages, ceil(k / tile.k))
            tile = replace(tile, stages=live)
        if fusion:
            tile = replace(tile, registers=ceil(tile.registers + fusion.extra_registers))
            if tile.registers > fusion.registers:
                continue
        feasible = residency(tile, profile, operand_bytes, fusion.extra_smem if fusion else 0)
        if not feasible:
            continue
        resident, shared = feasible
        if cuda and cuda.schedule_sms:
            geometry = capacity(profile, tile.threads, tile.registers, shared, cuda)
            if not geometry:
                continue
            resident, shared = geometry["resident"], geometry["shared_per_cta"]
        if fusion and shared > fusion.smem:
            continue
        if buffering and buffering.smem_bytes is not None and shared > buffering.smem_bytes:
            continue
        # Balanced equal groups, last group padded. One CTA per output tile.
        x, y, z = tile.m, tile.n, tile.k
        tm, tn, tk = ceil(m/(groups*x)), ceil(n/y), ceil(k/z)
        grid = tiling(m, n, k, tile=(x, y, z), sms=profile.sms, resident=resident, groups=groups)
        if group_rows is not None:
            # A single grouped launch, with an independently masked tail per expert.
            row_tiles = sum(ceil(r/x) for r in group_rows)
            blocks = row_tiles*tn
            waves = ceil(blocks/(profile.sms*resident))
            grid = dict(blocks=blocks, waves=waves, wave_fill=blocks/(waves*profile.sms*resident),
                        tile_fill=m*n*k/(blocks*x*y*tk*z), row_tiles=row_tiles)
            tm = row_tiles/active
        padded = 2*grid["blocks"]*x*y*tk*z
        # Masked edges: logical bytes only. A reread per N tile, B per M tile.
        extra = a*(tn-1)+b*(tm-1)
        l2 = work.hbm_bytes+extra
        hbm = work.hbm_bytes+(1-scenario.l2_reuse)*extra
        # Stage converted operands at MMA precision. Scales bypass the tile buffers.
        smem = 2*operand_bytes*(m*k*tn+k*n*active*tm)
        cost = _cost(work, hw, profile, scenario, padded/grid["wave_fill"], hbm, l2, smem)
        if cuda and cuda.schedule_sms:
            detail = schedule_grid(name, grid["blocks"], cost["us"], geometry, profile, cuda, hw.hbm)
            cost["cta"] = detail
            cost["us"] += detail["delay_us"]
        results.append(dict(tile=asdict(tile), resident=resident, shared_per_cta=shared,
                            occupancy=resident*tile.threads/profile.threads_per_sm,
                            padded_flops=padded, **grid, **cost))
    return results


@lru_cache(maxsize=2048)
def kernel_cost(work, hw, profile, scenario, shape=(), input_bytes=None, operand_bytes=2, cuda=None, name="gemm", buffering=None):
    if not shape:
        return _cost(work, hw, profile, scenario, work.flops, work.hbm_bytes,
                     work.hbm_bytes, 0)
    m, k, n, _, active, *groups = shape
    candidates = _candidates(m, k, n, hw, profile, scenario=scenario, work=work,
                                 active=active, input_bytes=input_bytes, operand_bytes=operand_bytes,
                                 group_rows=groups[0] if groups else None, cuda=cuda, name=name, buffering=buffering)
    if not candidates:
        raise Incompatible("no feasible GEMM tile for the execution profile" +
                           (" and pipeline buffer limits" if buffering else ""))
    if buffering and buffering.staged:
        from .stages import quote
        for c in candidates:
            c["pipeline_us"] = quote(buffering, k, 2*m*n, work, c)
    return min(candidates, key=lambda r: (r.get("pipeline_us", r["us"]), r["padded_flops"], r["l2_bytes"]))
