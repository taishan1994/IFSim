"""CTA admission and a single, explicitly specified interruption per matching grid."""
from math import ceil, floor

from ifsim.serving.schedule import Incompatible


def align(n, unit):
    return ceil(n/unit)*unit


def capacity(profile, threads, registers, shared, cfg):
    warps = ceil(threads/32)
    regs = warps*align(32*registers, cfg.register_unit)
    shared = align(shared, cfg.shared_unit)
    if (warps*32 > profile.threads_per_cta or registers > profile.registers_per_thread
            or shared > profile.smem_per_cta):
        return None
    limits = dict(blocks=profile.ctas_per_sm, threads=profile.threads_per_sm//(warps*32),
                  registers=profile.registers_per_sm//regs)
    if shared:
        limits["shared"] = profile.smem_per_sm//shared
    slots = min(limits.values())
    if not slots:
        return None
    return dict(resident=slots, registers_per_cta=regs, shared_per_cta=shared,
                warps_per_cta=warps, limits=limits,
                limiting=[k for k, v in limits.items() if v == slots])


def schedule_grid(name, blocks, us, geometry, profile, cfg, hbm):
    """Greedy equal-duration CTA slots, striped across SMs, without per-CTA loops."""
    sms = profile.sms
    resident = geometry["resident"]
    slots = sms*resident
    waves = ceil(blocks/slots)
    tail = blocks-(waves-1)*slots
    period = us/waves
    result = dict(**geometry, blocks=blocks, waves=waves, slots=slots,
                  tail_ctas=tail, tail_sms=min(tail, sms), wave_us=period,
                  isolated_us=us, preemptions=0, checkpoint_bytes=0, delay_us=0.)
    if (cfg.sm_preemption == "off" or name != cfg.preempt_op
            or cfg.preempt_at_us >= us or us <= 0):
        return result

    # Interrupt the lowest-numbered SMs. A CTA already in flight resumes
    # on its original SM. Only pending CTAs may be reassigned.
    take = cfg.preempt_sms
    at = cfg.preempt_at_us
    wave = min(waves-1, floor(at/period))
    active = min(slots, blocks-wave*slots)
    occupied = (active//sms)*take+min(active % sms, take)
    boundary = (wave+1)*period
    drain = cfg.sm_preemption == "drain"
    saved = 0 if drain else occupied*(4*geometry["registers_per_cta"]+geometry["shared_per_cta"])
    switch = cfg.switch_us+saved*1e6/hbm
    pause = cfg.preempt_duration_us+2*switch
    pending = max(0, blocks-(wave+1)*slots)
    end = boundary if drain else boundary+pause
    # Merge two periodic launch queues. Counts are batched, so even very
    # large grids only require a logarithmic number of comparisons.
    fast = (sms-take)*resident
    slow = take*resident
    if pending:
        # Find the earliest last completion among assignments of pending work.
        def finish(fast_blocks):
            normal = boundary+ceil(fast_blocks/fast)*period if fast_blocks else boundary
            delayed = boundary+pause+ceil((pending-fast_blocks)/slow)*period if fast_blocks < pending else boundary
            return normal, delayed

        lo, hi = 0, pending if fast else 0
        while lo < hi:
            mid = (lo+hi)//2
            a, b = finish(mid)
            if a >= b:
                hi = mid
            else:
                lo = mid+1
        end = max(end, min(max(finish(i)) for i in {lo, max(0, lo-1)}))
    delay = max(0., end-us)
    result.update(preemptions=1, mode=cfg.sm_preemption, taken_sms=take, affected_ctas=occupied,
                  request_us=at, release_us=(boundary if drain else at)+switch,
                  wait_for_drain_us=boundary-at if drain else 0., switch_each_us=switch,
                  checkpoint_bytes=saved, checkpoint_traffic=2*saved, delay_us=delay)
    return result


def attention_grid(name, estimate, stats, profile, cfg, hbm):
    geometry = capacity(profile, cfg.attention_threads, cfg.attention_registers,
                        stats["shared_per_cta"], cfg)
    if not geometry:
        raise Incompatible("attention CTA exceeds SM resources")
    grid = schedule_grid(name, stats["ctas"], estimate["us"], geometry, profile, cfg, hbm)
    return dict(estimate, cta=grid, us=estimate["us"]+grid["delay_us"])
