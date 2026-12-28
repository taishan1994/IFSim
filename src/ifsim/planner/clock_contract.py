"""Common clock labels for static, replay and fleet theoretical paths."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ClockContract:
    arrival: str
    admission: str
    compute: str
    transfer: str
    completion: str
    drain: str
    billing: str


def describe(result, options):
    dynamic = getattr(result, "traffic", None) is not None
    mode = "replay" if dynamic else "static"
    return ClockContract(
        arrival="traffic_window" if dynamic else "implicit_zero",
        admission="queue_dispatch" if dynamic else "batch_ready",
        compute=mode + "_compute",
        transfer=mode + "_transfer",
        completion="request_end" if dynamic else "phase_end",
        drain="horizon_plus_drain" if dynamic else "phase_end",
        billing="drain_included" if dynamic else "phase_end",
    )
