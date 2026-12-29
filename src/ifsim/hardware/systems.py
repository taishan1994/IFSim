"""Hardware facts from https://github.com/ai-dynamo/aisim/tree/949b38b8/python/aisim/src/aisim_core/systems
Capacities in GiB, compute in TFLOP/s, bandwidth in decimal GB/s per GPU, one way.
No calibration constants or empirical performance data are used.
"""
from typing import NamedTuple


class System(NamedTuple):
    gib: float
    bf16: float
    bandwidth: float
    link: float
    scalar: float | None
    fp8: float | None
    per_node: int
    inter_node: float
    pcie: float | None
    per_rack: int | None
    inter_rack: float | None
    fp4: float | None

    def topology(self, *, rack=False):
        """Assume independent NICs. Model a rack as one domain only on uniform NVLink."""
        from ifsim.distributed.topology import Topology
        if rack and (not self.per_rack or not self.inter_rack or self.link != self.inter_node):
            raise ValueError("no uniform rack domain for this system")
        size, rate = (self.per_rack, self.inter_rack) if rack else (self.per_node, self.inter_node)
        return Topology(size, size*rate, rate)


SYSTEMS = {
    "a100_pcie": System(80.0, 312.0, 1935.0, 32.0, None, None, 8, 25.0, 32.0, None, None, None),
    "a100_sxm": System(80.0, 312.0, 2039.0, 300.0, None, None, 8, 25.0, 32.0, None, None, None),
    "a30": System(24.0, 165.0, 933.0, 32.0, None, None, 8, 25.0, 32.0, None, None, None),
    "b200_sxm": System(180.0, 2250.0, 7700.0, 900.0, 75.0, 4500.0, 8, 50.0, 128.0, None, None, 9000.0),
    "b300_sxm": System(268.59375, 2250.0, 7750.0, 900.0, 75.0, 4500.0, 8, 100.0, 128.0, None, None, 14000.0),
    "b60": System(24.0, 98.304, 456.0, 28.4, None, 98.304, 8, 50.0, 32.0, None, None, None),
    "gb200": System(185.0302734375, 2500.0, 8000.0, 900.0, 80.0, 5000.0, 4, 900.0, 64.0, 72, 50.0, 10000.0),
    "gb300": System(277.546875, 2500.0, 8000.0, 900.0, 80.0, 5000.0, 4, 900.0, 64.0, 72, 100.0, 15000.0),
    "h100_pcie": System(80.0, 756.5, 2000.0, 64.0, None, 1513.0, 8, 50.0, 64.0, None, None, None),
    "h100_sxm": System(80.0, 989.0, 3350.0, 450.0, 67.0, 1978.0, 8, 50.0, 64.0, None, None, None),
    "h200_sxm": System(141.0, 989.0, 4800.0, 450.0, 67.0, 1978.0, 8, 50.0, 64.0, None, None, None),
    "l4": System(24.0, 121.0, 300.0, 32.0, None, 242.0, 8, 25.0, 32.0, None, None, None),
    "l40s": System(44.98828125, 362.05, 864.0, 32.0, None, 733.0, 8, 50.0, 32.0, None, None, None),
    # NVIDIA RTX PRO 6000 Blackwell Server Edition public peak specification:
    # 96 GB GDDR7, 1597 GB/s memory bandwidth, PCIe Gen5 x16, 1 PFLOP BF16,
    # 2 PFLOP FP8 and 4 PFLOP FP4. The planner can apply a topology-specific
    # effective P2P factor separately from the raw PCIe link rate.
    "rtx_pro_6000_server": System(96.0, 1000.0, 1597.0, 64.0, 120.0, 2000.0, 8, 50.0, 64.0, None, None, 4000.0),
    "vr_nvl72": System(268.2209014892578, 4000.0, 19200.0, 1500.0, 130.0, 17500.0, 4, 1500.0, None, 72, 200.0, 35000.0),
}

ALIASES = {name.removesuffix("_sxm"): name for name in SYSTEMS if name.endswith("_sxm")}
