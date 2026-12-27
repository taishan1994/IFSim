"""Compatibility exports for analytical scenarios."""
from .hardware.roofline import overlap, roofline, tiling, critical_rows
from .operators.coverage import expert_coverage
from .validation.analytical import pages, pipeline, disaggregated, speculative
from .distributed.topology import Topology

Topology.__module__=__name__
__all__=["Topology","overlap","roofline","tiling","critical_rows","expert_coverage","pages","pipeline","disaggregated","speculative"]
