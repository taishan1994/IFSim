"""Compatibility path for ifsim.planner.assumptions."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("ifsim.planner.assumptions")
