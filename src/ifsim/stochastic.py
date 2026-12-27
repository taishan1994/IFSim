"""Compatibility path for ifsim.serving.stochastic."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("ifsim.serving.stochastic")
