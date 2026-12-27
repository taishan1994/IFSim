"""Compatibility path for ifsim.serving.traffic."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("ifsim.serving.traffic")
