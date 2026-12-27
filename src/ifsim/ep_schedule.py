"""Compatibility path for ifsim.serving.ep_schedule."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("ifsim.serving.ep_schedule")
