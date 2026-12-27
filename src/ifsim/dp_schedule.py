"""Compatibility path for ifsim.serving.dp_schedule."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("ifsim.serving.dp_schedule")
