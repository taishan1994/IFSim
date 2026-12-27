"""Compatibility path for ifsim.hardware.execution."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("ifsim.hardware.execution")
