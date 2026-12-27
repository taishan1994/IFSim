"""Compatibility path for ifsim.operators.precision."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("ifsim.operators.precision")
