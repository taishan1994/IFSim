"""Compatibility path for ifsim.operators.hybrid_kernels."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("ifsim.operators.hybrid_kernels")
