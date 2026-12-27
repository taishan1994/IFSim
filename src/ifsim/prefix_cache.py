"""Compatibility path for ifsim.serving.prefix_cache."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("ifsim.serving.prefix_cache")
