"""Compatibility path for ifsim.serving.pd_resources."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("ifsim.serving.pd_resources")
