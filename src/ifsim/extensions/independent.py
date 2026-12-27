"""Compatibility path for ifsim.model.independent."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("ifsim.model.independent")
