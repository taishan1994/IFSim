"""Compatibility path for ifsim.model.speculation."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("ifsim.model.speculation")
