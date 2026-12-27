"""Compatibility path for ifsim.execution_engine.lifetime."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("ifsim.execution_engine.lifetime")
