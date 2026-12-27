"""Compatibility path for ifsim.model.output_path."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("ifsim.model.output_path")
