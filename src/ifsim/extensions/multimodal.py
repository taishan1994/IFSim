"""Compatibility path for ifsim.model.multimodal."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("ifsim.model.multimodal")
