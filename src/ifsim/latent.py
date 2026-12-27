"""Compatibility path for ifsim.operators.latent."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("ifsim.operators.latent")
