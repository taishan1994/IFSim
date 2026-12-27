"""Compatibility path for ifsim.validation.cases."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("ifsim.validation.cases")
