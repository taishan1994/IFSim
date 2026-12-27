"""Compatibility path for ifsim.serving.joint_cache."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("ifsim.serving.joint_cache")
