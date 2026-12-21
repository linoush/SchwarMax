"""Compatibility shim: this module lives in schwarmax/mge_model.py (fork layout, see README).

`import mge_model` with the repository root on sys.path returns the module schwarmax.mge_model itself, so
attributes set on one are seen through the other.
"""
import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module("schwarmax.mge_model")
