"""Compatibility shim: this module lives in schwarmax/model.py (fork layout, see README).

`import model` with the repository root on sys.path returns the module schwarmax.model itself, so
attributes set on one are seen through the other.
"""
import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module("schwarmax.model")
