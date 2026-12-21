"""Compatibility shim: this module lives in schwarmax/dehnen_bar.py (fork layout, see README).

`import dehnen_bar` with the repository root on sys.path returns the module schwarmax.dehnen_bar itself, so
attributes set on one are seen through the other.
"""
import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module("schwarmax.dehnen_bar")
