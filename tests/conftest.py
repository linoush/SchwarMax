"""Tests run on the CPU unless JAX_PLATFORMS is already set (e.g. JAX_PLATFORMS=cuda to run them on a GPU)."""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
