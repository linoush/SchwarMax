"""SchwarMAX: GPU Schwarzschild orbit-superposition modelling in JAX.

Fork layout (branch mw-dr4): the modules live in this package and import each other relatively.
The upstream flat layout (``from model import build_model`` with the repository root on sys.path)
still works through the shim modules in the repository root, which return these same module objects.
Submodules are not imported here, so ``import schwarmax`` stays cheap.
"""
