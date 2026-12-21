"""Package layout: the modules live in schwarmax/, and the repository-root shims return the same module objects."""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "schwarmax"
FORK_ONLY = {"__init__", "seeds"}          # package modules with no upstream flat counterpart
MODULES = sorted(p.stem for p in PKG.glob("*.py") if p.stem not in FORK_ONLY)


def test_every_module_has_a_shim():
    assert sorted(p.stem for p in ROOT.glob("*.py")) == MODULES


def test_no_absolute_intra_package_imports():
    alt = "|".join(MODULES + ["seeds"])
    for p in PKG.glob("*.py"):
        bad = re.findall(rf"^\s*(?:from|import) ({alt})\b", p.read_text(), flags=re.M)
        assert not bad, f"{p.name}: absolute import of {bad}"


def test_shims_return_the_package_modules():
    """With the repository root on sys.path (the upstream/notebook usage), `import m` is schwarmax.m itself."""
    code = (f"import sys, importlib; sys.path.insert(0, {str(ROOT)!r})\n"
            f"for m in {MODULES!r}:\n"
            "    assert importlib.import_module(m) is importlib.import_module('schwarmax.' + m), m\n"
            "print('ok')")
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    r = subprocess.run([sys.executable, "-c", code], cwd="/", env=env, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr[-2000:]
