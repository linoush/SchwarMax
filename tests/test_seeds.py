"""library_seed: 0 reproduces upstream's hard-coded seeds; s shifts every library seed by SEED_STRIDE * s."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from schwarmax.seeds import MAX_LIBRARY_SEED, SEED_STRIDE, library_int_seed, library_key
from schwarmax.utils import expX_pdf_log, load_data_bootstrap, sample_from_logP, XexpX_pdf_log

EXAMPLE = str(Path(__file__).resolve().parents[1] / "example") + "/"
DATAFILE = "mock_Nbody_galaxy_beta65_gamma45_D50.pkl"
BASES = (42, 109, 2026, 911, 10086, 10010)      # every hard-coded library seed upstream


def test_stride_matches_noise_measurement():
    # accreted_gaia_dr4/code/schwarmax_library_noise.py shifted every seed by 100_003 * s
    assert SEED_STRIDE == 100_003


@pytest.mark.parametrize("base", BASES)
def test_library_key(base):
    assert np.array_equal(library_key(base, 0), jax.random.PRNGKey(base))
    assert np.array_equal(library_key(base), jax.random.PRNGKey(base))
    assert np.array_equal(library_key(base, 3), jax.random.PRNGKey(base + 3 * SEED_STRIDE))


def test_library_key_traced():
    """Inside jit, library_seed may be traced: same key as with a Python int."""
    f = jax.jit(lambda s: library_key(42, s))
    assert np.array_equal(f(jnp.int32(5)), jax.random.PRNGKey(42 + 5 * SEED_STRIDE))
    assert np.array_equal(f(jnp.int32(0)), jax.random.PRNGKey(42))


def test_library_int_seed_range():
    assert library_int_seed(42, 0) == 42
    assert library_int_seed(42, 2) == 42 + 2 * SEED_STRIDE
    assert max(BASES) + SEED_STRIDE * MAX_LIBRARY_SEED <= 2**31 - 1
    with pytest.raises(ValueError):
        library_int_seed(42, -1)
    with pytest.raises(ValueError):
        library_int_seed(42, MAX_LIBRARY_SEED + 1)


def _upstream_w0(n, off):
    """Upstream load_data_bootstrap's starting positions (commit 12671cf), with every seed shifted by off."""
    x_grid = np.linspace(0., 12., 1000)
    R = sample_from_logP(x_grid, XexpX_pdf_log(x_grid, 3), n, jax.random.PRNGKey(10086 + off))
    phi = np.random.default_rng(42 + off).uniform(0, 2 * np.pi, size=n)
    z_grid = np.linspace(0, 5, 1000)
    z = sample_from_logP(z_grid, expX_pdf_log(z_grid, 1.2), n, jax.random.PRNGKey(10010 + off))
    return np.array([R * np.cos(phi), R * np.sin(phi), z]).T


def test_load_data_bootstrap_library_seed():
    n = 300
    d0 = load_data_bootstrap(EXAMPLE, DATAFILE, n_samples=n)
    d0b = load_data_bootstrap(EXAMPLE, DATAFILE, n_samples=n, library_seed=0)
    d1 = load_data_bootstrap(EXAMPLE, DATAFILE, n_samples=n, library_seed=1)
    assert np.array_equal(d0["w0"], _upstream_w0(n, 0))
    assert np.array_equal(d0b["w0"], d0["w0"])
    assert np.array_equal(d1["w0"], _upstream_w0(n, SEED_STRIDE))
    assert not np.array_equal(d1["w0"], d0["w0"])
    # everything else, including the bootstrap draws of the data, is independent of the library seed
    assert d0.keys() == d1.keys()
    for k in d0:
        if k != "w0":
            a, b = d0[k], d1[k]
            if isinstance(a, (np.ndarray, jax.Array)):
                assert np.array_equal(np.asarray(a), np.asarray(b)), k
