"""End-to-end regression of the v1 example likelihood on the CPU, against values recorded on upstream code.

Reference: likelihood.model_likelihood at the example's ground truth, 500 orbits, CPU, jax 0.7.2, recorded
2026-12-21 on the UNMODIFIED upstream commit 12671cf (flat layout). Library seed 1 was made there by wrapping
jax.random.PRNGKey to add 100_003 to every seed and redrawing the starting positions the same way, i.e. the
method of accreted_gaia_dr4/code/schwarmax_library_noise.py. Passing here therefore shows that
(a) the package move changed nothing, and (b) library_seed=s builds exactly the libraries of that measurement.

On the machine type that recorded them (Engaging mit_quicktest, x86-64 CPU) the values are reproduced bit for bit.
Other CPUs may differ in the last bits, and the orbit integration amplifies such differences, hence the tolerance.
GPU values differ by much more (see the setup note of accreted_gaia_dr4) and are not tested here.
"""
import math
from pathlib import Path

import jax
import numpy as np
import pytest

from schwarmax.likelihood import model_likelihood
from schwarmax.utils import load_data_bootstrap

EXAMPLE = str(Path(__file__).resolve().parents[1] / "example") + "/"
DATAFILE = "mock_Nbody_galaxy_beta65_gamma45_D50.pkl"
N_ORB = 500
TRUTH = [10.76, 10.83, 10.2, math.log10(7.76), math.log10(12.0), math.log10(0.9), math.log10(4.87),
         25 * math.pi / 180, 65 * math.pi / 180, 45 * math.pi / 180, 0., 1.40]
REFERENCE = {0: -70139.5078125, 1: -59343.20703125}
REL_TOL = 1e-4


@pytest.mark.slow
@pytest.mark.skipif(jax.default_backend() != "cpu", reason="reference values are CPU values")
@pytest.mark.parametrize("seed", sorted(REFERENCE))
def test_model_likelihood_matches_upstream(seed):
    d = load_data_bootstrap(EXAMPLE, DATAFILE, n_samples=N_ORB, library_seed=seed)
    logL = float(model_likelihood(jax.numpy.asarray(TRUTH), d, d["total_bins"], d["Rzphi_n_tot"],
                                  library_seed=seed))
    print(f"library_seed={seed}: logL={logL!r} (reference {REFERENCE[seed]!r})")
    assert np.isfinite(logL)
    assert logL == pytest.approx(REFERENCE[seed], rel=REL_TOL)
