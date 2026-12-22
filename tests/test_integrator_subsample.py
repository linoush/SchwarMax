"""Fork option n_sub (2026-12-21): Hermite sub-sampling of each accepted step in the chunked (library) integrator.

1. The interpolant is exact on cubic trajectories and ends on y1.
2. float64, smooth analytic rotating potential: with large DOP853 steps, binning n_sub = 8 Hermite points per step
   gives R-z-phi time fractions much closer to a densely sampled reference than binning the step end points, the
   integrated time is unchanged, and all outputs are finite (rejected steps contribute nothing).
"""
import numpy as np
import jax.numpy as jnp
from jax.experimental import enable_x64

from schwarmax.integrates import _hermite_subsamples, _integrate_adaptive_chunked_vmap
from test_integrator_dop853 import acc, pot, DUMMY, GRID, OMEGA, _w0


def test_hermite_exact_on_cubics():
    with enable_x64():
        rng = np.random.default_rng(0)
        c = rng.normal(size=(4, 6))                       # y(t) = c0 + c1 t + c2 t^2 + c3 t^3, per component
        y = lambda t: c[0] + c[1] * t + c[2] * t**2 + c[3] * t**3
        f = lambda t: c[1] + 2 * c[2] * t + 3 * c[3] * t**2
        t0, dt, n = 0.3, 0.7, 8
        pts = np.asarray(_hermite_subsamples(jnp.asarray(y(t0)), jnp.asarray(y(t0 + dt)), jnp.asarray(f(t0)),
                                             jnp.asarray(f(t0 + dt)), dt, n))
        exact = np.array([y(t0 + dt * (j + 1) / n) for j in range(n)])
        np.testing.assert_allclose(pts, exact, rtol=0, atol=1e-13)
        assert np.array_equal(pts[-1], y(t0 + dt))


def _chunked(w0, T, dt0, rtol, atol, N_max, dt_max, method, n_sub, chunk=100):
    return _integrate_adaptive_chunked_vmap(
        w0, acc, pot, N_max, T, dt0, OMEGA, atol, rtol, 1e-9, dt_max, *DUMMY, GRID[0], GRID[1], GRID[2], GRID[3],
        GRID[4], jnp.zeros(1), jnp.ones(1), jnp.eye(3), chunk, 0.01, True, method, n_sub)


def test_subsampling_converges_to_dense_reference():
    with enable_x64():
        w0 = jnp.asarray(_w0(6, seed=11))
        T = jnp.full(6, 2.0)
        dt0 = T / 10                                       # large first step: some rejections occur
        ref = _chunked(w0, T, jnp.full(6, 1e-4), 1e-11, 1e-12, 12000, 2e-4, "dop853", 1)
        out = {n: _chunked(w0, T, dt0, 1e-6, 1e-7, 2000, 0.3, "dop853", n) for n in (1, 8)}
        f_ref = np.asarray(ref[0])
        assert np.all(np.asarray(ref[7]) == 1.0)
        np.testing.assert_allclose(np.asarray(ref[9]), 4 * 2.0, rtol=1e-12)
        tv = {}
        for n, r in out.items():
            assert np.all(np.asarray(r[7]) == 1.0)
            for a in r[:10]:
                assert np.all(np.isfinite(np.asarray(a)))
            np.testing.assert_allclose(np.asarray(r[9]), 4 * 2.0, rtol=1e-12)   # 4 symmetry copies
            tv[n] = 0.5 * np.abs(np.asarray(r[0]) - f_ref).sum(1)
        print("TV n_sub=1:", tv[1], "\nTV n_sub=8:", tv[8])
        assert np.median(tv[8]) < 0.25 * np.median(tv[1])
        assert np.all(tv[8] < tv[1])
