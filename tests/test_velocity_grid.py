"""Fork option vel_grid (2026-12-22): velocity moments in (R, |z|, phi mod pi) bins inside the chunked integrator."""
import numpy as np
import jax.numpy as jnp
from jax.experimental import enable_x64

from schwarmax.constants import KPCGYR_TO_KMS
from schwarmax.integrates import (_integrate_adaptive_batch_chunked_vmap, _integrate_adaptive_withtraj_vmap, _velocity_moments,
                                  integrate_adaptive_barred_chunked, integrate_velocity_library)
from test_integrator_dop853 import acc, pot, DUMMY, GRID, OMEGA, _w0

EDGES = (np.array([0.0, 2.0, 4.0, 5.5, 7.0, 9.0, 12.0]), np.array([0.0, 0.1, 0.3, 1.0]), np.linspace(0, np.pi, 5))


def direct(y, dt):
    """Independent numpy version: np.histogramdd on folded points."""
    x = np.asarray(y, float); v = x[:, 3:] * KPCGYR_TO_KMS; R = np.hypot(x[:, 0], x[:, 1]); ph = np.arctan2(x[:, 1], x[:, 0])
    vR, vp = v[:, 0] * np.cos(ph) + v[:, 1] * np.sin(ph), -v[:, 0] * np.sin(ph) + v[:, 1] * np.cos(ph)
    vz = v[:, 2] * np.where(x[:, 2] < 0, -1, 1); p = np.c_[R, np.abs(x[:, 2]), np.mod(ph, np.pi)]
    return np.stack([np.histogramdd(p, EDGES, weights=dt * q)[0].ravel() for q in (1 + 0 * R, vR, vp, vz, vR**2, vp**2, vz**2)], -1)


def test_binning_equals_histogram_and_folds():
    with enable_x64():
        rng = np.random.default_rng(0); g = tuple(jnp.asarray(e) for e in EDGES)
        y = np.c_[rng.uniform(-9, 9, (5000, 2)), rng.normal(0, 0.4, 5000), rng.normal(0, 150, (5000, 3))]; dt = rng.random(5000)
        a = np.asarray(_velocity_moments(jnp.asarray(y), jnp.asarray(dt), g))
        np.testing.assert_allclose(a, direct(y, dt), rtol=1e-10, atol=1e-8)
        for sg in ([1, 1, -1, 1, 1, -1], [-1, -1, 1, -1, -1, 1]):               # the model's symmetries leave every moment unchanged
            np.testing.assert_allclose(np.asarray(_velocity_moments(jnp.asarray(y * sg), jnp.asarray(dt), g)), a, rtol=1e-9, atol=1e-7)


ARGS = (*DUMMY, GRID[0], GRID[1], GRID[2], GRID[3], GRID[4], jnp.zeros(1), jnp.ones(1), jnp.eye(3))


def test_integrator_equals_stored_trajectory():
    with enable_x64():
        w0 = jnp.asarray(_w0(5, seed=3)); T = jnp.full(5, 3.0); g = tuple(jnp.asarray(e) for e in EDGES)
        tr = _integrate_adaptive_withtraj_vmap(w0, acc, pot, 2000, T, T / 100, OMEGA, 1e-7, 1e-6, 1e-6, 0.3, *ARGS, 0.01, True, "dop853")
        for i in range(5):
            r = integrate_adaptive_barred_chunked(w0[i], acc, pot, 2000, 3.0, 0.03, OMEGA, 1e-7, 1e-6, 1e-6, 0.3, *ARGS, 100, 0.01,
                                                  True, "dop853", 1, vel_grid=g)
            y = np.array(tr[10][i]); t = np.asarray(tr[11][i]); y[:, 3:] /= KPCGYR_TO_KMS          # withtraj returns km/s
            np.testing.assert_allclose(np.asarray(r[10]), direct(y, np.diff(np.r_[0.0, t])) / 3.0, rtol=1e-6, atol=1e-6)
            assert 0 < float(r[10][:, 0].sum()) <= 1 + 1e-9


def test_library_wrapper_keeps_the_other_outputs():
    """float64: identical to the existing batch wrapper to round-off (in float32 the two compile to different operation
    orders, so step sequences differ in the last digits and a point can change cell)."""
    with enable_x64():
        w = jnp.asarray(_w0(6, seed=4)).reshape(3, 2, 6); T = jnp.full((3, 2), 2.0)
        a = (w, acc, pot, 1000, T, T / 100, OMEGA, 1e-7, 1e-6, 1e-6, 0.3, *ARGS, 100)
        k = dict(ej_tol=0.01, stop_at_T_total=True, method="dop853", n_sub=8)
        old = _integrate_adaptive_batch_chunked_vmap(*a, **k)
        new, V = integrate_velocity_library(*a, vel_grid=tuple(jnp.asarray(e) for e in EDGES), **k)
        for p, q in zip(old, new):
            np.testing.assert_allclose(np.asarray(q), np.asarray(p), rtol=1e-8, atol=1e-10)
        V = np.asarray(V); assert V.shape == (3, 6 * 3 * 4, 7) and np.all(np.isfinite(V))
        m = V[..., 0] > 0
        assert np.all(V[..., 4][m] * V[..., 0][m] >= V[..., 1][m] ** 2 * (1 - 1e-9))    # <v^2> >= <v>^2


def test_invalid_orbit_contributes_nothing():
    w = jnp.asarray(_w0(2, seed=4), dtype=jnp.float32)[None]; T = jnp.full((1, 2), 2.0, dtype=jnp.float32)
    _, V = integrate_velocity_library(w, acc, pot, 100, T, T / 100, OMEGA, 1e-7, 1e-6, 1e-6, 0.001, *ARGS, 100, ej_tol=0.01,
                                      stop_at_T_total=True, method="dop853", vel_grid=tuple(jnp.asarray(e) for e in EDGES))
    assert np.all(np.asarray(V) == 0)                                                    # cannot reach T_total in 100 steps
