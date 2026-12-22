"""Fork additions to the adaptive integrators (2026-12-21): ej_tol and stop_at_T_total.

- defaults (ej_tol = 0.1, stop_at_T_total = False) are upstream exactly (same outputs as not passing them);
- stop_at_T_total: every orbit ends at T_total exactly (time-weighted bins integrate to T_total); an orbit that
  cannot reach T_total within N_max steps is invalid; the trajectory is frozen after T_total;
- ej_tol: an orbit whose E_J drift exceeds ej_tol is invalid.
"""
import jax
import jax.numpy as jnp
import numpy as np

from schwarmax.integrates import (_integrate_adaptive_chunked_vmap, _integrate_adaptive_batch_chunked_vmap,
                                  _integrate_adaptive_withtraj_vmap)

G = 4.498502151469554e-06


def pot(x, y, z):
    """Miyamoto-Nagai plus a weak m = 2 term (so the rotating frame matters)."""
    R2 = x * x + y * y
    mn = -G * 6e10 / jnp.sqrt(R2 + (3.0 + jnp.sqrt(z * z + 0.09)) ** 2)
    return mn * (1.0 + 0.05 * (x * x - y * y) / (R2 + 4.0))


acc = jax.jit(lambda x, y, z: -jnp.stack(jax.grad(lambda p: jnp.sum(pot(p[0], p[1], p[2])))(jnp.stack([x, y, z]))))
pot_j = jax.jit(pot)
OMEGA = 40.0
GRID = dict(Rzphi_minmax=jnp.array([[0, 10.], [-3, 3], [-jnp.pi, jnp.pi]]), nRzphi=jnp.array([10, 6, 6]))
DUMMY = (1, jnp.zeros(1, dtype=jnp.int32), jnp.ones(1, dtype=jnp.int32))


def w0s(n=6):
    rng = np.random.default_rng(2)
    R = rng.uniform(2, 8, n)
    ph = rng.uniform(0, 2 * np.pi, n)
    v = 200 * 1.0227 * rng.uniform(0.8, 1.0, n)
    return jnp.asarray(np.column_stack([R * np.cos(ph), R * np.sin(ph), rng.normal(0, 0.2, n),
                                        -v * np.sin(ph), v * np.cos(ph), rng.normal(0, 20, n)]), dtype=jnp.float32)


def run_single(w, N_max, T_total, chunk=100, ej_tol=0.1, stop=False):
    n = w.shape[0]
    T = jnp.full(n, T_total, dtype=jnp.float32)
    return _integrate_adaptive_chunked_vmap(
        w, acc, pot_j, N_max, T, T / 100, OMEGA, 1e-7, 1e-4, 1e-5, 0.3, *DUMMY, GRID["Rzphi_minmax"],
        jnp.array([[-1., 1.], [-1., 1.]]), GRID["nRzphi"], jnp.array([1, 1]), 360, jnp.zeros(1), jnp.ones(1),
        jnp.eye(3), chunk, ej_tol, stop, "bs23", 1)


def test_defaults_are_upstream():
    w = w0s()[:, None, :].repeat(2, axis=1)
    T = jnp.full((6, 2), 5.0, dtype=jnp.float32)
    args = (w, acc, pot_j, 1000, T, T / 100, OMEGA, 1e-7, 1e-4, 1e-5, 0.3, *DUMMY, GRID["Rzphi_minmax"],
            jnp.array([[-1., 1.], [-1., 1.]]), GRID["nRzphi"], jnp.array([1, 1]), 360, jnp.zeros(1), jnp.ones(1),
            jnp.eye(3), 100)
    a = _integrate_adaptive_batch_chunked_vmap(*args)
    b = _integrate_adaptive_batch_chunked_vmap(*args, ej_tol=0.1, stop_at_T_total=False)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_stop_at_T_total():
    w = w0s()
    T_total = 3.0
    out = run_single(w, 5000, T_total, ej_tol=0.1, stop=True)
    valid, T_int, Rz = np.asarray(out[7]), np.asarray(out[9]), np.asarray(out[0])
    assert np.all(valid == 1)
    # T_integrated sums the 4 symmetric copies (4 * t_final): every orbit stopped at T_total
    np.testing.assert_allclose(T_int / 4, T_total, rtol=2e-5)
    # without the stop the same orbits run well past T_total
    free = np.asarray(run_single(w, 5000, T_total)[9]) / 4
    assert np.all(free > 1.5 * T_total)                    # measured: 5.6-11.9 for T_total = 3
    # time fractions inside the grid are <= 1
    assert np.all(Rz.sum(1) <= 1 + 1e-5)


def test_stop_cap_makes_invalid():
    """With too few steps to reach T_total, stop_at_T_total marks the orbit invalid."""
    out = run_single(w0s(), 200, 50.0, chunk=100, ej_tol=0.1, stop=True)
    assert np.all(np.asarray(out[7]) == 0)


def test_ej_tol():
    w = w0s()
    loose = np.asarray(run_single(w, 5000, 3.0, ej_tol=0.1, stop=True)[7])
    tight = np.asarray(run_single(w, 5000, 3.0, ej_tol=1e-12, stop=True)[7])
    assert np.all(loose == 1) and np.all(tight == 0)


def test_withtraj_frozen_after_T_total():
    w = w0s(3)
    T = jnp.full(3, 2.0, dtype=jnp.float32)
    r = _integrate_adaptive_withtraj_vmap(
        w, acc, pot_j, 3000, T, T / 100, OMEGA, 1e-7, 1e-4, 1e-5, 0.3, *DUMMY, GRID["Rzphi_minmax"],
        jnp.array([[-1., 1.], [-1., 1.]]), GRID["nRzphi"], jnp.array([1, 1]), 360, jnp.zeros(1), jnp.ones(1),
        jnp.eye(3), 0.1, True, "bs23")
    traj, t = np.asarray(r[10]), np.asarray(r[11])
    np.testing.assert_allclose(t[:, -1], 2.0, rtol=2e-5)
    k = np.argmax(t >= 2.0 * (1 - 1e-6), axis=1)
    for i in range(3):
        assert np.all(traj[i, k[i]:] == traj[i, k[i]])
