"""Fork option method="dop853" (2026-12-21): the DOP853 step must be SciPy's DOP853.

float64, smooth analytic rotating potential (flattened logarithmic with a weak bar-like term), orbits integrated to
a fixed end time with the same first step and maximum step: accepted-step counts must be identical and the final
states equal to round-off. The chunked (library) path is checked to reach T_total with a valid orbit.
"""
import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental import enable_x64
from scipy.integrate import solve_ivp

from schwarmax.integrates import (_deriv_barred, _integrate_adaptive_withtraj_vmap,
                                  _integrate_adaptive_chunked_vmap)

V0SQ, Q2, RC2, OMEGA = (220.0 * 1.0227) ** 2, 0.8 ** 2, 1.0, 40.0


def acc(x, y, z):
    m = RC2 + x * x + 1.1 * y * y + z * z / Q2
    return (-V0SQ * x / m, -V0SQ * 1.1 * y / m, -V0SQ * z / Q2 / m)


def pot(x, y, z):
    return 0.5 * V0SQ * jnp.log(RC2 + x * x + 1.1 * y * y + z * z / Q2)


DUMMY = (1, jnp.zeros(1, dtype=jnp.int32), jnp.ones(1, dtype=jnp.int32))
GRID = (jnp.array([[0., 20.], [-5., 5.], [-jnp.pi, jnp.pi]]), jnp.array([[-1., 1.], [-1., 1.]]),
        jnp.array([20, 10, 16]), jnp.array([1, 1]), 3200)


def _w0(n=4, seed=3):
    rng = np.random.default_rng(seed)
    R = rng.uniform(3, 10, n); ph = rng.uniform(0, 2 * np.pi, n)
    v = 200 * 1.0227 * rng.uniform(0.8, 1.0, n)
    return np.column_stack([R * np.cos(ph), R * np.sin(ph), rng.normal(0, 0.2, n),
                            -v * np.sin(ph), v * np.cos(ph), rng.normal(0, 20, n)])


def _withtraj(w, T, dt0, rtol, atol, N_max, dt_min, dt_max, method):
    return _integrate_adaptive_withtraj_vmap(
        w, acc, pot, N_max, T, dt0, OMEGA, atol, rtol, dt_min, dt_max, *DUMMY, GRID[0], GRID[1], GRID[2], GRID[3],
        GRID[4], jnp.zeros(1), jnp.ones(1), jnp.eye(3), 1.0, True, method)


def test_dop853_matches_scipy():
    rtol, atol = 1e-8, 1e-9
    with enable_x64():
        w0 = _w0()
        T = np.full(len(w0), 1.0)
        dt0 = np.full(len(w0), 0.002)
        r = _withtraj(jnp.asarray(w0), jnp.asarray(T), jnp.asarray(dt0), rtol, atol, 4000, 1e-12, 0.3, "dop853")
        traj = np.array(r[10]); traj[..., 3:] /= 0.977792221   # km/s -> kpc/Gyr (KPCGYR_TO_KMS)
        t = np.asarray(r[11])
        f = jax.jit(lambda yv: _deriv_barred(yv, acc, OMEGA))
        for i in range(len(w0)):
            sol = solve_ivp(lambda tt, yy: np.asarray(f(jnp.asarray(yy))), (0, T[i]), w0[i], method="DOP853",
                            rtol=rtol, atol=atol, first_step=dt0[i], max_step=0.3)
            steps = np.diff(np.concatenate([[0.0], t[i]])) > 0
            last = np.nonzero(steps)[0].max()
            assert steps.sum() == sol.t.size - 1, (i, steps.sum(), sol.t.size - 1)
            np.testing.assert_allclose(t[i, last], T[i], rtol=1e-12)
            np.testing.assert_allclose(traj[i, last], sol.y[:, -1], rtol=1e-6, atol=1e-9 * np.abs(sol.y[:, -1]).max())


def test_dop853_chunked_reaches_T_total():
    w0 = jnp.asarray(_w0(6, seed=5), dtype=jnp.float32)
    T = jnp.full(6, 3.0, dtype=jnp.float32)
    res = _integrate_adaptive_chunked_vmap(
        w0, acc, pot, 2000, T, T / 100, OMEGA, 1e-7, 1e-6, 1e-6, 0.3, *DUMMY, GRID[0], GRID[1], GRID[2], GRID[3],
        GRID[4], jnp.zeros(1), jnp.ones(1), jnp.eye(3), 100, 0.01, True, "dop853", 1)
    valid, T_int = np.asarray(res[7]), np.asarray(res[9])
    assert np.all(valid == 1.0)
    np.testing.assert_allclose(T_int, 4 * 3.0, rtol=1e-4)         # T_acc counts the 4 symmetry copies
    # time fractions in the R-z-phi cells sum to the fraction of time inside the grid (<= 1)
    assert np.all(np.asarray(res[0]).sum(1) <= 1.0 + 1e-4)
