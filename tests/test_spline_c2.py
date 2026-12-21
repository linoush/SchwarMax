"""Fork fix (2026-12-21): tensor-product bicubic spline with the cross table M_xy.

Upstream interpolated M_y linearly in x between grid columns, which made the interpolant continuous but its gradient
discontinuous at every grid line. With M_xy (returned by jax_precompute_splines) the evaluation is the tensor product
of SchwarMAX's 1D not-a-knot cubic splines: C^2 in each variable, and exact for any product of cubics.
"""
import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental import enable_x64

from schwarmax.CubicSpline import (jax_precompute_splines, cubic_spline_evaluate,
                                   cubic_spline_evaluate_with_derivs)


def _grid():
    x = np.sinh(np.linspace(0.0, 3.0, 23))          # non-uniform, like the asinh grids
    y = np.sinh(np.linspace(0.0, 2.5, 19))
    return x, y


def _cubic(x, y):
    p = 0.3 + 1.1 * x - 0.4 * x**2 + 0.05 * x**3
    q = -1.2 + 0.7 * y + 0.2 * y**2 - 0.03 * y**3
    dp = 1.1 - 0.8 * x + 0.15 * x**2
    dq = 0.7 + 0.4 * y - 0.09 * y**2
    return p * q, dp * q, p * dq


def test_tensor_product_cubic_is_exact():
    with enable_x64():
        x, y = _grid()
        X, Y = np.meshgrid(x, y, indexing="ij")
        vals = _cubic(X, Y)[0]
        Mx, My, Mxy = jax_precompute_splines((jnp.asarray(x), jnp.asarray(y)), jnp.asarray(vals))
        rng = np.random.default_rng(0)
        pts = np.column_stack([rng.uniform(x[0], x[-1], 500), rng.uniform(y[0], y[-1], 500)])
        f, fx, fy = _cubic(pts[:, 0], pts[:, 1])
        v, dvx, dvy = cubic_spline_evaluate_with_derivs(jnp.asarray(pts), (jnp.asarray(x), jnp.asarray(y)),
                                                        jnp.asarray(vals), Mx, My, Mxy, fill_value=0.0)
        v2 = cubic_spline_evaluate(jnp.asarray(pts), (jnp.asarray(x), jnp.asarray(y)), jnp.asarray(vals),
                                   Mx, My, Mxy, fill_value=0.0)
        scale = np.abs(f).max()
        assert np.abs(np.asarray(v) - f).max() < 1e-10 * scale
        assert np.abs(np.asarray(v2) - f).max() < 1e-10 * scale
        assert np.abs(np.asarray(dvx) - fx).max() < 1e-9 * np.abs(fx).max()
        assert np.abs(np.asarray(dvy) - fy).max() < 1e-9 * np.abs(fy).max()
        # upstream (M_xy=None) is not exact for this function: the y-curvature is interpolated linearly in x
        _, _, dvy_up = cubic_spline_evaluate_with_derivs(jnp.asarray(pts), (jnp.asarray(x), jnp.asarray(y)),
                                                         jnp.asarray(vals), Mx, My, None, fill_value=0.0)
        assert np.abs(np.asarray(dvy_up) - fy).max() > 1e-4 * np.abs(fy).max()


def _jump(x, y, vals, Mx, My, Mxy, axis, eps=1e-9):
    """Largest change of the gradient across the interior nodes of `axis` (other coordinate mid-cell)."""
    if axis == 1:
        nodes = y[1:-1]
        other = 0.5 * (x[3] + x[4])
        a = np.column_stack([np.full(nodes.size, other), nodes - eps])
        b = np.column_stack([np.full(nodes.size, other), nodes + eps])
    else:
        nodes = x[1:-1]
        other = 0.5 * (y[3] + y[4])
        a = np.column_stack([nodes - eps, np.full(nodes.size, other)])
        b = np.column_stack([nodes + eps, np.full(nodes.size, other)])
    g = (jnp.asarray(x), jnp.asarray(y))
    ra = cubic_spline_evaluate_with_derivs(jnp.asarray(a), g, jnp.asarray(vals), Mx, My, Mxy, fill_value=0.0)
    rb = cubic_spline_evaluate_with_derivs(jnp.asarray(b), g, jnp.asarray(vals), Mx, My, Mxy, fill_value=0.0)
    return max(np.abs(np.asarray(rb[1]) - np.asarray(ra[1])).max(), np.abs(np.asarray(rb[2]) - np.asarray(ra[2])).max())


def test_gradient_continuous_across_nodes():
    with enable_x64():
        x, y = _grid()
        X, Y = np.meshgrid(x, y, indexing="ij")
        vals = -1.0 / np.sqrt(1.0 + X**2 + 2.0 * Y**2) + 0.1 * np.exp(-Y) * np.cos(X)   # smooth, not separable
        Mx, My, Mxy = jax_precompute_splines((jnp.asarray(x), jnp.asarray(y)), jnp.asarray(vals))
        for axis in (0, 1):
            fixed = _jump(x, y, vals, Mx, My, Mxy, axis)
            upstream = _jump(x, y, vals, Mx, My, None, axis)
            assert fixed < 1e-7, (axis, fixed)
            assert upstream > 1e3 * fixed, (axis, upstream, fixed)


def test_derivatives_match_finite_differences():
    with enable_x64():
        x, y = _grid()
        X, Y = np.meshgrid(x, y, indexing="ij")
        vals = -1.0 / np.sqrt(1.0 + X**2 + 2.0 * Y**2)
        Mx, My, Mxy = jax_precompute_splines((jnp.asarray(x), jnp.asarray(y)), jnp.asarray(vals))
        g = (jnp.asarray(x), jnp.asarray(y))
        rng = np.random.default_rng(1)
        pts = np.column_stack([rng.uniform(x[1], x[-2], 200), rng.uniform(y[1], y[-2], 200)])
        _, dx, dy = cubic_spline_evaluate_with_derivs(jnp.asarray(pts), g, jnp.asarray(vals), Mx, My, Mxy, fill_value=0.0)
        h = 1e-6
        val = lambda p: np.asarray(cubic_spline_evaluate(jnp.asarray(p), g, jnp.asarray(vals), Mx, My, Mxy, fill_value=0.0))
        fdx = (val(pts + [h, 0]) - val(pts - [h, 0])) / (2 * h)
        fdy = (val(pts + [0, h]) - val(pts - [0, h])) / (2 * h)
        assert np.abs(np.asarray(dx) - fdx).max() < 1e-7
        assert np.abs(np.asarray(dy) - fdy).max() < 1e-7


def test_legacy_call_unchanged():
    """Calls without M_xy (upstream signature) still give upstream's linear-in-x interpolation of M_y."""
    x, y = _grid()
    X, Y = np.meshgrid(x, y, indexing="ij")
    vals = jnp.asarray(-1.0 / np.sqrt(1.0 + X**2 + 2.0 * Y**2), dtype=jnp.float32)
    Mx, My, _ = jax_precompute_splines((jnp.asarray(x, jnp.float32), jnp.asarray(y, jnp.float32)), vals)
    g = (jnp.asarray(x, jnp.float32), jnp.asarray(y, jnp.float32))
    pts = jnp.asarray([[0.7, 0.4], [3.1, 1.9], [8.0, 0.05]], dtype=jnp.float32)
    v = cubic_spline_evaluate(pts, g, vals, Mx, My, fill_value=0.0)
    # upstream formula, written out
    xa, ya = np.asarray(g[0]), np.asarray(g[1])
    ref = []
    for px, py in np.asarray(pts):
        i = np.clip(np.searchsorted(xa, px) - 1, 0, len(xa) - 2); j = np.clip(np.searchsorted(ya, py) - 1, 0, len(ya) - 2)
        hx, hy = xa[i + 1] - xa[i], ya[j + 1] - ya[j]; tx, ty = (px - xa[i]) / hx, (py - ya[j]) / hy
        V, MX, MY = np.asarray(vals), np.asarray(Mx), np.asarray(My)
        fx = lambda jj: ((1 - tx) * V[i, jj] + tx * V[i + 1, jj]
                         + (((1 - tx)**3 - (1 - tx)) * MX[i, jj] + (tx**3 - tx) * MX[i + 1, jj]) * hx**2 / 6)
        my = lambda jj: (1 - tx) * MY[i, jj] + tx * MY[i + 1, jj]
        ref.append((1 - ty) * fx(j) + ty * fx(j + 1) + (((1 - ty)**3 - (1 - ty)) * my(j) + (ty**3 - ty) * my(j + 1)) * hy**2 / 6)
    np.testing.assert_allclose(np.asarray(v), np.array(ref), rtol=2e-6)
