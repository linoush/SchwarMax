"""The optional density_func_axi of the improved Jeans solver (fork addition, 2026-12-21).

- None (default) is the original code path;
- given, it replaces the tracer density everywhere: the result equals calling the solver with
  density_func = density_func_axi;
- for an axisymmetric tracer, passing it as density_func_axi changes nothing;
- for a barred tracer, the moments with density_func_axi no longer depend on the azimuth of the star.
"""
import jax
import jax.numpy as jnp
import numpy as np

from schwarmax.jeans import get_jeans_moments_improved_vmap, get_w0_new_improved

G = 4.498502151469554e-06  # kpc^3 / Msun / Gyr^2 (value does not matter here)


def phi_mn(x, y, z, pb, ph):
    """Miyamoto-Nagai, axisymmetric."""
    a, b, M = 3.0, 0.3, 6e10
    R2 = x * x + y * y
    return -G * M / jnp.sqrt(R2 + (a + jnp.sqrt(z * z + b * b)) ** 2)


def rho_axi(x, y, z, p):
    R = jnp.sqrt(x * x + y * y)
    return jnp.exp(-R / 2.5) / jnp.cosh(z / 0.3) ** 2


def rho_bar(x, y, z, p):
    """Axisymmetric disc plus an elongated bar along x."""
    return rho_axi(x, y, z, p) + 3.0 * jnp.exp(-jnp.sqrt(x * x + (y / 0.4) ** 2) / 1.2) / jnp.cosh(z / 0.3) ** 2


def moments(x, y, z, dens, dens_axi=None):
    return np.array(get_jeans_moments_improved_vmap(jnp.asarray(x), jnp.asarray(y), jnp.asarray(z), {}, {}, phi_mn,
                                                    dens, 1.0, 5.0, 64, dens_axi))


def points():
    R = np.linspace(1.0, 8.0, 8)
    return R, np.zeros_like(R), np.full_like(R, 0.2)


def test_axi_density_replaces_tracer():
    x, y, z = points()
    np.testing.assert_array_equal(moments(x, y, z, rho_bar, rho_axi), moments(x, y, z, rho_axi))


def test_axisymmetric_tracer_unchanged():
    x, y, z = points()
    np.testing.assert_array_equal(moments(x, y, z, rho_axi, rho_axi), moments(x, y, z, rho_axi))


def test_barred_tracer_azimuth_dependence():
    """Original path: at the same (R, z), a star on the bar's short axis gets a different v_phi from one on the long
    axis (the radial pressure is taken along the long axis but divided by the local nu). With density_func_axi the
    moments depend on (R, z) only."""
    R = np.array([1.5, 2.5])
    z = np.full(2, 0.2)
    long_ = moments(R, 0 * R, z, rho_bar)
    short = moments(0 * R, R, z, rho_bar)
    assert np.max(np.abs(long_[0] - short[0]) / long_[0]) > 0.05          # v_phi differs by > 5%
    long_a = moments(R, 0 * R, z, rho_bar, rho_axi)
    short_a = moments(0 * R, R, z, rho_bar, rho_axi)
    np.testing.assert_allclose(long_a, short_a, rtol=1e-5)


def test_w0_default_is_original():
    w0 = jnp.array([[2.0, 0.5, 0.1, 0, 0, 0], [5.0, -1.0, -0.3, 0, 0, 0]])
    k = jax.random.split(jax.random.PRNGKey(0), 3)
    a = get_w0_new_improved(w0, *k, 2, {}, {}, phi_mn, rho_bar)
    b = get_w0_new_improved(w0, *k, 2, {}, {}, phi_mn, rho_bar, density_func_axi=None)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    c = get_w0_new_improved(w0, *k, 2, {}, {}, phi_mn, rho_bar, density_func_axi=rho_axi)
    d = get_w0_new_improved(w0, *k, 2, {}, {}, phi_mn, rho_axi)
    np.testing.assert_array_equal(np.asarray(c), np.asarray(d))
