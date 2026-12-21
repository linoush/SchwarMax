"""Random seeds of the orbit library.

Upstream hard-codes every seed of the library: the starting positions in utils.load_data_bootstrap
(PRNGKey 10086 for R, numpy default_rng 42 for phi, PRNGKey 10010 for z) and, in each model.build_model*,
get_model_with_orbit* and model_deltaChi2_jackknife*, PRNGKey 42, 109, 2026 (Jeans velocities) and 911 (the
jittered copies of each orbit). Here each of them becomes base + SEED_STRIDE * library_seed, so

* library_seed = 0 reproduces upstream exactly, and
* library_seed = s reproduces the libraries of the accreted_gaia_dr4 noise measurement
  (code/schwarmax_library_noise.py, which shifts every seed by 100_003 * s).

The bootstrap draws of the data (numpy default_rng(42) in load_data_bootstrap) are NOT library seeds and do not
change. library_seed may be a traced integer inside jit (a new seed then needs no recompilation). Seeds are
int32 inside JAX with x64 off: keep 0 <= library_seed <= MAX_LIBRARY_SEED.
"""
import jax

SEED_STRIDE = 100_003
MAX_LIBRARY_SEED = (2**31 - 1 - 10_086) // SEED_STRIDE   # largest base seed is 10086


def library_key(base, library_seed=0):
    """jax PRNG key for hard-coded seed `base`, shifted for library `library_seed`."""
    return jax.random.PRNGKey(base + SEED_STRIDE * library_seed)


def library_int_seed(base, library_seed=0):
    """Integer seed (for numpy generators) for hard-coded seed `base`, shifted for library `library_seed`.
    Python ints only (used outside jit)."""
    library_seed = int(library_seed)
    if not 0 <= library_seed <= MAX_LIBRARY_SEED:
        raise ValueError(f"library_seed must be in [0, {MAX_LIBRARY_SEED}], got {library_seed}")
    return base + SEED_STRIDE * library_seed
