# SchwarMAX

**A GPU-friendly Schwarzschild orbit-superposition modelling framework for barred galaxies, implemented in [JAX](https://github.com/google/jax).**

SchwarMAX reconstructs the mass distribution and orbital structure of a galaxy
from integral-field-unit (IFU) stellar kinematics. Given Voronoi-binned surface
density, mean line-of-sight velocity, velocity dispersion, and Gauss–Hermite
moments (h₁–h₄), it jointly constrains a dark-matter halo, a stellar disc, a
rotating stellar bar, the viewing geometry, the stellar mass-to-light ratio, and
the bar pattern speed.

The heavy inner loop — building an orbital library, integrating orbits in the
bar's rotating frame, projecting them into observables, and solving a
non-negative least-squares (NNLS) problem for the orbital weights — is written to
run entirely on the GPU. A full model evaluation takes **~1 second on an NVIDIA
A100**, roughly an order of magnitude faster than traditional CPU
implementations, which makes it practical to explore a 10–20 dimensional
parameter space with MCMC.

This code accompanies the paper:

> **SchwarMAX: a GPU-friendly Schwarzschild orbit-superposition modelling framework**
> H. Zhang, D. Chemaly, E. Vasiliev, V. Belokurov, N. W. Evans, J. Shen (2026), submitted to MNRAS.

---

## Fork changes (branch `mw-dr4`, for Gaia DR4 Milky Way models)

This fork of [Hanyuan0908/SchwarMax](https://github.com/Hanyuan0908/SchwarMax) adapts the code to
3D Milky Way kinematics. Changes so far (none alters any number the upstream code computes):

- **Package layout.** The modules moved to `schwarmax/` and import each other relatively;
  `pyproject.toml` makes it installable (`pip install --no-deps -e .`). Each upstream module name
  keeps a shim at the repository root, so `from model import build_model` (the notebooks, the
  NGC 4371 scripts) still works and returns the very same module object.
- **`library_seed`.** Upstream hard-codes every random seed of the orbit library: the starting
  positions in `utils.load_data_bootstrap` and the Jeans velocities and jittered copies in
  `build_model*`, `get_model_with_orbit*` and `model_deltaChi2_jackknife*`. All of these, and
  `likelihood.model_likelihood`, `calculate_delta_chi2` and `make_mge_logL`, now take
  `library_seed=0`; seed `s` shifts every library seed by `100_003 * s` (`schwarmax/seeds.py`).
  `library_seed=0` is upstream exactly. The bootstrap draws of the data do not depend on it.
  It may be traced inside `jit`, so a new library needs no recompilation.
- **Comments.** Two comments described the v1 rotation convention (clockwise seeding, −Ω_bar) as
  the v2 one; v2 (`build_model_acc*`, `get_w0_new_improved`) seeds anticlockwise with +Ω_bar.
- **`density_func_axi` (2026-12-21).** `jeans.get_jeans_moments_improved`, `get_w0_new_improved`
  and `build_model_acc` take an optional m = 0 tracer density. Upstream's improved solver takes
  the radial pressure gradient along φ = 0 (the bar's long axis) but divides by ν at the star, so
  with a barred tracer v_φ is biased away from the long axis (for the Milky Way bar it drops to 0
  across the bar at R ≈ 1.5 kpc). Given `density_func_axi`, every ν in the solver uses it: the
  axisymmetric Jeans solution in the m = 0 potential. `None` (default) is upstream exactly
  (`tests/test_jeans_axi.py`; the slow regression tests are unchanged).
- **Integrator options (2026-12-21).** The adaptive integrators (`integrates.py`, chunked and
  `withtraj`, single-orbit and batch) take `ej_tol` (E_J drift tolerance, upstream 0.1) and
  `stop_at_T_total` (static; upstream False). With the stop, the step that would pass T_total is
  shortened to land on it, later steps carry no time weight, and an orbit is valid only if it
  reached T_total within N_max steps (N_max becomes a cap). Without it, as upstream, all N_max
  steps are taken whatever time they reach. The batch-level vmaps keep upstream's positional
  signatures and take the two as keywords (`tests/test_integrator_options.py`).
- **C² spline (2026-12-21, on by default).** Upstream's "separable bicubic" interpolation
  (`CubicSpline.py`) interpolated the y-curvature table `M_y` linearly in x between grid columns,
  so the interpolant was continuous but its gradient (the force) jumped at every grid line (for the
  Milky Way potentials: ~1e-4–1e-3 of a_z across z nodes). `jax_precompute_splines` now returns
  `(M_x, M_y, M_xy)`, with `M_xy` the x-curvature of `M_y`, and the evaluators take `M_xy` after
  `M_y` and interpolate `M_y` with the cubic formula: the tensor-product spline, C² in each
  variable. The potential dicts carry `'Mxy_real'`, `'Mxy_img'` (`add_cross_derivatives` adds them to
  an old dict); `M_xy=None` gives the upstream interpolation. The y-derivative is also formed from
  differences of tabulated values (no cancellation of two interpolated rows). The v1 example uses
  analytic potentials and is unaffected (`tests/test_spline_c2.py`). In float32, build the tables
  from values already rounded to float32, or the rounding of the values (~ulp(|Φ|)) brings the
  jumps back.
- **DOP853 integrator option (2026-12-21).** The adaptive integrators and their batch wrappers take
  a static `method`: `"bs23"` (upstream, Bogacki–Shampine 2(3), 3 force evaluations per step) or
  `"dop853"` (Hairer's 8(5,3) Dormand–Prince pair exactly as SciPy's `solve_ivp(method="DOP853")`:
  SciPy's coefficient tables, error norm and step-size rules; 12 force evaluations per step). On
  Milky Way thin-disk orbits over 100 periods, DOP853 at rtol 1e-6 loses 0.2% of the vertical
  amplitude against 2% (BS23 rtol 1e-5) and 17% (BS23 rtol 1e-4), for ~2× the force evaluations
  of BS23 at rtol 1e-5. `tests/test_integrator_dop853.py` checks it against SciPy step by step.
- **Hermite sub-sampling option (2026-12-21).** The chunked (library) integrator and its batch
  wrapper take a static `n_sub` (default 1: upstream, each accepted step binned at its end point with
  weight dt). With `n_sub = n > 1`, each accepted step is binned at the n points x = (j + 1)/n of the
  cubic Hermite interpolant built from the state and its derivative at both ends (no extra force
  evaluations), each with weight dt/n. DOP853's large steps sample an orbit coarsely at the end
  points alone; on Milky Way disk orbits, n = 8 cut the median cell-occupancy error (total
  variation) from 6.5e-3 to 1.0e-3. `tests/test_integrator_subsample.py`.
- **Velocity-moment bins (2026-12-22).** `integrate_velocity_library` takes a static-shape `vel_grid`
  (edges in R, |z| and azimuth modulo 180°, in the bar frame) and returns, besides the density
  library, the time average of (1, v_R, v_φ, v_z, v_R², v_φ², v_z²) in each bin for each orbit, from
  the same Hermite sub-samples. Velocities are inertial; v_z changes sign below the plane.
  `integrate_adaptive_barred_chunked` takes the same `vel_grid` (default None: unchanged outputs).
  `tests/test_velocity_grid.py`.
- **Tests** in `tests/` (`python -m pytest`; CPU by default). `-m "not slow"` runs in seconds; the
  slow tests build 500-orbit libraries and compare the v1 example likelihood with values recorded
  on the unmodified upstream commit `12671cf`.

## What the method does

SchwarMAX follows the classic Schwarzschild recipe (see §2 of Vasiliev & Valluri
2020 for a general overview), with each stage re-implemented for accelerators:

1. **Potential construction** — analytic density–potential pairs for an NFW
   halo, a Miyamoto–Nagai disc, and a Dehnen & Aly (2023) T3 bar + V4 boxy/peanut
   bulge. (Cylindrical-spline expansions of arbitrary densities are also
   supported.)
2. **Orbit library** — initial conditions are sampled from a fiducial
   double-exponential disc, given velocities from the axisymmetrised Jeans
   equations, and integrated in the bar's co-rotating frame with an adaptive
   third-order (Bogacki–Shampine) integrator. Fourfold bar symmetry is applied.
3. **Projection to observables** — orbits are rotated to the sky frame via three
   Euler angles (α, β, γ) and binned into the Voronoi apertures and a 3-D
   (R, φ, z) grid; per-orbit Gauss–Hermite moments are accumulated on the fly.
4. **Orbital-weight optimisation** — an ADMM non-negative least-squares solver
   finds the weights that best reproduce the density and LOSVD, with a
   bootstrap-marginalised, jackknife-rescaled likelihood used to drive the MCMC.

Validation on mock IFU data from a barred *N*-body simulation recovers the
density profiles, rotation curve, enclosed-mass profile, orbital structure, and
bar pattern speed (to ≲10%) across a range of viewing angles.

---

## Repository layout

The package modules live in `schwarmax/` (fork change, see "Fork changes" above);
the file names in the table are those inside `schwarmax/`. Either install the package and
import `schwarmax.model`, or, as upstream, put the repo root on your `sys.path` and import
directly (e.g. `from model import build_model`): a shim at the root returns the same module.

| File | Purpose |
|------|---------|
| `model.py` | **Main entry points.** v2 (recommended): `build_model_acc`, `get_model_with_orbit_acc`, `model_deltaChi2_jackknife_acc`. v1 (analytic disc+bar only): `build_model`, `get_model_with_orbit`, `model_deltaChi2_jackknife` |
| `likelihood.py` | `make_mge_logL` (v2 worked example), `model_likelihood` (v1 MCMC log-likelihood), `calculate_delta_chi2` |
| `mge_model.py` | MGE density and the exact 1-D-quadrature MGE potential builder (`get_phi_m_exact`) |
| `deprojection.py` | MGE deprojection for a barred galaxy: triaxial bar axis ratios, inclination floor |
| `utils.py` | Data loader (`load_data_bootstrap`), parameter converters, rotation curves, rotation matrices |
| `potentials.py` | NFW halo + Miyamoto–Nagai disc potential/density |
| `dehnen_bar.py` | Dehnen & Aly (2023) T3/T4/V4 bar + bulge potential/density pairs |
| `jeans.py` | Jeans-equation initial-condition sampler |
| `integrates.py` | Adaptive leapfrog orbit integrator (vmapped, chunked) |
| `nnls.py` | ADMM non-negative least-squares solver (single + bootstrap) |
| `ghmoments.py` | Gauss–Hermite basis and `h → (V, σ)` conversion |
| `CylindricalSpline.py`, `CubicSpline.py` | Cylindrical-spline potential expansion for non-analytic densities |
| `constants.py` | Physical constants and lookup tables |
| `example/` | End-to-end notebooks, example data, a finished MCMC checkpoint, and the NGC 4371 acceptance test |
| `docs/LLM_GUIDE.md` | In-depth developer/agent guide (function signatures, workflows, pitfalls) |

---

## Installation

```bash
git clone https://github.com/Hanyuan0908/SchwarMax.git
cd SchwarMax

# The N-body snapshot (~126 MB) is stored with Git LFS.
git lfs install
git lfs pull
```

If you skip the LFS step, `example/Bar_model_TG21/model/t_t0_7` will be a small
text pointer and the ground-truth cells in the analysis notebook will fail.

### Dependencies

A GPU is strongly recommended for MCMC (each model evaluation is ~1 s on an A100
but ~60–100 s on CPU). Single-model evaluation and analysis are fine on CPU.

```bash
pip install "jax[cuda]" jaxopt numpy scipy matplotlib corner astropy pandas tqdm
pip install blackjax          # only needed to run an MCMC
pip install agama             # only needed for N-body ground-truth comparisons
```

The example MCMC notebook was validated with `jax==0.7.2 jaxlib==0.7.2`.

---

## Getting started

The `example/` folder is the canonical, end-to-end demonstration. Start here.

### 1. Run a model / an MCMC — [`example/example_schwarmax.ipynb`](example/example_schwarmax.ipynb)

A Colab-friendly notebook that:
- loads the mock IFU data via `load_data_bootstrap`,
- defines the `density_func` and `potential_func` closures,
- builds the SchwarMAX likelihood, and
- runs a BlackJAX adaptive random-walk Metropolis MCMC, checkpointing as it goes.

> The first cell assumes Google Colab (`from google.colab import drive` + pip
> installs). To run locally, replace it with `sys.path.insert(0, "..")` and set
> `path`/`filename` to point at `example/`.

### 2. Analyse a finished run — [`example/example_analysis.ipynb`](example/example_analysis.ipynb)

A four-part tutorial that works from the shipped `mcmc_checkpoint.pkl`:
1. **Corner plot** of the posterior against the ground truth.
2. **Data vs. best-fit model** maps (Σ, V, σ, h₃, h₄) using `build_model`.
3. **Rotation curve & enclosed-mass** recovery vs. the N-body truth.
4. **Orbital structure** — a circularity-vs-radius histogram from
   `get_model_with_orbit`.

This notebook runs locally out of the box (it adds the repo root to `sys.path`
automatically).

### 3. Model a real galaxy from an external potential — v2

`build_model_acc` is the recommended entry point. It takes four callables and never
branches on what kind of potential it holds, so the same code serves an MGE, a
CylindricalSpline, an analytic profile, or any sum of these:

```python
from model import build_model_acc
res = build_model_acc(density_func, potential_func, acceleration_func, potential_func_axi,
                      params_halo_pot, params_disk_rho, dict_data, num_Vbin, ...)
```

* `acceleration_func` is **required, with no fallback** — splines and MGEs supply their own
  analytic gradient, and the orbit integrator calls it ~1e9 times per model evaluation.
* `potential_func_axi` is the **m=0 (azimuthally averaged)** potential, used only by the Jeans
  velocity seeding, which assumes Φ = Φ(R, z). The integrator still receives the FULL barred
  potential.

`likelihood.make_mge_logL` is a complete worked example, and
[`example/test_acceptance_ngc4371.py`](example/test_acceptance_ngc4371.py) reproduces the
published NGC 4371 best fit with it to 3.5% on every channel.

### 4. Go deeper — [`docs/LLM_GUIDE.md`](docs/LLM_GUIDE.md)

A detailed reference covering every public function signature, the `dict_data`
schema, how to build your own forward model from the low-level pieces (custom
potentials, the integrator, the NNLS solver), and a list of real-world pitfalls
(unit and angle conventions, bootstrap-stacked outputs, jackknife masking, JIT
recompilation). Read this before writing new code against the package.

---

## Parameter convention

The public model has **12 free parameters**, sampled in this order:

| # | Parameter | Meaning | Unit |
|--:|-----------|---------|------|
| 0 | `logM_DM(<10kpc)` | enclosed dark-matter mass within 10 kpc | log₁₀ M☉ |
| 1 | `logM_disc` | stellar disc mass | log₁₀ M☉ |
| 2 | `logM_bar` | stellar bar mass (T3 = V4) | log₁₀ M☉ |
| 3 | `logc` | NFW halo concentration | log₁₀ |
| 4 | `logR_disc` | disc radial scale length | log₁₀ kpc |
| 5 | `logH_disc` | disc vertical scale height | log₁₀ kpc |
| 6 | `logL_bar` | bar half-length | log₁₀ kpc |
| 7 | `alpha` | Euler angle α (bar in-plane angle) | radians |
| 8 | `beta` | Euler angle β (inclination) | radians |
| 9 | `gamma` | Euler angle γ (position angle) | radians |
| 10 | `logΥ` | stellar mass-to-light ratio | log₁₀ M/L |
| 11 | `logΩ_p` | bar pattern speed | log₁₀ kpc/Gyr |

Angles are in **radians** inside the parameter vector but in **degrees** in the
baryon dictionary passed to `build_model` — the `unpack_params` helper in the
analysis notebook handles the conversion. See §4 and §14 of the LLM guide for the
full convention and the common footguns.

---

## Data availability

- `example/mock_Nbody_galaxy_beta65_gamma45_D50.pkl` — Voronoi-binned mock IFU
  data (Σ, V, σ, h₁–h₄ with errors), at α = 25°, β = 65°, γ = 45°, D = 50 Mpc.
- `example/mcmc_checkpoint.pkl` — a finished 12-D chain (1000 steps × 32 chains).
- `example/Bar_model_TG21/model/t_t0_7` — the source *N*-body snapshot
  (Tepper-Garcia et al. 2021 Milky-Way analogue; Git LFS) and its precomputed AGAMA
  CylSpline potential (`t_t0_7.ini`).

---

## Citation

If you use SchwarMAX in your work, please cite the accompanying paper:

```bibtex
@article{schwarmax2026,
  author  = {Zhang, HanYuan and Chemaly, David and Vasiliev, Eugene and
             Belokurov, Vasily and Evans, N. Wyn and Shen, Juntai},
  title   = {{SchwarMAX}: a GPU-friendly Schwarzschild orbit-superposition
             modelling framework},
  journal = {Monthly Notices of the Royal Astronomical Society},
  year    = {2026},
  note    = {submitted}
}
```

## License

Released under the [MIT License](LICENSE). Correspondence: HanYuan Zhang
(hz420@cam.ac.uk), David Chemaly (dc824@cam.ac.uk).
