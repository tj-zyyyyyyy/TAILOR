# Vendored: Xtrapolation

- **Upstream:** https://github.com/NiklasPfister/ExtrapolationAware-Inference
- **Engine commit SHA:** `e02601db4bdec32449948ae0049cce44c498b56a`
  (cloned 2026-07-26, `--depth 1`)
- **Paper-era configuration commit SHA:** `3f70e0df2a9836cec45b2e00d30409919574ba54`
  (2024-03-16)
- **Licence:** MIT (Niklas Pfister and Peter Bühlmann, 2024) — see `LICENSE` in this directory,
  copied unmodified from the upstream repo root.
- **Files initially copied** (from the upstream `xtrapolation/` package directory):
  - `xtrapolation/xtrapolation.py` -> `xtrapolation.py`
  - `xtrapolation/helpers.py` -> `helpers.py`
- **Paper:** Pfister & Bühlmann, "Extrapolation-Aware Nonparametric Statistical Inference",
  arXiv:2402.09758.

## Documented host edits

`helpers.py` had a module-level `import jax` (used only by the automatic-differentiation
helpers `Dv` and `DDv`). That import is made lazy: the module-level `import jax` line is
deleted, and `import jax` is added at the top of `Dv` and `DDv` instead. `Dv` is reached only
from `Xtrapolation.fit_derivatives_oracle` (in turn only from `prediction_bounds_oracle`); `DDv`
is defined but never called anywhere in either vendored file. Neither oracle method is called by
this project's corrector (`experiments/method/xtrapolation_corrector.py` calls
`prediction_bounds_order1_streamed`, not `prediction_bounds_oracle`), so the lazy import means
`jax` (not a project dependency; not in `requirements.txt`) is never imported at all in normal
use.

Before:
```python
import jax
import numpy as np
...

def Dv(f, v: np.ndarray):
    ...
    def f_along_v(t: float, x: np.ndarray) -> float:
        return f((x + t * v).reshape(1, -1)).reshape(())

    grad_f = jax.grad(f_along_v)
    ...

def DDv(f, v: np.ndarray):
    ...
    def Dv_along_v(t: float, x: np.ndarray) -> float:
        return Dv(f, v)((x + t * v).reshape(1, -1)).reshape(())

    grad_Dv = jax.grad(Dv_along_v)
    ...
```

After:
```python
import numpy as np
...

def Dv(f, v: np.ndarray):
    import jax

    def f_along_v(t: float, x: np.ndarray) -> float:
        return f((x + t * v).reshape(1, -1)).reshape(())

    grad_f = jax.grad(f_along_v)
    ...

def DDv(f, v: np.ndarray):
    import jax

    def Dv_along_v(t: float, x: np.ndarray) -> float:
        return Dv(f, v)((x + t * v).reshape(1, -1)).reshape(())

    grad_Dv = jax.grad(Dv_along_v)
    ...
```

For the publication-sized benchmark, the following estimator-preserving specialization was also
added:

- `fit_rf_weight_forest` separates fitting an adaXT forest from extracting its weights.
- `fit_order1_locpol_streamed` reads adaXT's per-tree leaf hashes and accumulates the seven raw
  sufficient statistics needed by each local quadratic (`x^0,...,x^4` and
  `f*x^0,...,f*x^2`). It then translates them to anchor-centered moments and solves the
  corresponding independent 3-by-3 systems. This removes the former
  `batch_size * n_train` weight matrices as well as the impossible full `n_train^2` matrix.
- `Xtrapolation.prediction_bounds_order1_streamed` accumulates each target's positive forest
  weights sparsely from its tree-leaf memberships, applies the authors' exact `rfnn`
  positive-count/top-neighbour rule, and batches the matrix products used to find
  directional-derivative extrema. Honest-sample bootstrap duplicates retain their repeated weight.
  The sparse path reproduces the current upstream engine's full-row `np.argsort` behavior exactly:
  it works from positive support when the cutoff is unique, and only when a tie straddles the cutoff
  materializes one length-`n_train` row to preserve NumPy's default-quicksort choice. It never forms
  a target-by-training matrix.

This specialization deliberately accepts only the locked paper-era case: order 1,
`no_locpol=False`, no rotations, unsmoothed pilot values, penalty `lambda=0`, `alpha=0`, `rfnn`
anchors, and intersection with crossing correction. With `lambda=0`, equation (18) in the paper has
no cross-anchor penalty and the global normal-equation matrix is block diagonal; each 3-by-3 solve
is therefore the same RFLocPol estimator, not an approximation. With `alpha=0`, the derivative
quantiles are exact minima and maxima, so support/direction batching only changes temporary storage.
The same forest object is fitted once per derivative coordinate (and once for anchor proximity), and
every support row, feature, and target remains in the calculation. Small-data tests compare the raw
leaf moments and sparse anchor weights directly with adaXT's dense `predict_weights`, including
duplicated honest-sample indices and tied top-neighbour cutoffs, then compare both derivatives and
final bounds with the unbatched **current-engine** path.

The paper's unpenalized local quadratic is a weighted least-squares argmin. Upstream solves its
3-by-3 normal equations directly, which is undefined when a local coordinate has fewer than three
independent polynomial values. The streamed path retains that direct solve for every full-rank
block. For a rank-deficient block it completes the non-unique definition with the canonical
Moore-Penrose minimum-norm minimizer, using the deterministic square-3x3 tolerance
`3 * eps(float64) * sigma_max`. This is not an approximate fit or regularization: it selects one
member of the same least-squares argmin. `Xtrapolation.locpol_diagnostics_` exposes total blocks,
fallback count, rank counts, tolerance, and solver; the clean Group-C runner records those values
for every outer fold in the model/dataset checkpoint provenance.

## Packaging note (not a source edit)

`xtrapolation.py` self-imports as `from xtrapolation.helpers import (...)`, which assumes
`xtrapolation` resolves as a top-level package (true in the upstream repo layout, where
`xtrapolation/` sits at the repo root; not true once vendored under `third_party/`). Rather than
touch the vendored file a second time, `third_party/xtrapolation/__init__.py` aliases this
package under the top-level name `xtrapolation` in `sys.modules` before importing the
`xtrapolation` submodule, so upstream's own self-import resolves to these same files with zero
further content changes. See the comment in `__init__.py`.

## Fixed paper-era configuration

The January-2026 upstream rewrite defaults to a direct gradient-forest derivative
(`no_locpol=True`). That is not the RFLocPol procedure published in the 2024 paper. This benchmark
therefore uses the paper and its contemporaneous author code (upstream commit
`3f70e0df2a9836cec45b2e00d30409919574ba54`, 2024-03-16)
to lock one configuration, and runs that configuration on the pinned January-2026 author engine:

- order 1, RFLocPol with quadratic-in-direction forest splitting, 200 trees, no rotation, and
  unsmoothed pilot values;
- `lambda=0`, `min_samples_leaf=10`, and penalized-intercept flag enabled: an exact cell in the
  paper's biomass real-data grid (`lambda` is fixed at zero there and leaf size is selected from
  `{40, 30, 20, 10}`);
- derivatives/Taylor directions on the benchmark's declared shifted coordinate (canonical `k=1`)
  and all retained support rows; all finalized continuous features remain conditioning variables
  in both the derivative and anchor forests through the official `no_xtra_features` mechanism;
- `alpha=0`, 100 non-zero RF-nearest anchors, and a 200-tree proximity forest: the published
  abalone computational speed-up;
- maximum-lower/minimum-upper intersection and crossing-to-average correction;
- the lower/upper midpoint as the point prediction, as motivated by Proposition 1. This is a
  deliberate point-estimate choice: the 2024 code's third return channel is instead a
  forest-weighted median-derivative continuation and is not the lower/upper midpoint.

The leaf/penalty and anchor choices come from two published real-data settings, so this is described
as a fixed **hybrid of two paper-era real-data settings**, rather than a reproduction of either
individual experiment. It is applied unchanged to all datasets, with no validation-response
tuning.

This is also not a byte-for-byte execution of the 2024 engine. Commit `3f70e0d` pinned
`adaXT==1.0.0` and constructed individual honest trees with its then-current
`DecisionTree(Regression, Linear_regression)` API. The 2026 author engine uses
`RandomForest("Gradient", sampling="honest_tree", PartialQuadratic)` under `adaXT==1.5.1`, whose
sampling and forest normalization differ. The released row is therefore labelled as the
paper-era RFLocPol **configuration on the current pinned author engine**, not as a reproduction
of the historical experiment or its historical weights.

## Host restrictions removed and benchmark axis aligned

An earlier wrapper capped the retained support at 5,000 rows and substituted plain LightGBM outside
the OOD stratum; both restrictions are removed. The clean Group-C wrapper uses all retained
outer-training rows and Xtrapolation's order-1 midpoint on every validation row. It extrapolates
only along `fold.feats`, because this benchmark generates distribution shift only on that declared
axis. This uses the authors' `no_xtra_features` interface: excluded Taylor coordinates are still
present in the full feature matrices used to condition both forests. The target-specific `rfnn`
anchor reduction remains and never subsamples derivative-estimation support. Consequently this is
a benchmark-axis-aligned use of the published method, not a claim about generic simultaneous
extrapolation in every covariate.

## Versions exercised (reproducibility)

Every stochastic forest decision in this row (the `honest_tree` sampling, the
`PartialQuadratic`/`SquaredError` splits, the leaf geometry, the RNG draws) belongs to the pinned
`adaXT` engine, not to this project's benchmark code. The numbers reported for this row were
produced with:

- `adaXT==1.5.1` (prebuilt wheel `adaxt-1.5.1-cp313-cp313-macosx_11_0_arm64.whl`, no compilation)
- `numpy==2.4.6`
- Python 3.13.2 (macOS arm64)

`adaXT` is pinned in `requirements.txt` (unlike `pydantic`, which only supplies config objects and
carries no numerical behavior). This repo has already been burned once by an unpinned dependency
that affects results: stored `xgboost`/`quantile_forest` rows drifted by up to ~12% on one cell
across library versions. Re-running this row against a different `adaXT` version should be
expected to change the published numbers and is not a like-for-like comparison unless the version
above is matched.
