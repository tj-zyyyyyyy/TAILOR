# Vendored: Xtrapolation

- **Upstream:** https://github.com/NiklasPfister/ExtrapolationAware-Inference
- **Commit SHA:** `e02601db4bdec32449948ae0049cce44c498b56a` (cloned 2026-07-26, `--depth 1`)
- **Licence:** MIT (Niklas Pfister and Peter Bühlmann, 2024) — see `LICENSE` in this directory,
  copied unmodified from the upstream repo root.
- **Files copied verbatim** (from the upstream `xtrapolation/` package directory):
  - `xtrapolation/xtrapolation.py` -> `xtrapolation.py`
  - `xtrapolation/helpers.py` -> `helpers.py`
- **Paper:** Pfister & Bühlmann, "Extrapolation-Aware Nonparametric Statistical Inference",
  to appear JMLR; arXiv:2402.09758.

## The one documented edit

`helpers.py` had a module-level `import jax` (used only by the automatic-differentiation
helpers `Dv` and `DDv`). That import is made lazy: the module-level `import jax` line is
deleted, and `import jax` is added at the top of `Dv` and `DDv` instead. `Dv` is reached only
from `Xtrapolation.fit_derivatives_oracle` (in turn only from `prediction_bounds_oracle`); `DDv`
is defined but never called anywhere in either vendored file. Neither oracle method is called by
this project's corrector (`experiments/method/xtrapolation_corrector.py` calls
`prediction_bounds`, not `prediction_bounds_oracle`), so the lazy import means `jax` (not a
project dependency; not in `requirements.txt`) is never imported at all in normal use.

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

No other line in either file was changed.

## Packaging note (not a source edit)

`xtrapolation.py` self-imports as `from xtrapolation.helpers import (...)`, which assumes
`xtrapolation` resolves as a top-level package (true in the upstream repo layout, where
`xtrapolation/` sits at the repo root; not true once vendored under `third_party/`). Rather than
touch the vendored file a second time, `third_party/xtrapolation/__init__.py` aliases this
package under the top-level name `xtrapolation` in `sys.modules` before importing the
`xtrapolation` submodule, so upstream's own self-import resolves to these same files with zero
further content changes. See the comment in `__init__.py`.

## Configuration precedent

The upstream repo currently has two API generations under `experiments/`:

- **Stale API** (targets an older signature that no longer matches the vendored code):
  `README.md`'s own usage snippet and `experiments/simulation_experiment/simulation_experiment.py`
  pass `deriv_params`/`extra_params` and an `aggregation='optimal-average'` value that does not
  exist in the current `ExtrapolationConfig.aggregation` `Literal`. These are NOT a usable
  configuration precedent.
- **Current API** (matches the vendored `DerivativeConfig`/`ExtrapolationConfig` field names and
  the current `Xtrapolation(orders=..., deriv_config=..., extra_config=...)` signature):
  `experiments/prediction_intervals/abalone.py` is the only script in the repo that matches. Its
  parameters are the configuration precedent used for `XTRA_DERIV`/`XTRA_EXTRA` in
  `experiments/method/config.py` (`num_trees=50`, `nn=200`, `dist='rfnn'`,
  `aggregation='intersection-corrected'`, `alpha=0.0`, `no_locpol=True`, and the
  `min_samples_leaf in {180, 120, 60}` inner-CV grid, from which this project pins the median
  value `120` as a fixed constant, per the no-sweep protocol).

## The row cap (`XTRA_MAX_TRAIN_ROWS`) shifts the served value, not just the runtime

`XTRA_EXTRA`'s `alpha=0.0` (`ExtrapolationConfig.alpha`) sets the quantile levels to `[0, 1]`
(`xtrapolation.py::prediction_bounds`: `quantile_levels = np.array([alpha, 1 - alpha])`), so the
lower/upper bounds are the **global min and max** of the directional-derivative estimates over the
support rows, and the served midpoint is `f(anchor) + ((min + max) / 2) * distance`, i.e. a
mid-range. The mid-range is the most subsample-sensitive location statistic available (unlike a
mean or median, a single extreme support row can move it). Capping the support to
`XTRA_MAX_TRAIN_ROWS = 5_000` rows therefore shrinks both derivative extremes and **moves the
published midpoint**, not merely the wall-clock cost, on any dataset large enough to trigger the
cap (retained train is roughly `0.81 * n` after the routing-OOD drop, so the cap binds around
`n > 6.2k`). The cap value is fixed and pre-registered, like every other hyperparameter here; the
same point is recorded in the `XTRA_MAX_TRAIN_ROWS` comment in `experiments/method/config.py`.

## Versions exercised (reproducibility)

Every stochastic and structural decision in this row (the `honest_tree` sampling, the
`PartialQuadratic`/`SquaredError` splits, the leaf geometry, the RNG draws) belongs to `adaXT`, not
to this project's code. The numbers reported for this row were produced with:

- `adaXT==1.5.1` (prebuilt wheel `adaxt-1.5.1-cp313-cp313-macosx_11_0_arm64.whl`, no compilation)
- `numpy==2.4.6`
- Python 3.13.2 (macOS arm64)

`adaXT` is pinned in `requirements.txt` (unlike `pydantic`, which only supplies config objects and
carries no numerical behavior). This repo has already been burned once by an unpinned dependency
that affects results: stored `xgboost`/`quantile_forest` rows drifted by up to ~12% on one cell
across library versions. Re-running this row against a different `adaXT` version should be
expected to change the published numbers and is not a like-for-like comparison unless the version
above is matched.
