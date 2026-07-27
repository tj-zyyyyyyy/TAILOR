"""benchmark experiment configuration (shared knobs imported from lib.config).

The deliverable rows: baselines {lgbm, ridge, lineartree} + the 8 core-preserving correction
variants (CORRECTION_SPECIALISTS x MODES x SCOPES) + the ``gam`` row when a prior is supplied.
"""

from pathlib import Path

from experiments.lib.config import (  # noqa: F401  (re-exported for method callers)
    CV_SPLITS,
    K_DEFAULT,
    LLM_MODEL,
    MIN_ROWS,
    Q_BORDER,
    Q_OOD,
    RANDOM_STATE,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
# GAM-prior JSON directories per suite: written by elicit_rules, read by run_benchmark (one source).
RULES_DIRS = {'uci': REPO_ROOT / 'results' / 'uci_rules',
              'kaggle': REPO_ROOT / 'results' / 'kaggle_rules'}

BASELINES = ('lgbm', 'ridge', 'lineartree')
CORRECTION_SPECIALISTS = ('ridge', 'lineartree')
MODES = ('direct_y', 'residual')
SCOPES = ('core_border', 'border_only')

# Below this many train rows in the fit scope, the corrector degrades to no-correction (yhat = f_LGB).
# Guards the border_only scope when a discrete top feature collapses the border band to (near-)empty.
MIN_SCOPE_FIT = 10

# --- LLM-elicited GAM prior -----------------------------------------------
GAM_W0 = 0.3                  # base synthetic-row weight; per-row w = GAM_W0 * spec.confidence
GAM_RHO = 1                   # single global shrinkage on beta1/beta2
GAM_DEPTH_MULTIPLIERS = (0.5, 1.0, 2.0, 3.0)  # seed-proportional depth multipliers lambda:
                              # each seed is placed at tau_ood + lambda * h_s with h_s = tau_ood -
                              # z_seed its own frontier distance, so the synthetic cloud mirrors the
                              # border band's density decay (all quantities retained-only)
# Optional ablation override: set TAILOR_DEPTHS="0.5,1" to replace the depth-multiplier grid
# for a --gam-only splice run. Unset => the canonical grid above.
import os as _os  # noqa: E402

_depths_env = _os.environ.get('TAILOR_DEPTHS')
if _depths_env:
    GAM_DEPTH_MULTIPLIERS = tuple(float(x) for x in _depths_env.split(','))
GAM_MAX_SYNTH = 30000         # runtime cap on synthetic rows per fold
GAM_MODEL = LLM_MODEL         # Bedrock model id (doc/default); real value = MODEL_ID in .env
GAM_PROMPT_VERSION = 'v3'     # version-pinned prompt (data-independence; no per-dataset prompt sweeping)

# --- Xtrapolation (Pfister & Buhlmann, to appear JMLR; arXiv:2402.09758) ------
# A routed row, not a registry row: it wraps the fold's own base LGBM and is deployed OOD-only,
# so RMSE_core == RMSE_border == LGBM by construction (same slot as the gam row). Values follow
# the authors' only current real-data script (experiments/prediction_intervals/abalone.py in the
# upstream repo); the upstream README targets a stale API and is not a precedent.
XTRA_ORDERS = (1,)            # order-1 only: the code raises for order > 1 whenever p > 1, so on
                              # this suite (median p = 5) a bounded linear continuation is all the
                              # method can express
XTRA_MIN_SAMPLES_LEAF = 120   # HOST CHOICE, and the one parameter the authors cross-validate
                              # ({180, 120, 60} per dataset by inner CV). The protocol lock forbids
                              # per-dataset tuning, so the pin follows the same rule already used
                              # elsewhere in this work: the median of the source paper's own grid,
                              # NOT the value that reads best or worst on this suite. This measurably
                              # moves the served value (a five-dataset probe swept all three grid
                              # points: airfoil alone moves from ood ratio 1.6635 at 60 to 0.9669 at
                              # 120, a 66%-loss-to-7%-win flip), so pinning the median rather than an
                              # endpoint is what keeps the choice defensible in a comparison whose
                              # conclusion is that this rival loses. It is also not a case of
                              # defaulting to safety: adaXT's own default of min_samples_leaf=1
                              # produces runaway midpoints (2100x the training y-range on a synthetic
                              # probe), so the under-regularized end of the grid is not a safe
                              # fallback either.
XTRA_MAX_TRAIN_ROWS = 5_000   # NOT a pure runtime knob. XTRA_EXTRA's alpha=0.0 makes the bounds the
                              # GLOBAL min/max of the derivative estimates over the support rows, and
                              # the served midpoint is f(anchor) + ((min+max)/2)*distance, a
                              # mid-range, the most subsample-sensitive location statistic available.
                              # Shrinking the support to this cap shrinks both derivative extremes and
                              # SHIFTS the published value (not just the runtime) on any dataset large
                              # enough to trigger it: retained train is roughly 0.81*n, so the cap
                              # binds around n > 6.2k. The value stays fixed and pre-registered (same
                              # policy as SVR/GP: a deterministic seeded row-cap subsample; cost is
                              # linear in the retained row count through a per-anchor quantile).
_XTRA_RF = dict(seed=RANDOM_STATE, n_jobs=1, min_samples_leaf=XTRA_MIN_SAMPLES_LEAF)
XTRA_DERIV = dict(            # -> DerivativeConfig (derivative estimation)
    num_trees=50, num_rotate=0, no_locpol=True, criteria='PartialQuadratic',
    smoothed_predictions=False, pen=0.0, penalize_intercept=False, rf_pars=dict(_XTRA_RF),
)
XTRA_EXTRA = dict(            # -> ExtrapolationConfig (bound construction)
    nn=200, dist='rfnn', num_trees=50, alpha=0.0, beta=0.0,
    aggregation='intersection-corrected', rf_pars=dict(_XTRA_RF),
)
# Upstream never passes a seed to adaXT; unseeded, two runs on identical input disagreed by up to
# 5.5% of the y-range. Seeding BOTH rf_pars dicts makes the row byte-reproducible.

ROUTED_ROWS = ('xtrapolation',)   # opt-in rows that need the fold + base model (not registry rows)
