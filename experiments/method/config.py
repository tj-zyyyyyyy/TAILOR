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

# --- Xtrapolation (Pfister & Bühlmann, arXiv:2402.09758) ----------------------
# A routed row because it uses the fold's fitted LightGBM as its nonparametric pilot. Unlike the
# earlier host wrapper, the published method is evaluated on every validation row and retains the
# complete outer-training support. Derivatives/Taylor directions use the benchmark's declared
# shifted coordinate (canonical k=1); every other encoded model feature may condition both forests
# but cannot become an extrapolation direction or distance. This is a fixed hybrid of two declared
# paper-era settings: the
# derivative settings are one exact cell from the biomass experiment (lambda=0, min leaf=10), and
# the 100-RF-neighbour reduction is the abalone speed-up. It is not tuned on this benchmark.
XTRA_ORDERS = (1,)            # bounded linear continuation along the declared routing coordinate
XTRA_MIN_SAMPLES_LEAF = 10    # published biomass grid cell ({40, 30, 20, 10}); fixed, not tuned
_XTRA_DERIV_RF = dict(
    seed=RANDOM_STATE, n_jobs=1, min_samples_leaf=XTRA_MIN_SAMPLES_LEAF)
_XTRA_ANCHOR_RF = dict(seed=RANDOM_STATE, n_jobs=1)  # authors do not share derivative leaf size
XTRA_DERIV = dict(            # -> DerivativeConfig (derivative estimation)
    num_trees=200, num_rotate=0, no_locpol=False, criteria='PartialQuadratic',
    smoothed_predictions=False, pen=0.0, penalize_intercept=True,
    rf_pars=dict(_XTRA_DERIV_RF),
)
XTRA_EXTRA = dict(            # -> ExtrapolationConfig (bound construction)
    nn=100, dist='rfnn', num_trees=200, alpha=0.0, beta=0.0,
    aggregation='intersection-corrected', rf_pars=dict(_XTRA_ANCHOR_RF),
)
# Upstream never passes a seed to adaXT; unseeded, two runs on identical input disagreed by up to
# 5.5% of the y-range. Seeding BOTH rf_pars dicts makes the row byte-reproducible.
# These batching constants bound temporary matrices only. Because lambda=0 makes RFLocPol's normal
# equations independent 3x3 blocks, changing them cannot change the fitted statistical estimator.
XTRA_TARGET_BATCH_SIZE = 256  # sparse RF supports replace the former target-by-training matrix
XTRA_DIRECTION_BATCH_SIZE = 400
XTRA_SUPPORT_BATCH_SIZE = 2_048

ROUTED_ROWS = ('xtrapolation',)   # opt-in rows that need the fold + base model (not registry rows)
