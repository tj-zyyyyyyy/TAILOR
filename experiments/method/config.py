"""benchmark experiment configuration (shared knobs imported from lib.config).

The deliverable rows: baselines {lgbm, ridge, lineartree} + the 8 core-preserving correction
variants (CORRECTION_SPECIALISTS x MODES x SCOPES) + the ``gam`` row when a prior is supplied.
"""

from experiments.lib.config import (  # noqa: F401  (re-exported for method callers)
    CV_SPLITS,
    K_DEFAULT,
    LLM_MODEL,
    MIN_ROWS,
    Q_BORDER,
    Q_OOD,
    RANDOM_STATE,
    REPO_ROOT,
    SIDE_SIGN,
    SIDES_ALL,
    SIDES_CHOICES,
    SIDES_DEFAULT,
    SIDES_DEFAULT_NAME,
)

# GAM-prior JSON directories per suite: written by elicit_rules, read by run_benchmark (one source).
RULES_DIRS = {'uci': REPO_ROOT / 'results' / 'uci_rules',
              'kaggle': REPO_ROOT / 'results' / 'kaggle_rules'}

# One output root for the pipeline. Every benchmark run writes a table dir under runs/<name>/,
# including the canonical k=1 table the paper's main results come from; the floats built on top of
# those runs (tables, figures, Group B rows, prior variants) sit at the root beside them.
PAPER_OUT = REPO_ROOT / 'results' / 'paper'
RUNS_DIR = PAPER_OUT / 'runs'
# The run of record and the two routing-appendix runs. The gam-only ablation variants splice onto a
# copy of CANONICAL_RUN's table, so it is the one run everything else is read against.
CANONICAL_RUN = 'k1'
K3_RUN = 'k3'
K5_RUN = 'k5'

# The deliverable table and its lgbm consistency-twin columns: per-stratum counts pin the
# fold/strata identity, RMSEs pin the base-LGBM path.
TABLE_CSV = 'table_core_border_ood.csv'
LGBM_CHECK_COLS = ('n_core', 'n_border', 'n_ood', 'RMSE_core', 'RMSE_border', 'RMSE_ood')

BASELINES = ('lgbm', 'ridge', 'lineartree')
CORRECTION_SPECIALISTS = ('ridge', 'lineartree')
MODES = ('direct_y', 'residual')
SCOPES = ('core_border', 'border_only')

# Below this many train rows in the fit scope the corrector degrades to yhat = f_LGB. Guards
# border_only, where a discrete top feature can collapse the border band to (near-)empty.
MIN_SCOPE_FIT = 10

# --- LLM-elicited GAM prior -----------------------------------------------
GAM_W0 = 0.3                  # base synthetic-row weight; per-row w = GAM_W0 * spec.confidence
GAM_RHO = 1                   # single global shrinkage on beta1/beta2
# Seed-proportional depth multipliers lambda: a seed goes at oriented depth lambda * h_s, where its
# own frontier distance h_s = s * (tau_ood^s - z_seed) > 0. All quantities are retained-only.
GAM_DEPTH_MULTIPLIERS = (0.5, 1.0, 2.0, 3.0)
# Optional ablation override: set TAILOR_DEPTHS="0.5,1" to replace the depth-multiplier grid
# for a --gam-only splice run. Unset => the canonical grid above.
import os as _os  # noqa: E402

_depths_env = _os.environ.get('TAILOR_DEPTHS')
if _depths_env:
    GAM_DEPTH_MULTIPLIERS = tuple(float(x) for x in _depths_env.split(','))
GAM_MAX_SYNTH = 30000         # runtime cap on synthetic rows per fold
GAM_MODEL = LLM_MODEL         # documented default; the value used is MODEL_ID in .env

# --- Xtrapolation (Pfister & Buhlmann, to appear JMLR; arXiv:2402.09758) ------
# A routed row, not a registry row: it wraps the fold's own base LGBM and is deployed OOD-only, so
# RMSE_core == RMSE_border == LGBM by construction (same slot as the gam row). Values follow the
# authors' real-data script, experiments/prediction_intervals/abalone.py in the upstream repo.
XTRA_ORDERS = (1,)            # the code raises for order > 1 whenever p > 1, and median p = 5
                              # here, so a bounded linear continuation is all it can express
XTRA_MIN_SAMPLES_LEAF = 120   # median of the authors' per-dataset CV grid {180, 120, 60}
# Not a pure runtime knob: XTRA_EXTRA's alpha=0.0 makes the bounds the global min/max of the
# derivative estimates over the support rows, so capping the support also shifts the served value.
# A deterministic seeded subsample, same policy as SVR_MAX_TRAIN_ROWS / GP_MAX_TRAIN_ROWS.
XTRA_MAX_TRAIN_ROWS = 5_000
# Pure runtime knob: compute_anchor_weights builds one dense (n_eval x n_support) matrix, and
# batching x0 bounds it at batch x support while reusing one cached derivative fit.
XTRA_EVAL_BATCH = 2_000
_XTRA_RF = dict(seed=RANDOM_STATE, n_jobs=1, min_samples_leaf=XTRA_MIN_SAMPLES_LEAF)
XTRA_DERIV = dict(            # -> DerivativeConfig (derivative estimation)
    num_trees=50, num_rotate=0, no_locpol=True, criteria='PartialQuadratic',
    smoothed_predictions=False, pen=0.0, penalize_intercept=False, rf_pars=dict(_XTRA_RF),
)
XTRA_EXTRA = dict(            # -> ExtrapolationConfig (bound construction)
    nn=200, dist='rfnn', num_trees=50, alpha=0.0, beta=0.0,
    aggregation='intersection-corrected', rf_pars=dict(_XTRA_RF),
)
# Upstream passes no seed to adaXT; seeding BOTH rf_pars dicts is what makes this row reproducible.

ROUTED_ROWS = ('xtrapolation',)   # opt-in rows that need the fold + base model (not registry rows)
