"""Shared configuration constants for the min-max benchmark."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

RANDOM_STATE = 42

# --- CV / OOF sizes -------------------------------------------------------
CV_SPLITS = 5
INNER_OOF_SPLITS = 3          # inner CV for out-of-fold f_LGB predictions (residual targets)

# --- LightGBM base params f_LGB ------------------------------------------
LGBM_PARAMS = dict(
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=15,
    subsample=0.90,
    colsample_bytree=0.90,
    reg_alpha=0.0,
    reg_lambda=1.0,
    random_state=RANDOM_STATE,
    verbose=-1,
    n_jobs=1,
    force_col_wise=True,
)

# --- LightGBM linear-tree specialist (shallow, strong per-leaf ridge) -----
LINEAR_TREE_PARAMS = dict(
    LGBM_PARAMS,
    linear_tree=True,
    num_leaves=15,
    min_child_samples=30,
    linear_lambda=1.0,
)

# --- Ridge / specialist controls -----------------------------------------
RIDGE_ALPHA = 10.0

# --- Mixture / core-preservation -----------------------------------------
CORE_PRESERVE_ATOL = 1e-8           # tolerance for the yhat[core] == f_lgb[core] assertion

# --- Pure-fit baseline registry params (lib.baselines) --------------------
# Fixed and pre-registered: no per-dataset tuning for any row, and no row is clipped to the
# train-fold y-range.
XGB_PARAMS = dict(
    n_estimators=600,
    learning_rate=0.03,
    max_depth=6,
    subsample=0.90,
    colsample_bytree=0.90,
    reg_lambda=1.0,
    tree_method='hist',
    random_state=RANDOM_STATE,
    n_jobs=1,
)
CATBOOST_PARAMS = dict(
    iterations=600,
    learning_rate=0.03,
    depth=6,
    l2_leaf_reg=3.0,
    random_seed=RANDOM_STATE,
    thread_count=1,
    verbose=0,
    allow_writing_files=False,
)
LASSO_PARAMS = dict(alpha=0.01, max_iter=10_000)
ENET_PARAMS = dict(alpha=0.01, l1_ratio=0.5, max_iter=10_000)
POLY2_RIDGE_ALPHA = 10.0            # degree fixed at 2 (the 'poly2' row)
SVR_RBF_PARAMS = dict(kernel='rbf', C=10.0, epsilon=0.1, gamma='scale')
GP_PARAMS = dict(                   # C(constant) * RBF(length_scale) + WhiteKernel(noise)
    constant_value=1.0,
    length_scale=1.0,
    noise_level=1.0,
    n_restarts_optimizer=2,
)
QRF_PARAMS = dict(n_estimators=500, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=1)
MLP_PARAMS = dict(                  # target standardized internally (TransformedTargetRegressor)
    hidden_layer_sizes=(128, 64),
    max_iter=500,
    early_stopping=True,
    random_state=RANDOM_STATE,
)
PYGAM_LAM = 0.6                     # pygam default (a gridsearch would be per-dataset tuning)

# --- RERF (Zhang, Nettleton & Zhu, JSM 2017 / arXiv:1904.10416) — the 'rerf' row ---
# The paper CV-selects lambda; one fixed point ships instead, defined on a fit-scope-STANDARDIZED
# y because that is the scale glmnet (the paper's own Lasso) defines lambda on.
RERF_LASSO_ALPHA = 0.05        # host choice inside the paper's grid [1e-3, 1e2]
RERF_LASSO_MAX_ITER = 10_000   # matches LASSO_PARAMS / ENET_PARAMS
RERF_N_ESTIMATORS = 500        # the paper omits ntree; R randomForest's regression default
RERF_MIN_SAMPLES_LEAF = 5      # the paper's "nodesize" default
# mtry = max(1, p // 3) (the paper's max{1, floor(p/3)}) needs p, so it is computed at fit time.

# Deterministic seeded row caps for methods whose complexity makes full-data fitting infeasible.
SVR_MAX_TRAIN_ROWS = 10_000
GP_MAX_TRAIN_ROWS = 1_000
POLY2_MAX_MATRIX_VALUES = 15_000_000  # cap rows so rows * expanded_features stays below this

# --- Offline LLM elicitation (shared by lib.col_types and method.elicit_rules) ---
# Documented default Bedrock model id; the value actually used is MODEL_ID in .env.
LLM_MODEL = 'global.anthropic.claude-sonnet-4-6'

# --- benchmark min-max router defaults (k, sides and quantiles fixed; no sweep) ----
K_DEFAULT = 1                       # number of top importance axes OR-ed into the holdout
# Both levels are stated as UPPER-side levels; the lower side uses 1 - q
# (minmax_router.side_quantile_level), so each active side holds out its own outer 10% of the axis.
Q_BORDER = 0.90                     # tau_border^s = Q_{level(Q_BORDER, s)}(x_retained), the
                                    # retained-fold quantile frozen AFTER the train-ood drop
Q_OOD = 0.90                        # tau_ood^s = Q_{level(Q_OOD, s)}(x_full), on the complete
                                    # train fold
MIN_ROWS = 30                       # skip a dataset with fewer usable rows

# A route is a (feature, side) pair: 'upper' holds out x >= tau, 'lower' holds out x <= tau.
# SIDES_ALL is both the side vocabulary and the canonical route order (the draft's s in {-1, +1}).
# Order is fixed here rather than at call sites because threshold freezing, band seeding and
# synthetic generation must all walk the routes in the same sequence.
SIDES_ALL = ('lower', 'upper')
SIDES_DEFAULT = SIDES_ALL           # protocol default: both ends of every routing axis
SIDE_SIGN = {'lower': -1, 'upper': +1}   # the draft's s, used only to orient the depth coordinate
                                         # u = s * (x - tau^s); nothing downstream re-applies it
# CLI vocabulary for the sides knob, shared by every runner that exposes it.
SIDES_CHOICES = {'upper': ('upper',), 'lower': ('lower',), 'both': SIDES_ALL}
# Derived so SIDES_DEFAULT stays the only place the default is spelled.
SIDES_DEFAULT_NAME = next(n for n, v in SIDES_CHOICES.items() if v == tuple(SIDES_DEFAULT))

# --- Engression (Shen & Meinshausen, JRSS-B 2025) — the 'engression' row ---
# One fixed point out of the paper's CV grid; provenance for each value is noted below.
ENGRESSION_PARAMS = dict(
    num_layer=2,          # package default and a paper grid cell (num_layer >= 4 shares weights
                          # across intermediate layers in this implementation)
    hidden_dim=100,       # package default; every paper setting except the (3,10) cell
    noise_dim=100,        # paper: "we typically set the noise dimension to dn = 100"
    add_bn=True,          # package default
    resblock=False,       # package default
    beta=1,               # package default (standard energy score)
    lr=1e-3,              # paper grid {1e-3, 1e-2}; also the R default
    num_epochs=500,       # package default and the low end of the paper's {500, 1000, 3000}
    batch_size=None,      # -> full batch, as in the paper and the R package
    standardize=True,     # standardizes x AND y internally and un-transforms predictions, so a
                          # raw-scale target needs no TransformedTargetRegressor
    device='cpu',
    verbose=False,
)
ENGRESSION_SAMPLE_SIZE = 100   # package default for the predict('mean') Monte-Carlo average;
                               # raising it needs chunked prediction, since the package
                               # materializes sample_size copies of the whole eval set at once
ENGRESSION_TORCH_THREADS = 1   # pinned for run-to-run reproducibility
