"""Shared configuration constants for the benchmark min-max benchmark."""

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
# Fixed, pre-registered. No per-dataset tuning: the ratio-to-LGBM denominator (LGBM) is itself
# untuned, so tuning only the challengers would bias every ratio against LGBM. EVERY row is
# UNCLIPPED: no method's predictions are projected onto the train-fold y-range, so all rows are
# compared under the same (empty) envelope.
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
PYGAM_LAM = 0.6                     # pygam default; gridsearch would be tuning => not used

# --- RERF (Zhang, Nettleton & Zhu, JSM 2017 / arXiv:1904.10416) — the 'rerf' row ---
# No author software was released. We therefore use the independent CRAN RegEnRF package as the
# black box, rather than maintaining a local reimplementation of its glmnet-plus-randomForest
# procedure. A single fixed setting is taken literally from that package's documented example:
# lambda=0.1 on the raw outer-training response, with the package/engine defaults and no tuning.
# RegEnRF/glmnet require p>1, so a p=1 fold is transported by adding one exact duplicate of its
# informative feature; a zero dummy would materially change randomForest's default feature draws.
# This is a reference-package benchmark instantiation—not author software or the paper's
# per-dataset tuned RERF—and that distinction is preserved in its label and run manifest.
RERF_LAMBDA = 0.1                 # RegEnRF 1.0.0 documented example on raw y; no tuning
RERF_N_ESTIMATORS = 500           # randomForest regression default, verified on the fitted object
RERF_MIN_SAMPLES_LEAF = 5         # randomForest regression nodesize default
RERF_REGENRF_VERSION = '1.0.0'    # exact top-level/reference releases are checked at fit + predict
RERF_GLMNET_VERSION = '5.0'
RERF_RANDOMFOREST_VERSION = '4.7-1.2'
# mtry = max(1, floor(p/3)), randomForest's regression default, is computed from the matrix handed
# to RegEnRF (two identical columns for the exceptional p=1 transport, otherwise the original p).

# Deterministic training-row caps for methods whose documented complexity makes full-data
# fitting infeasible on the largest datasets (fixed policy; seeded subsample, leak-free).
SVR_MAX_TRAIN_ROWS = 10_000
GP_MAX_TRAIN_ROWS = 1_000
POLY2_MAX_MATRIX_VALUES = 15_000_000  # cap rows so rows * expanded_features stays below this

# --- Offline LLM elicitation (shared by lib.col_types and method.elicit_rules) ---
LLM_MODEL = 'global.anthropic.claude-sonnet-4-6'  # Bedrock model id (doc/default); real value = MODEL_ID in .env

# --- benchmark min-max router defaults (k and quantiles fixed; no sweep) ----
K_DEFAULT = 1                       # number of top importance axes OR-ed into the holdout
Q_BORDER = 0.90                     # border threshold = RETAINED-fold quantile, frozen AFTER the
                                    # train-ood drop: tau_border = Q_BORDER(x_retained)
Q_OOD = 0.90                        # ood threshold = COMPLETE-train-fold quantile (top 10%)
MIN_ROWS = 30                       # skip a dataset with fewer usable rows

# --- Engression (Shen & Meinshausen, JRSS-B 2025) — the 'engression' row ---
# The paper reports a per-configuration grid over 3 architectures x 2 learning rates x 3 step
# counts and picks the CV-best; the protocol lock ships ONE point. Architecture is both the
# package default and a paper grid cell; lr and num_epochs come from the paper's grid, NOT from
# the package default lr=1e-4, which appears in no published source and is measurably underfit
# (in-core ratio 1.64 on kc_house, i.e. worse than LightGBM inside the training range).
ENGRESSION_PARAMS = dict(
    num_layer=2,          # package default and a paper grid cell (num_layer >= 4 shares weights
                          # across intermediate layers in this implementation — avoid)
    hidden_dim=100,       # package default; every paper setting except the (3,10) cell
    noise_dim=100,        # paper: "we typically set the noise dimension to dn = 100"
    add_bn=True,          # package default
    resblock=False,       # package default
    beta=1,               # package default (standard energy score)
    lr=1e-3,              # paper grid {1e-3, 1e-2}; also the R default. NOT the package's 1e-4.
    num_epochs=500,       # package default and the low end of the paper's {500, 1000, 3000}
    batch_size=None,      # -> full batch, which is what the paper and the R package do
    standardize=True,     # standardizes x AND y internally and un-transforms predictions, so a
                          # raw-scale target is handled without a TransformedTargetRegressor
    device='cpu',
    verbose=False,
)
ENGRESSION_SAMPLE_SIZE = 100   # predict('mean') is a Monte-Carlo average; 100 is the package
                               # default and leaves ~4% of sd(y) as MC noise. Raising it needs
                               # chunked prediction (the package materializes sample_size copies
                               # of the whole eval set at once).
ENGRESSION_TORCH_THREADS = 1   # measured: >1 buys ~2% and changes results at ~1e-5 relative
