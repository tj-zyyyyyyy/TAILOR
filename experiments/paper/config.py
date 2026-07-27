"""Shared constants for the paper-deliverables pipeline (results/paper/ only)."""

from experiments.method.config import REPO_ROOT

PAPER_OUT = REPO_ROOT / 'results' / 'paper'
RUNS_DIR = PAPER_OUT / 'runs'
STORED_ALL_DIR = REPO_ROOT / 'results' / 'benchmark_all'
STORED_ALL = STORED_ALL_DIR / 'table_core_border_ood.csv'
STORED_K3 = REPO_ROOT / 'results' / 'benchmark_all_k3' / 'table_core_border_ood.csv'

# Group C is regenerated independently and fail-closed. The mixed legacy benchmark table is never
# an authority for these rows after this runner exists.
GROUPC_MODELS = ('engression', 'rerf', 'xtrapolation')
GROUPC_CSV = PAPER_OUT / 'groupc_rows.csv'
GROUPC_MEAN_CSV = PAPER_OUT / 'groupc_rows_mean.csv'
GROUPC_SUMMARY_CSV = PAPER_OUT / 'groupc_summary.csv'
GROUPC_MANIFEST = PAPER_OUT / 'groupc_manifest.json'
GROUPC_PROVENANCE = PAPER_OUT / 'groupc_fit_provenance.jsonl'

# Group B replacement specialists (additive-spline row left blank in the paper).
GROUPB_SPECIALISTS = ('ridge', 'lineartree', 'poly2', 'mlp')

# Mirrors run_benchmark._splice_rows' staleness guard columns.
LGBM_CHECK_COLS = ('n_core', 'n_border', 'n_ood', 'RMSE_core', 'RMSE_border', 'RMSE_ood')

# Statistics spec: paired dataset bootstrap with a fixed seed.
BOOT_SEED = 20260722
BOOT_B = 10000
TIE_TOL_LOG = 1e-4

# Table 4 model rows: (paper label, stored/emitted model name, group).
# Internal group code X = the paper's comparison block of methods designed for extrapolation.
# All three now serve every stratum as their published/fixed black box predicts. Xtrapolation is
# still a routed implementation internally only because it consumes the fold's LightGBM pilot.
TABLE4_ROWS = (
    ('LightGBM (reference)', 'lgbm', 'A'),
    ('Ridge', 'ridge', 'A'),
    ('Polynomial ridge', 'poly2', 'A'),
    ('Linear-leaf ensemble', 'lineartree', 'A'),
    ('XGBoost', 'xgboost', 'A'),
    ('CatBoost', 'catboost', 'A'),
    ('Gaussian process (RBF)', 'gp_rbf', 'A'),
    ('MLP', 'mlp', 'A'),
    ('Ridge (border fit)', 'ood_repl_ridge_dy_border', 'B'),
    ('Linear tree (border fit)', 'ood_repl_lineartree_dy_border', 'B'),
    ('Polynomial (border fit)', 'ood_repl_poly2_dy_border', 'B'),
    ('MLP (border fit)', 'ood_repl_mlp_dy_border', 'B'),
    ('Ridge (residual)', 'ood_repl_ridge_res_global', 'B'),
    ('Linear tree (residual)', 'ood_repl_lineartree_res_global', 'B'),
    ('Polynomial (residual)', 'ood_repl_poly2_res_global', 'B'),
    ('MLP (residual)', 'ood_repl_mlp_res_global', 'B'),
    ('Ridge (residual, border)', 'ood_repl_ridge_res_border', 'B'),
    ('Linear tree (residual, border)', 'ood_repl_lineartree_res_border', 'B'),
    ('Polynomial (residual, border)', 'ood_repl_poly2_res_border', 'B'),
    ('MLP (residual, border)', 'ood_repl_mlp_res_border', 'B'),
    ('Engression (fixed published config.)', 'engression', 'X'),
    ('RegEnRF 1.0.0 (independent; fixed $\\lambda=0.1$)', 'rerf', 'X'),
    ('Xtrapolation (LightGBM pilot)', 'xtrapolation', 'X'),
    ('TAILOR (ours)', 'gam', 'C'),
)
