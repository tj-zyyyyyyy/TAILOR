"""Shared constants for the paper pipeline (all of it reads and writes under results/paper/)."""

from experiments.method.config import (  # noqa: F401  (re-exported for paper callers)
    CANONICAL_RUN,
    K3_RUN,
    K5_RUN,
    LGBM_CHECK_COLS,
    PAPER_OUT,
    REPO_ROOT,
    RUNS_DIR,
    TABLE_CSV,
)

INSTR_JSONL = PAPER_OUT / 'instr_canonical.jsonl'
# The three benchmark runs the deliverables read: the canonical k=1 table and the two routing
# appendix tables. Each is a run dir written by run_benchmark, so they are read the same way the
# ablation variants are, with no separately located table to keep in step.
RUN_K1 = RUNS_DIR / CANONICAL_RUN / TABLE_CSV
RUN_K3 = RUNS_DIR / K3_RUN / TABLE_CSV
RUN_K5 = RUNS_DIR / K5_RUN / TABLE_CSV

# Group B replacement specialists (additive-spline row left blank in the paper).
GROUPB_SPECIALISTS = ('ridge', 'lineartree', 'poly2', 'mlp')

# Statistics spec: paired dataset bootstrap with a fixed seed.
BOOT_SEED = 20260722
BOOT_B = 10000
TIE_TOL_LOG = 1e-4

# Table 4 model rows: (paper label, stored/emitted model name, group).
# Group X = models designed for beyond-range behavior. Engression and rerf are standalone rows
# (every stratum, like group A); xtrapolation is routed OOD-only (core == border == LightGBM,
# like group B).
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
    ('Engression', 'engression', 'X'),
    ('RERF', 'rerf', 'X'),
    ('Xtrapolation', 'xtrapolation', 'X'),
    ('TAILOR (ours)', 'gam', 'C'),
)
