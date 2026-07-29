"""Table-1 (subset) builder: per-model stratified RMSE and ratio-to-LightGBM.

Strata: core / border (in-sample CV) and ood (held-out beyond-range). ``overall`` pools all three
sets of squared errors before the sqrt, so it includes the OOD tail. Ratios are nan when the LGBM
denominator is 0 or non-finite.

The headline aggregate is ``summary_over_datasets`` (median ratio-to-LGBM, win/tie/loss, Wilcoxon
signed-rank), because RMSE means across heterogeneous scales are scale-dominated.
``mean_over_datasets`` is a secondary view.
"""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments.lib.evaluation.metrics import rmse_from_pooled_sq

STRATA = ('core', 'border', 'ood')
_COLS = STRATA + ('overall',)
_RATIO_TIE_TOL = 1e-3   # |ratio - 1| within this counts as a tie (not a win/loss)


def safe_ratio(num, den):
    if den is None or not np.isfinite(den) or den == 0:
        return float('nan')
    if num is None or not np.isfinite(num):
        return float('nan')
    return float(num / den)


def _pool(d, keys):
    arrs = [np.asarray(d[k], dtype=float).ravel() for k in keys]
    arrs = [a for a in arrs if a.size]
    return np.concatenate(arrs) if arrs else np.array([])


def build_table1_subset(pooled, *, dataset_key, dataset_label):
    """One row per model from pooled squared errors.

    ``pooled``: {model: {'core':arr, 'border':arr, 'ood':arr}} concatenated over folds.
    """
    rmse, n = {}, {}
    for model, d in pooled.items():
        overall = _pool(d, STRATA)
        rmse[model] = {st: rmse_from_pooled_sq(d[st]) for st in STRATA}
        rmse[model]['overall'] = rmse_from_pooled_sq(overall)
        n[model] = {st: int(np.asarray(d[st]).size) for st in STRATA}
        n[model]['overall'] = int(overall.size)

    lgb = rmse.get('lgbm', {})
    rows = []
    for model, r in rmse.items():
        row = {'dataset_key': dataset_key, 'dataset': dataset_label, 'model': model}
        for st in _COLS:
            row[f'n_{st}'] = n[model][st]
        for st in _COLS:
            row[f'RMSE_{st}'] = r[st]
        for st in _COLS:
            row[f'ratio_{st}'] = safe_ratio(r[st], lgb.get(st, float('nan')))
        rows.append(row)
    return pd.DataFrame(rows)


def real_datasets(table1_all):
    """Drop aggregate rows (dataset_key like '__mean__') -- keep only real datasets."""
    return table1_all[~table1_all['dataset_key'].astype(str).str.startswith('__')]


def mean_over_datasets(table1_all):
    """Mean of the n_/RMSE_/ratio_ columns per model across datasets (secondary view)."""
    table1_all = real_datasets(table1_all)               # never average a stored __mean__ row in
    if table1_all.empty:
        return table1_all
    num_cols = [c for c in table1_all.columns if c.startswith(('RMSE_', 'ratio_', 'n_'))]
    agg = table1_all.groupby('model', sort=False)[num_cols].mean(numeric_only=True).reset_index()
    if 'dataset_key' in table1_all.columns:
        agg.insert(0, 'dataset_key', '__mean__')
    if 'dataset' in table1_all.columns:
        agg.insert(1, 'dataset', 'MEAN over datasets')
    return agg


def summary_over_datasets(table1_all, tie_tol=_RATIO_TIE_TOL):
    """The headline aggregate: per model, median ratio-to-LGBM (border/ood/overall), ood
    win/tie/loss counts (tie = |ratio - 1| <= tie_tol), and the Wilcoxon signed-rank p on the
    ood ratios vs 1 (nan when fewer than two non-tied datasets)."""
    df = real_datasets(table1_all)
    if df.empty:
        return df
    rows = []
    for model, grp in df.groupby('model', sort=False):
        row = {'model': model}
        for st in ('border', 'ood', 'overall'):
            row[f'median_ratio_{st}'] = float(grp[f'ratio_{st}'].median())
        r = grp['ratio_ood'].astype(float).dropna().to_numpy()
        row['n_datasets'] = int(len(r))
        row['ood_win'] = int((r < 1.0 - tie_tol).sum())
        row['ood_tie'] = int((np.abs(r - 1.0) <= tie_tol).sum())
        row['ood_loss'] = int((r > 1.0 + tie_tol).sum())
        diffs = r - 1.0
        if len(diffs) < 2 or np.all(diffs == 0.0):
            # signed-rank is undefined with no non-tied datasets, and scipy's return value there
            # depends on which method it picks
            row['wilcoxon_p_ood'] = float('nan')
        else:
            row['wilcoxon_p_ood'] = float(wilcoxon(diffs).pvalue)
        rows.append(row)
    return pd.DataFrame(rows)
