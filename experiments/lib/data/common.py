"""Catalog-independent dataset postprocessing — the single shared (X, y) contract.

Every catalog backend (uci.py, kaggle.py) ends its loader with ``finalize``: continuous-only
column filter -> drop rows with an unusable target -> numeric coercion with NaN cells PRESERVED
(fold-safe imputation happens downstream) -> clean RangeIndex, float y named after the target.
"""

import numpy as np
import pandas as pd


def coerce_numeric(X):
    """Numeric coercion only: to_numeric, map +/-inf -> NaN, drop all-NaN columns.

    NaN cells are PRESERVED so fold-aware callers can impute per fold on train medians.
    """
    X_num = X.copy()
    X_num = X_num.apply(pd.to_numeric, errors='coerce')
    X_num = X_num.replace([np.inf, -np.inf], np.nan)
    keep_cols = X_num.columns[~X_num.isna().all()].tolist()
    X_num = X_num[keep_cols]
    if X_num.shape[1] == 0:
        raise ValueError('No usable numeric feature columns after preprocessing.')
    return X_num


def keep_continuous(X, types, *, empty_error):
    """Keep ONLY 'Continuous'-typed columns per a {column: type_label} schema; None -> unchanged.

    The schema source differs per catalog (UCI: provider ``variables[type]``; Kaggle: the
    LLM-elicited ``col_types`` JSON) but the filter is the same: "beyond-range" is ill-defined for
    Integer / Categorical / Binary axes, so they never enter the feature matrix. A dataset left
    with no Continuous column is dropped — ``empty_error`` is raised so the run loop skips it.
    """
    if types is None:
        return X
    keep = [c for c in X.columns if types.get(c) == 'Continuous']
    if not keep:
        raise ValueError(empty_error)
    return X[keep]


def finalize(X, y, target_name, types=None, *,
             empty_error='no Continuous feature columns', empty_rows_error=None):
    """Shared loader tail: type filter -> drop unusable-target rows -> coerce -> RangeIndex.

    Preserves feature NaNs for per-fold, retained-only median imputation (the single definitive
    imputer); only rows with an unusable response are dropped. Complete-case row deletion here
    would use full-data feature information and silently change which rows exist per fold.
    The all-NaN column drop inside ``coerce_numeric`` runs AFTER the row drop. ``empty_rows_error``
    (when given) is raised if no row has a usable target.
    """
    X = keep_continuous(X, types, empty_error=empty_error)
    y = pd.to_numeric(y, errors='coerce')
    valid_rows = y.notna()
    if empty_rows_error is not None and not valid_rows.any():
        raise ValueError(empty_rows_error)
    X = X.loc[valid_rows].reset_index(drop=True)
    y = y.loc[valid_rows].reset_index(drop=True).astype(float)
    y.name = target_name
    X = coerce_numeric(X)
    return X, y


def feature_stats(X, below_quantile=None) -> dict:
    """{col: pd.describe() summary} per feature — the observed-range anchor for elicitation cards.

    Summaries only (count/mean/std/min/quartiles/max), features only (never y). With
    ``below_quantile=q`` each column's summary uses ONLY its values strictly below its own
    q-quantile (mirroring the router's ``>=`` train-ood drop): the retained-range analogue of the
    post-drop train fold, so the card's "observed max" sits at ≈ the ood frontier and no
    beyond-frontier coordinate is described. Elicitation cards pass ``Q_OOD``; the column-type
    calibration passes None (type semantics need the full value range; preprocessing-side, x-only).
    A column with no rows left (or all-NaN) yields None — never a silent full-range fallback.
    """
    out = {}
    for col in X.columns:
        x = X[col]
        if below_quantile is not None:
            thr = x.quantile(below_quantile)
            x = x[x < thr] if thr == thr else x.iloc[0:0]     # NaN threshold (all-NaN col) -> empty
        desc = x.describe()                               # count/mean/std/min/25%/50%/75%/max
        if float(desc.get('count', 0)) == 0:
            out[col] = None
            continue
        out[col] = {k: (None if desc[k] != desc[k] else float(desc[k])) for k in desc.index}
    return out
