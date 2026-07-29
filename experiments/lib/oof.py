"""Out-of-fold f_LGB predictions for the residual-mode target.

f_LGB's OOF is computed once per fold on the scope's train rows. Input is already
preprocessed/standardized (no global fill here). These OOF predictions form the residual
``y - oof_lgb`` a specialist regresses in residual mode; they must never be in-sample (leakage).
"""

import numpy as np
import pandas as pd

from experiments.lib.config import INNER_OOF_SPLITS, RANDOM_STATE
from experiments.lib.base_lgbm import fit_base_lgbm, lgbm_safe_columns
from experiments.lib.splits import kfold_indices


def _inner_folds(X_tr, n_splits, random_state):
    """Label-index (train_idx, val_idx) pairs for the inner CV, or None if too few rows."""
    if int(min(n_splits, len(X_tr))) < 2:
        return None
    return kfold_indices(X_tr, n_splits, random_state)


def oof_lgb_predictions(X_tr, y_tr, n_splits=INNER_OOF_SPLITS, random_state=RANDOM_STATE):
    """Out-of-fold f_LGB predictions, indexed like X_tr (no NaN)."""
    y_tr = pd.Series(y_tr, index=X_tr.index).astype(float)
    folds = _inner_folds(X_tr, n_splits, random_state)
    oof = pd.Series(np.nan, index=X_tr.index, dtype=float)
    if folds is None:
        return pd.Series(fit_base_lgbm(X_tr, y_tr).predict(lgbm_safe_columns(X_tr)),
                         index=X_tr.index, dtype=float)
    for tr_idx, val_idx in folds:
        model = fit_base_lgbm(X_tr.loc[tr_idx], y_tr.loc[tr_idx])
        oof.loc[val_idx] = model.predict(lgbm_safe_columns(X_tr.loc[val_idx]))
    if oof.isna().any():
        raise RuntimeError('inner OOF left uncovered rows — refusing an in-sample fill (leak)')
    return oof
