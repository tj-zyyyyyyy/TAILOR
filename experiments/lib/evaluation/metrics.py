"""Stratified RMSE metrics.

Squared errors are pooled across folds and only then reduced via sqrt(mean(.)) --
never averaged as per-fold RMSEs -- so tiny per-fold strata do not produce NaN or
size-biased estimates.
"""

import numpy as np
import pandas as pd


def squared_errors(y_true, y_pred):
    """(y_pred - y_true)^2 aligned by label; returns a Series indexed like y_true.

    A bare array ``y_pred`` carries no labels, so it is bound POSITIONALLY to ``y_true``'s index;
    reindexing it against a non-contiguous label index would silently yield all-NaN.
    """
    y_true = pd.Series(y_true).astype(float)
    if isinstance(y_pred, pd.Series):
        y_pred = y_pred.reindex(y_true.index).astype(float)
    else:
        y_pred = pd.Series(np.asarray(y_pred, dtype=float), index=y_true.index)
    return (y_pred - y_true) ** 2


def rmse_from_pooled_sq(sq):
    """sqrt(mean(sq)) over a pooled 1D array; np.nan if empty."""
    arr = np.asarray(sq, dtype=float).ravel()
    if arr.size == 0:
        return float('nan')
    return float(np.sqrt(np.mean(arr)))
