"""Core-preserving mixture assembly: yhat = f_ext off the core, f_LGB on it."""

import pandas as pd


def _as_series(x, idx):
    s = x if isinstance(x, pd.Series) else pd.Series(x, index=idx)
    return s.reindex(idx)


def assemble_mixture(f_lgb_pred, f_ext_pred, core_mask):
    """yhat = where(C, f_lgb, f_ext), aligned to f_lgb's index.

    Core preservation is structural: core rows are taken from f_lgb, so a NaN f_ext there cannot
    reach the output. Asserts yhat has no NaN.
    """
    idx = f_lgb_pred.index
    f_lgb = f_lgb_pred.astype(float)
    f_ext = _as_series(f_ext_pred, idx).astype(float)
    C = _as_series(core_mask, idx).fillna(False).astype(bool)

    yhat = f_ext.where(~C, f_lgb)
    assert bool(yhat.notna().all()), \
        'mixture produced NaN (index misalignment or non-core NaN f_ext)'
    return yhat.rename(None)
