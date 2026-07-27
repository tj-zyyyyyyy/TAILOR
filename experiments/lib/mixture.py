"""Core-preserving mixture assembly: yhat = f_LGB + (1 - C)*g*(f_ext - f_LGB).

Core preservation is a HARD constraint enforced two ways: the (1 - C) factor makes
it hold algebraically, and an explicit overwrite makes it hold to the bit even when
f_ext is NaN on a core row (``0.0 * NaN = NaN`` would otherwise corrupt a core value).
"""

import pandas as pd

from experiments.lib.config import CORE_PRESERVE_ATOL


def _as_series(x, idx):
    s = x if isinstance(x, pd.Series) else pd.Series(x, index=idx)
    return s.reindex(idx)


def assemble_mixture(f_lgb_pred, f_ext_pred, core_mask, gate_weight,
                     atol=CORE_PRESERVE_ATOL):
    """yhat = f_lgb + (1 - C)*g*(f_ext - f_lgb), aligned to f_lgb's index.

    Asserts yhat[core] == f_lgb[core] (within ``atol``) and yhat has no NaN.
    """
    idx = f_lgb_pred.index
    f_lgb = f_lgb_pred.astype(float)
    f_ext = _as_series(f_ext_pred, idx).astype(float)
    C = _as_series(core_mask, idx).fillna(False).astype(bool)
    g = _as_series(gate_weight, idx).astype(float).fillna(0.0)

    noncore = (~C).astype(float)
    yhat = f_lgb + noncore * g * (f_ext - f_lgb)

    # HARD core-preservation: overwrite core rows exactly (defends 0.0 * NaN = NaN).
    yhat.loc[C] = f_lgb.loc[C]

    if int(C.sum()) > 0:
        core_diff = float((yhat.loc[C] - f_lgb.loc[C]).abs().max())
        assert core_diff <= atol, f'core preservation violated: max|delta|={core_diff}'
    assert bool(yhat.notna().all()), \
        'mixture produced NaN (index misalignment or non-core NaN f_ext)'
    return yhat.rename(None)
