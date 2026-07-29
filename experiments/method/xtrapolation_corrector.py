"""Xtrapolation (Pfister & Buhlmann, to appear JMLR; arXiv:2402.09758), deployed ood-only.

The method assumes the conditional function attains its smallest and largest directional derivative
within the observed support, estimates those extremes from random-forest weights, and propagates
them through a Taylor expansion to bound any fitted nonparametric estimate outside the support. Here
the fitted estimate is the fold's own base LightGBM, so this row measures the ADJUSTMENT rather than
a different in-range fit. The served value is the midpoint of the order-1 bounds, which Proposition
1 shows minimizes the worst-case squared prediction error.

Two host-side restrictions keep the row affordable and comparable to the others: only the fold's
routing feature(s) extrapolate (every other column goes to ``no_xtra_features``, matching the
routing the strata are defined by), and only the val ood rows are evaluated. Core and border keep
the plain base LGBM, so RMSE_core == RMSE_border == LGBM by construction.
"""

import numpy as np
import pandas as pd

from experiments.lib.base_lgbm import predict_lgbm
from experiments.lib.baselines import cap_rows
from experiments.lib.mixture import assemble_mixture
from experiments.method.config import (
    XTRA_DERIV,
    XTRA_EVAL_BATCH,
    XTRA_EXTRA,
    XTRA_MAX_TRAIN_ROWS,
    XTRA_ORDERS,
)
from experiments.method.minmax_router import ood_mask

NAME = 'xtrapolation'


def fit_xtrapolation(fold, base_model):
    """``(xtra, X_sup, fval, no_xtra)`` for one fold, with the derivative fit already cached.

    Support = the retained train rows, with the base model's IN-SAMPLE fit as the function values
    the bounds are built around (deterministic seeded cap; cost is linear in this row count).
    Extrapolation runs along the routing axes only; every other column is held fixed.
    """
    from third_party.xtrapolation import DerivativeConfig, ExtrapolationConfig, Xtrapolation

    X_sup, _ = cap_rows(fold.Z_tr, fold.y_tr, XTRA_MAX_TRAIN_ROWS, NAME)
    fval = np.asarray(predict_lgbm(base_model, X_sup), dtype=float).reshape(-1, 1)
    routing = set(fold.feats)
    no_xtra = [i for i, c in enumerate(fold.Z_tr.columns) if c not in routing]

    xtra = Xtrapolation(orders=list(XTRA_ORDERS),
                        deriv_config=DerivativeConfig(**XTRA_DERIV),
                        extra_config=ExtrapolationConfig(**XTRA_EXTRA))
    X_sup_np = X_sup.to_numpy(dtype=float)
    xtra.derivatives_ = xtra.fit_derivatives(X_sup_np, fval.flatten(), no_xtra_features=no_xtra)
    return xtra, X_sup_np, fval, no_xtra


def bound_midpoints(xtra, X_sup_np, fval, no_xtra, x0):
    """Proposition-1 order-1 bound midpoints for the query rows ``x0``, evaluated in batches.

    The anchor weights are one dense (n_eval x n_support) matrix, so batching caps peak memory at
    batch x support. Every point's value is unchanged by it: the derivative fit is cached on
    ``xtra`` and each bound is computed from its own anchor row.
    """
    # bounds is (n0, n_orders, 3) = [lower, upper, middle]; channel 2 is the midpoint, and index [0]
    # on the order axis is order 1 only because XTRA_ORDERS == (1,).
    assert tuple(XTRA_ORDERS) == (1,), 'bounds[:, 0, 2] hard-codes order-1 at slot 0'
    n_batches = max(1, int(np.ceil(len(x0) / XTRA_EVAL_BATCH)))
    mids = [xtra.prediction_bounds(X_sup_np, fval, x0=chunk, no_xtra_features=no_xtra)[:, 0, 2]
            for chunk in np.array_split(x0, n_batches)]
    return np.concatenate(mids).astype(float)


def predict_xtrapolation(fold, f_lgb_val, base_model) -> pd.Series:
    """Val prediction Series (indexed like ``fold.Z_val``, name 'xtrapolation')."""
    f_lgb = pd.Series(np.asarray(f_lgb_val, dtype=float), index=fold.Z_val.index, name=NAME)
    is_ood = ood_mask(fold)
    if not bool(is_ood.any()):                       # nothing to serve -> exact plain LGBM
        return f_lgb.rename(NAME)

    fitted = fit_xtrapolation(fold, base_model)
    x0 = fold.Z_val.loc[is_ood.to_numpy(), list(fold.Z_tr.columns)].to_numpy(dtype=float)
    mid = pd.Series(bound_midpoints(*fitted, x0),
                    index=fold.Z_val.index[is_ood.to_numpy()])

    ext = f_lgb.copy()
    ext.loc[mid.index] = mid                          # base LGBM everywhere the row does not serve
    return assemble_mixture(f_lgb, ext, core_mask=~is_ood).rename(NAME)
