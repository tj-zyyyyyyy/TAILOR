"""Xtrapolation (Pfister & Buhlmann, to appear JMLR; arXiv:2402.09758), deployed ood-only.

The method assumes the conditional function attains its smallest and largest directional
derivative within the observed support, estimates those extremes from random-forest weights, and
propagates them through a Taylor expansion to bound any fitted nonparametric estimate outside the
support. Here the fitted estimate is the fold's own base LightGBM, so this row measures the
ADJUSTMENT rather than a different in-range fit.

The served value is the midpoint of the order-1 bounds, which Proposition 1 shows minimizes the
worst-case squared prediction error. Two host-side restrictions keep the row affordable and
comparable: only the fold's routing feature(s) participate in extrapolation (every other column
goes to ``no_xtra_features``, matching the k=1 routing the strata are defined by), and only the
val ood rows are evaluated. Core and border keep the plain base LGBM, so RMSE_core ==
RMSE_border == LGBM by construction.
"""

import numpy as np
import pandas as pd

from experiments.lib.base_lgbm import predict_lgbm
from experiments.lib.baselines import cap_rows
from experiments.lib.mixture import assemble_mixture
from experiments.method.config import (
    XTRA_DERIV,
    XTRA_EXTRA,
    XTRA_MAX_TRAIN_ROWS,
    XTRA_ORDERS,
)

NAME = 'xtrapolation'


def predict_xtrapolation(fold, f_lgb_val, base_model) -> pd.Series:
    """Val prediction Series (indexed like ``fold.Z_val``, name 'xtrapolation')."""
    from third_party.xtrapolation import DerivativeConfig, ExtrapolationConfig, Xtrapolation

    f_lgb = pd.Series(np.asarray(f_lgb_val, dtype=float), index=fold.Z_val.index, name=NAME)
    is_ood = pd.Series(fold.strata_val.to_numpy() == 'ood', index=fold.Z_val.index)
    if not bool(is_ood.any()):                       # nothing to serve -> exact plain LGBM
        return f_lgb.rename(NAME)

    # Support = the retained train rows, with the base model's IN-SAMPLE fit as the function values
    # the bounds are built around. Deterministic seeded cap (cost is linear in this row count).
    X_sup, _ = cap_rows(fold.Z_tr, fold.y_tr, XTRA_MAX_TRAIN_ROWS, NAME)
    fval = np.asarray(predict_lgbm(base_model, X_sup), dtype=float).reshape(-1, 1)

    # Extrapolate along the routing axes only; every other column is held fixed.
    routing = set(fold.feats)
    no_xtra = [i for i, c in enumerate(fold.Z_tr.columns) if c not in routing]

    xtra = Xtrapolation(orders=list(XTRA_ORDERS),
                        deriv_config=DerivativeConfig(**XTRA_DERIV),
                        extra_config=ExtrapolationConfig(**XTRA_EXTRA))
    x0 = fold.Z_val.loc[is_ood.to_numpy(), list(fold.Z_tr.columns)].to_numpy(dtype=float)
    bounds = xtra.prediction_bounds(X_sup.to_numpy(dtype=float), fval, x0=x0,
                                    no_xtra_features=no_xtra)
    # bounds is (n0, n_orders, 3) = [lower, upper, middle]; channel 2 is the Proposition-1 midpoint.
    # The order-axis index [0] below is only correct because XTRA_ORDERS == (1,); if orders were
    # ever widened, [0] would silently serve order-0 (the anchor value, no continuation at all).
    assert tuple(XTRA_ORDERS) == (1,), 'bounds[:, 0, 2] hard-codes order-1 at slot 0'
    mid = pd.Series(np.asarray(bounds[:, 0, 2], dtype=float),
                    index=fold.Z_val.index[is_ood.to_numpy()])

    ext = f_lgb.copy()
    ext.loc[mid.index] = mid                          # base LGBM everywhere the row does not serve
    return assemble_mixture(f_lgb, ext, core_mask=~is_ood, gate_weight=1.0).rename(NAME)
