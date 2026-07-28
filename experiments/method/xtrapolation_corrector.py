"""Published Xtrapolation point prediction with the fold LightGBM as pilot.

Pfister and Bühlmann's method places extrapolation bounds around an arbitrary nonparametric pilot.
Here that pilot is the exact LightGBM fitted for the same outer fold. The support and targets are
strictly outer-fold quantities: complete retained training rows and their in-sample pilot values
define the method; every held-out validation row is predicted by the order-1 bound midpoint.

The benchmark shifts only its declared Continuous routing feature (canonical ``k=1``).
Xtrapolation's official ``no_xtra_features`` mechanism marks every other encoded column,
including categorical indicators and Integer predictors, as conditioning-only: they may split the
derivative and anchor forests but never become Taylor directions or extrapolation distances. There
is no OOD-only LightGBM substitution or support-row cap. Target-specific ``rfnn`` anchors are the
authors' published computational reduction.
"""

import numpy as np
import pandas as pd

from experiments.lib.base_lgbm import predict_lgbm
from experiments.method.config import (
    XTRA_DERIV,
    XTRA_DIRECTION_BATCH_SIZE,
    XTRA_EXTRA,
    XTRA_ORDERS,
    XTRA_SUPPORT_BATCH_SIZE,
    XTRA_TARGET_BATCH_SIZE,
)

NAME = 'xtrapolation'


def predict_xtrapolation(fold, f_lgb_val, base_model) -> pd.Series:
    """Predict every validation row with the Proposition-1 order-1 midpoint."""
    from third_party.xtrapolation import DerivativeConfig, ExtrapolationConfig, Xtrapolation

    # ``f_lgb_val`` is intentionally accepted as part of the routed-predictor interface. It fixes
    # the output index/alignment; the Xtrapolation point value itself comes from the support pilot.
    out_index = pd.Series(f_lgb_val).index
    if len(out_index) == 0:
        return pd.Series(dtype=float, index=out_index, name=NAME)

    columns = list(fold.Z_tr.columns)
    route_features = list(fold.feats)
    missing_route_features = [
        feature for feature in route_features if feature not in columns
    ]
    if not route_features or missing_route_features:
        raise ValueError(
            "Xtrapolation requires declared routing features present in the "
            f"finalized fold columns; missing={missing_route_features}"
        )
    route_feature_set = set(route_features)
    no_xtra_features = [
        index for index, feature in enumerate(columns)
        if feature not in route_feature_set
    ]

    X_sup = fold.Z_tr.loc[:, columns]
    fval = np.asarray(predict_lgbm(base_model, X_sup), dtype=float).reshape(-1, 1)
    x0 = fold.Z_val.loc[:, columns].to_numpy(dtype=float)

    xtra = Xtrapolation(
        orders=list(XTRA_ORDERS),
        deriv_config=DerivativeConfig(**XTRA_DERIV),
        extra_config=ExtrapolationConfig(**XTRA_EXTRA),
    )
    bounds = xtra.prediction_bounds_order1_streamed(
        X_sup.to_numpy(dtype=float),
        fval,
        x0=x0,
        no_xtra_features=no_xtra_features,
        target_batch_size=XTRA_TARGET_BATCH_SIZE,
        direction_batch_size=XTRA_DIRECTION_BATCH_SIZE,
        support_batch_size=XTRA_SUPPORT_BATCH_SIZE,
    )
    # Shape = (n_eval, n_orders, 3): [lower, upper, midpoint]. Proposition 1 identifies the
    # midpoint as minimax under squared prediction loss.
    assert tuple(XTRA_ORDERS) == (1,), 'bounds[:, 0, 2] assumes order 1 occupies slot 0'
    midpoint = np.asarray(bounds[:, 0, 2], dtype=float)
    if midpoint.shape != (len(out_index),) or not np.isfinite(midpoint).all():
        raise RuntimeError(
            f'Xtrapolation returned invalid midpoint shape/values: {midpoint.shape}')
    result = pd.Series(midpoint, index=out_index, name=NAME)
    result.attrs['xtrapolation_locpol_diagnostics'] = dict(
        getattr(xtra, 'locpol_diagnostics_', None) or {}
    )
    return result
