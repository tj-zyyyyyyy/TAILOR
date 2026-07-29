"""Leak-safe min-max router: split core / border / ood by feature-range geometry on the top-k
LightGBM-most-important features, on each active side of the range.

The routing unit is a ROUTE, a ``(feature, side)`` pair with ``side in ('lower', 'upper')``. The
'upper' side holds out the top of an axis (``x >= tau``), the 'lower' side the bottom
(``x <= tau``), and each side carries its own thresholds.

Calibration runs on the raw numeric training fold, with native missing-value handling, in two
passes: the selected features and the OOD thresholds are frozen on the COMPLETE train fold, the
border thresholds on the RETAINED rows after the routing-OOD drop. Both are train-fold quantiles
applied to held-out points, so selection and thresholds are non-circular.

Strata (OR over the routes): a point is ``ood`` if any route is beyond its ood threshold on that
route's side; else ``border`` if any route is beyond its border threshold; else ``core``. The two
bands nest because ``is_ood`` implies ``is_border`` route by route, and that survives the OR.
"""

import numpy as np
import pandas as pd

from experiments.lib.base_lgbm import fit_base_lgbm
from experiments.lib.config import SIDE_SIGN, SIDES_ALL


def top_k_features(Z_tr, y_tr, k):
    """The k LightGBM-gain-most-important feature names, fit on the train fold only (leak-safe)."""
    model = fit_base_lgbm(Z_tr, y_tr)
    gain = model.booster_.feature_importance(importance_type='gain')
    order = np.argsort(gain)[::-1]
    return [Z_tr.columns[i] for i in order[:k]]


def route_keys(feats, sides):
    """``[(feat, side)]`` in feature-major, side-minor order; the one validator of ``sides``.

    Side order follows ``SIDES_ALL``, not the caller's argument order, so that threshold freezing,
    band seeding and synthetic generation all walk the routes in the same sequence.
    """
    sides = tuple(sides)
    if not sides:
        raise ValueError(f'`sides` is empty; routing needs at least one of {SIDES_ALL}.')
    unknown = [s for s in sides if s not in SIDE_SIGN]
    if unknown:
        raise ValueError(f'Unknown routing side(s) {unknown}; expected a subset of {SIDES_ALL}.')
    if len(set(sides)) != len(sides):
        raise ValueError(f'Duplicated routing side(s) in {sides}; each side routes at most once.')
    ordered = [s for s in SIDES_ALL if s in sides]
    return [(feat, side) for feat in feats for side in ordered]


def side_quantile_level(q, side):
    """The quantile level that ``q`` denotes on ``side``: ``q`` for 'upper', ``1.0 - q`` for 'lower'.

    The single home for the quantile direction, and deliberately unrounded, so that a threshold is
    reproducible from ``q`` and the side alone. Sides are validated in ``route_keys``.
    """
    return q if side == 'upper' else 1.0 - q


def beyond(x, thr, side):
    """Outward-of-threshold test: ``x >= thr`` on the 'upper' side, ``x <= thr`` on the 'lower'.

    NaN compares False either way, so a missing routing value is never ood and never a band member.
    ``side`` is re-validated here rather than trusted, because callers also reach this with
    hand-built route lists (``fold_setup`` freezes each border band from a single-route list).
    """
    if side not in SIDES_ALL:
        raise ValueError(f'unknown routing side {side!r}, expected one of {SIDES_ALL}')
    return x >= thr if side == 'upper' else x <= thr


def beyond_any(Z_eval, routes, thresholds):
    """Boolean array: OR over ``routes`` of ``beyond(Z_eval[feat], thresholds[route], side)``.

    The band-membership test: a point is in a band iff any route reaches that band's threshold on
    its own side. ``thresholds`` maps a route to a single threshold value. Shared by both bands in
    ``strata_labels`` and by the train-fold ood drop in ``fold_setup``.
    """
    mask = np.zeros(len(Z_eval), dtype=bool)
    for route in routes:
        feat, side = route
        mask |= beyond(Z_eval[feat].to_numpy(dtype=float), thresholds[route], side)
    return mask


def strata_labels(Z_eval, routes, thr):
    """Series of 'core'/'border'/'ood' for ``Z_eval`` via OR over ``routes`` (see module docstring).
    ``thr`` maps each route to its ``(tau_border, tau_ood)`` pair on that route's side."""
    is_ood = beyond_any(Z_eval, routes, {r: thr[r][1] for r in routes})
    is_border = beyond_any(Z_eval, routes, {r: thr[r][0] for r in routes})
    labels = np.where(is_ood, 'ood', np.where(is_border, 'border', 'core'))
    return pd.Series(labels, index=Z_eval.index, name='stratum')


def core_mask(strata):
    """C(x) = 1[stratum == 'core'] -> boolean Series."""
    return (pd.Series(strata) == 'core').rename('C')


def ood_mask(fold):
    """1[stratum == 'ood'] over ``fold.Z_val``, for rows deployed on the ood stratum only."""
    return pd.Series(fold.strata_val.to_numpy() == 'ood', index=fold.Z_val.index)
