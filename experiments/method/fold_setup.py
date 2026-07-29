"""Merged-protocol fold setup under min-max routing, with the train-ood rows firewalled off.

Routing is calibrated in two passes on the raw numeric train fold. Pass 1 drops unusable
calibration columns (all-NaN or constant), selects the top-k features, and freezes the raw OOD
thresholds tau_ood^s = Q_ood(x_full) on the COMPLETE train fold, one per ROUTE (a (feature, side)
pair; see ``minmax_router``); the train ``ood`` rows are then dropped. Pass 2 takes the border
thresholds tau_border^s = Q_border(x_retained) from the retained rows alone, and the definitive
imputer/scaler is fitted after the drop on the retained core+border rows, then applied to retained
train plus validation. Train-ood rows therefore reach only what is decided before the drop: which
axes are routed and the frozen OOD quantiles. Both are leak-safe because the folds are random
rather than feature-defined.

Routing is confined to the continuous lane: selection and both quantile passes read only the
columns the loader marks continuous, so aux columns (Integer, Binary, one-hot categorical) enter
the models without acquiring an extrapolation role. Both ends of each routing axis are held out by
default; ``sides`` narrows that to one end.
"""

import warnings
from collections import namedtuple

from experiments.lib.preprocessing import fit_fold_preprocessor
from experiments.method.config import SIDES_DEFAULT
from experiments.method.minmax_router import (
    beyond,
    beyond_any,
    core_mask,
    route_keys,
    side_quantile_level,
    strata_labels,
    top_k_features,
)

FoldData = namedtuple(
    'FoldData',
    'Z_tr y_tr strata_tr core_tr Z_val y_val strata_val core_val '
    'feats sides routes thr border_bands aux',
)


def _usable_calibration_frame(X_train, continuous=None):
    """Raw columns usable for quantiles/importance (NaN cells are allowed).

    Restricted to the continuous lane when the loader supplies one: an Integer, Binary or one-hot
    aux column has no meaningful beyond-range region, so it must never be selected as a routing
    axis nor define a min-max threshold.
    """
    pool = list(X_train.columns) if continuous is None else [
        c for c in X_train.columns if c in set(continuous)]
    columns = [c for c in pool
               if not X_train[c].isna().all() and X_train[c].nunique(dropna=True) > 1]
    if not columns:
        raise ValueError('No non-constant continuous feature columns on the raw train fold.')
    return X_train[columns]


def _thresholds_to_z(raw_thr, prep):
    """Translate frozen raw thresholds through the definitive retained-row scaler.

    Keyed by route; the affine map is per COLUMN, so both sides of a feature share that feature's
    single mean/scale and their ordering along the axis is preserved."""
    means = dict(zip(prep.columns_, prep.scaler_.mean_))
    scales = dict(zip(prep.columns_, prep.scaler_.scale_))
    return {
        (feat, side): tuple((value - means[feat]) / scales[feat] for value in values)
        for (feat, side), values in raw_thr.items()
    }


def _warn_on_point_mass(X_tr_raw, routes, tau_ood, q_ood):
    """Surface a routing axis whose ood band swallows far more than the nominal ``1 - q_ood``.

    A point mass sitting exactly at the frozen quantile is swept whole into the ood band by the
    weak inequality (``B_j^-`` and ``B_j^+`` are defined with ``<=`` / ``>=``). That widens the tail
    the fold measures, so it is reported rather than corrected by a threshold of its own.
    """
    for feat, side in routes:
        share = float(beyond(X_tr_raw[feat].to_numpy(dtype=float),
                             tau_ood[(feat, side)], side).mean())
        if share > 2.0 * (1.0 - q_ood):
            warnings.warn(f'Routing feature {feat!r} on its {side} side holds out {share:.1%} of '
                          f'the train fold against a nominal {1 - q_ood:.1%}: a point mass at its '
                          'ood quantile. This fold measures a wider tail than the protocol names.')


def prepare_fold(X_all, y_all, tr_idx, val_idx, k, q_border, q_ood,
                 force_feats=None, sides=SIDES_DEFAULT, continuous=None):
    """Calibrate the routes, split the fold into strata, and fit its definitive preprocessor.

    ``force_feats`` (e.g. ['x0']) pins the routing axis instead of leak-safe top-k selection; the
    synthetic study uses it because there the y-relevant axis is known. None -> auto top-k (real
    data). A pinned feature unusable on the raw calibration fold raises rather than falling back to
    an auto-selected axis.

    ``sides`` selects which ends of each routing axis are held out; the k features cross the sides
    into ``routes``, and every threshold, stratum and border band below is per route.

    ``continuous`` names the extrapolation lane (from the loader). Routing selection and both
    threshold passes are confined to it, and every other column is reported as ``FoldData.aux``
    so the generator can hold those coordinates fixed. None -> every column is eligible."""
    X_tr_raw = X_all.loc[tr_idx]
    X_val_raw = X_all.loc[val_idx]
    y_tr_raw = y_all.loc[tr_idx]
    y_val = y_all.loc[val_idx]
    X_cal = _usable_calibration_frame(X_tr_raw, continuous)

    if force_feats:
        missing = [f for f in force_feats if f not in X_cal.columns]
        if missing:
            raise ValueError(f'force_feats {missing} not usable on the raw train fold '
                             f'(missing, all-NaN, or constant?)')
        feats = list(force_feats)
    else:
        feats = top_k_features(X_cal, y_tr_raw, k)
    sides = tuple(sides)
    routes = route_keys(feats, sides)                   # validates `sides`; canonical route order

    # Pass 1: freeze tau_ood per route on the COMPLETE train fold, then drop train-ood rows
    # (OR over routes, so a row beyond either end of any top-k axis leaves).
    tau_ood = {(feat, side): float(X_cal[feat].quantile(side_quantile_level(q_ood, side)))
               for feat, side in routes}
    _warn_on_point_mass(X_tr_raw, routes, tau_ood, q_ood)
    keep = ~beyond_any(X_tr_raw, routes, tau_ood)       # train = core + border (drop train ood)
    X_tr_retained = X_tr_raw.loc[keep]
    y_tr = y_tr_raw.loc[keep]
    if X_tr_retained.empty:
        # A near-binary routing axis can hold out every row: once Q_{1-q}(x) == Q_q(x), each row is
        # beyond one end or the other. The collapse is named here because downstream it surfaces as
        # an opaque all-NaN preprocessing error. The floor is emptiness and no larger, since small
        # folds are legitimate and MIN_SCOPE_FIT already abstains per fit.
        raise ValueError(f'No train rows retained after the routing-ood drop over routes {routes} '
                         f'(sides {sides}): every row lies beyond one end of a routing axis, so '
                         f'its lower and upper ood quantiles coincide.')

    # Pass 2: tau_border = Q_border of the RETAINED rows only, at each side's own level. Retained
    # routing values all lie strictly inside the frozen tau_ood on every active side, so
    # tau_border^+ < tau_ood^+ and tau_border^- > tau_ood^- by construction.
    raw_route_thr = {
        (feat, side): (float(X_tr_retained[feat].quantile(side_quantile_level(q_border, side))),
                       tau_ood[(feat, side)])
        for feat, side in routes
    }
    strata_tr = strata_labels(X_tr_retained, routes, raw_route_thr)
    strata_val = strata_labels(X_val_raw, routes, raw_route_thr)
    # Per-route raw border band: the retained rows between that route's border and ood thresholds
    # ([tau_border^+, tau_ood^+) upward, (tau_ood^-, tau_border^-] downward). These are the gam
    # generator's seed rows, frozen on the RAW retained frame so a NaN routing value never seeds
    # (raw comparisons exclude it; the imputed Z_tr would not). The bands are defined independently
    # and marginally per route, so the two bands of one feature may legitimately share a row.
    border_bands = {
        route: (strata_labels(X_tr_retained, [route], {route: raw_route_thr[route]}) == 'border')
        .to_numpy()
        for route in routes
    }

    # The one definitive fold preprocessor. A selected axis that became constant after the OOD drop
    # is preserved; an all-NaN retained axis is rejected below, since imputing it would need
    # train-ood information.
    prep = fit_fold_preprocessor(X_tr_retained, preserve_columns=feats)
    missing_after_drop = [feat for feat in feats if feat not in prep.columns_]
    if missing_after_drop:
        raise ValueError(f'Routing features {missing_after_drop} have no observed retained values; '
                         'cannot impute them without train-ood information.')
    Z_tr = prep.transform(X_tr_retained)
    Z_val = prep.transform(X_val_raw)
    thr = _thresholds_to_z(raw_route_thr, prep)

    aux = frozenset() if continuous is None else frozenset(
        c for c in Z_tr.columns if c not in set(continuous))

    return FoldData(
        Z_tr=Z_tr, y_tr=y_tr, strata_tr=strata_tr, core_tr=core_mask(strata_tr),
        Z_val=Z_val, y_val=y_val, strata_val=strata_val, core_val=core_mask(strata_val),
        feats=feats, sides=sides, routes=tuple(routes), thr=thr, border_bands=border_bands,
        aux=aux,
    )
