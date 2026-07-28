"""Merged-protocol fold under min-max routing and a strict information firewall.

Routing is calibrated only on raw Continuous features. After train-OOD removal, one definitive
retained-training preprocessor median-scales numeric predictors and one-hot encodes categorical
predictors for every fitted model. Categorical indicators may condition predictions but cannot be
selected as routes, define strata, receive extrapolation derivatives, or be transported.
"""

from collections import namedtuple

from experiments.lib.data.common import feature_roles, geometry_columns
from experiments.lib.preprocessing import fit_fold_preprocessor
from experiments.method.minmax_router import (
    core_mask,
    exceeds_any,
    strata_labels,
    top_k_features,
)

FoldData = namedtuple(
    'FoldData',
    'Z_tr y_tr strata_tr core_tr Z_val y_val strata_val core_val feats thr border_bands '
    'geometry_columns preprocessing',
)


def _usable_calibration_frame(X_train):
    """Raw numeric columns usable for quantiles/importance (NaN cells are allowed)."""
    columns = [c for c in X_train.columns
               if not X_train[c].isna().all() and X_train[c].nunique(dropna=True) > 1]
    if not columns:
        raise ValueError('No non-constant numeric feature columns on the raw train fold.')
    return X_train[columns]


def _thresholds_to_z(raw_thr, prep):
    """Translate frozen raw thresholds through the definitive retained-row scaler."""
    means = dict(zip(prep.numeric_columns_, prep.scaler_.mean_))
    scales = dict(zip(prep.numeric_columns_, prep.scaler_.scale_))
    return {
        feat: tuple((value - means[feat]) / scales[feat] for value in values)
        for feat, values in raw_thr.items()
    }


def prepare_fold(X_all, y_all, tr_idx, val_idx, k, q_border, q_ood, force_feats=None):
    """``force_feats`` (e.g. ['x0']) pins the routing axis instead of leak-safe top-k selection.
    Used by the synthetic study (we *know* the y-relevant axis); None -> auto top-k (real data).
    A pinned feature unusable on the raw calibration fold raises: silently routing on a
    different auto-selected axis would contaminate the control study."""
    X_tr_raw = X_all.loc[tr_idx]
    X_val_raw = X_all.loc[val_idx]
    y_tr_raw = y_all.loc[tr_idx]
    y_val = y_all.loc[val_idx]
    roles = feature_roles(X_all)
    continuous = geometry_columns(X_all)
    if not continuous:
        raise ValueError('No Continuous feature columns are available for extrapolation geometry.')
    X_cal = _usable_calibration_frame(X_tr_raw.loc[:, continuous])

    if force_feats:
        missing = [f for f in force_feats if f not in X_cal.columns]
        if missing:
            raise ValueError(f'force_feats {missing} not usable on the raw train fold '
                             f'(missing, all-NaN, or constant?)')
        feats = list(force_feats)
    else:
        feats = top_k_features(X_cal, y_tr_raw, k)

    # Pass 1: freeze tau_ood on the COMPLETE train fold, then drop train-ood rows (OR over top-k).
    tau_ood = {feat: float(X_cal[feat].quantile(q_ood)) for feat in feats}
    keep = ~exceeds_any(X_tr_raw, feats, tau_ood)       # train = core + border (drop train ood)
    X_tr_retained = X_tr_raw.loc[keep]
    y_tr = y_tr_raw.loc[keep]

    # Pass 2: tau_border = Q_border of the RETAINED rows only. Retained
    # routing values are all strictly below tau_ood, so tau_border < tau_ood by construction.
    raw_route_thr = {
        feat: (float(X_tr_retained[feat].quantile(q_border)), tau_ood[feat]) for feat in feats
    }
    strata_tr = strata_labels(X_tr_retained, feats, raw_route_thr)
    strata_val = strata_labels(X_val_raw, feats, raw_route_thr)
    # Per-feature raw border band [tau_border, tau_ood) — the gam generator's seed rows for each
    # routing feature, frozen here on the RAW retained frame so a NaN routing value never seeds
    # (raw comparisons exclude it; the imputed Z_tr would not). At k=1 this is strata_tr=='border'.
    border_bands = {
        feat: (strata_labels(X_tr_retained, [feat], {feat: raw_route_thr[feat]}) == 'border')
        .to_numpy()
        for feat in feats
    }

    # This is the one definitive fold preprocessor.  Selected axes are retained if they
    # became constant after the OOD drop; an all-NaN retained axis cannot be estimated
    # without crossing the information firewall and is therefore rejected below.
    prep = fit_fold_preprocessor(
        X_tr_retained,
        preserve_columns=feats,
        roles=roles,
    )
    missing_after_drop = [feat for feat in feats if feat not in prep.geometry_columns_]
    if missing_after_drop:
        raise ValueError(f'Routing features {missing_after_drop} have no observed retained values; '
                         'cannot impute them without train-ood information.')
    Z_tr = prep.transform(X_tr_retained)
    Z_val = prep.transform(X_val_raw)
    thr = _thresholds_to_z(raw_route_thr, prep)

    return FoldData(
        Z_tr=Z_tr, y_tr=y_tr, strata_tr=strata_tr, core_tr=core_mask(strata_tr),
        Z_val=Z_val, y_val=y_val, strata_val=strata_val, core_val=core_mask(strata_val),
        feats=feats, thr=thr, border_bands=border_bands,
        geometry_columns=list(prep.geometry_columns_),
        preprocessing=prep.diagnostics(X_val_raw),
    )
