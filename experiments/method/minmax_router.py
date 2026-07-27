"""Leak-safe min-max router: split core / border / ood by feature-range geometry on the
top-k LightGBM-most-important features (OR over the top-k). No anomaly model, no leaf signal.

Route calibration operates on the raw numeric training fold, with native missing-value handling,
in two passes: the selected feature and the raw OOD threshold are frozen on the COMPLETE
train fold; the border threshold is frozen on the RETAINED rows after the routing-OOD drop.
- ``top_k_features`` is fit on the raw TRAIN fold only -> outer-fold safe (CV folds are random, not
  feature-defined, so there is no circularity between selection and the held-out tail);
- thresholds are TRAIN-fold quantiles, applied to held-out points (non-circular).

Strata (OR over the top-k features): a point is ``ood`` if any top-k feature is >= its ood
threshold; else ``border`` if any is >= its border threshold; else ``core``. With k=1 this is
just the single feature's three bands.
"""

import numpy as np
import pandas as pd

from experiments.lib.base_lgbm import fit_base_lgbm


def top_k_features(Z_tr, y_tr, k):
    """The k LightGBM-gain-most-important feature names, fit on the train fold only (leak-safe)."""
    model = fit_base_lgbm(Z_tr, y_tr)
    gain = model.booster_.feature_importance(importance_type='gain')
    order = np.argsort(gain)[::-1]
    return [Z_tr.columns[i] for i in order[:k]]


def exceeds_any(Z_eval, feats, thresholds):
    """Boolean array: OR over ``feats`` of ``Z_eval[f] >= thresholds[f]`` — the min-max band
    membership test (a point is in a band iff any top-k feature reaches that band's threshold).
    ``thresholds`` maps feature -> a single threshold. Shared by both bands in ``strata_labels``
    here and by the train-fold ood drop in ``fold_setup``, so the exceedance rule has one home."""
    mask = np.zeros(len(Z_eval), dtype=bool)
    for f in feats:
        mask |= Z_eval[f].to_numpy(dtype=float) >= thresholds[f]
    return mask


def strata_labels(Z_eval, feats, thr):
    """Series of 'core'/'border'/'ood' for ``Z_eval`` via OR over ``feats`` (see module docstring)."""
    is_ood = exceeds_any(Z_eval, feats, {f: thr[f][1] for f in feats})
    is_border = exceeds_any(Z_eval, feats, {f: thr[f][0] for f in feats})
    labels = np.where(is_ood, 'ood', np.where(is_border, 'border', 'core'))
    return pd.Series(labels, index=Z_eval.index, name='stratum')


def core_mask(strata):
    """C(x) = 1[stratum == 'core'] -> boolean Series."""
    return (pd.Series(strata) == 'core').rename('C')
