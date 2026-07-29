"""The synthetic-tail-augmented LGBM, deployed ood-only.

Train one weighted LightGBM on the RAW y scale over real (weight 1) plus synthetic tail rows
(weight < 1). The link enters only the synthetic-label composition inside the generator, where
``g^-1`` keeps every label inside the declared support. Predictions are unclipped, like every other
row in the table. The retrained model is consulted ONLY on the val ood stratum, so core and border
keep the plain base LGBM and RMSE_core == RMSE_border == LGBM by construction. With no injection
(abstention, too few border seeds, zero-gated betas) the row is plain LGBM everywhere.
"""

import numpy as np
import pandas as pd

from experiments.lib.base_lgbm import fit_base_lgbm, predict_lgbm
from experiments.lib.mixture import assemble_mixture
from experiments.method.gam_generator import generate_synthetic_ood
from experiments.method.config import GAM_MAX_SYNTH, RANDOM_STATE
from experiments.method.gam_rules import LinkSpec
from experiments.method.minmax_router import ood_mask


def fit_augmented(fold, smooths, link: LinkSpec, base_model):
    """``(model, Z_syn, y_syn)``: the weighted LGBM fitted on real (weight 1) plus synthetic tail
    rows, and the generator's uncapped synthetic rows. ``model`` is None when nothing was injected.

    The fit uses a deterministic seeded subsample of the synthetic rows that bounds the total
    soft-anchor mass at ``GAM_MAX_SYNTH``.
    """
    Z_syn, y_syn, w_syn = generate_synthetic_ood(fold, smooths, link, base_model)
    y_syn = np.asarray(y_syn, dtype=float)
    if not len(Z_syn):
        return None, Z_syn, y_syn
    Z_fit, y_fit, w_fit = Z_syn, y_syn, np.asarray(w_syn, dtype=float)
    if len(Z_fit) > GAM_MAX_SYNTH:
        sel = np.sort(np.random.default_rng(RANDOM_STATE).choice(len(Z_fit), GAM_MAX_SYNTH,
                                                                 replace=False))
        Z_fit, y_fit, w_fit = Z_fit.iloc[sel].reset_index(drop=True), y_fit[sel], w_fit[sel]

    X_aug = pd.concat([fold.Z_tr, Z_fit], ignore_index=True)
    y_aug = np.concatenate([np.asarray(fold.y_tr, dtype=float), y_fit])
    w_aug = np.concatenate([np.ones(len(fold.Z_tr)), w_fit])
    return fit_base_lgbm(X_aug, pd.Series(y_aug), sample_weight=w_aug), Z_syn, y_syn


def predict_gam(fold, smooths, link: LinkSpec, f_lgb_val, base_model) -> pd.Series:
    """Val prediction Series (indexed like ``fold.Z_val``, name 'gam').

    ``smooths`` = the prior's full ``{(feature, side): SmoothSpec}`` mapping. The routing-only rule
    ``g(E[Y | X_route]) = beta0 + f_route`` is realized ONCE PER ROUTE in ``fold.routes`` (each
    routing feature crossed with each active side), on that route's own border seeds transported
    along its own conditional path, and the blocks are then pooled. Two smooths are never summed
    into one label. ``f_lgb_val`` = the base LGBM's val predictions (served on core and border, and
    everywhere when nothing is injected); ``base_model`` = the fitted base LGBM, consulted for the
    in-range depth-0 conditional anchor at each seed.
    """
    f_lgb = pd.Series(np.asarray(f_lgb_val, dtype=float), index=fold.Z_val.index, name='gam')

    model, _, _ = fit_augmented(fold, smooths, link, base_model)
    if model is None:
        return f_lgb
    pred = predict_lgbm(model, fold.Z_val).rename('gam')

    # ood-only deployment: core & border stay plain LGBM. assemble_mixture both enforces that and
    # asserts no NaN slipped through.
    return assemble_mixture(f_lgb, pred, core_mask=~ood_mask(fold)).rename('gam')
