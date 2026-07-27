"""The synthetic-tail-augmented LGBM, deployed ood-only.

Train one weighted LightGBM on the RAW y scale over real (weight 1) plus synthetic tail rows
(weight < 1). The link enters only the synthetic-label composition inside the generator, where
``g^-1`` already keeps every label inside the declared support. Predictions are reported
unclipped, like every other row in the table. The retrained model is consulted ONLY on the val ood
stratum, so core and border keep the plain base LGBM and RMSE_core == RMSE_border == LGBM by
construction. No injection (abstention, too few border seeds, zero-gated betas) means exact plain
LGBM everywhere.
"""

import numpy as np
import pandas as pd

from experiments.lib.base_lgbm import fit_base_lgbm, predict_lgbm
from experiments.lib.mixture import assemble_mixture
from experiments.method.gam_generator import generate_synthetic_ood
from experiments.method.config import GAM_MAX_SYNTH, RANDOM_STATE
from experiments.method.gam_rules import LinkSpec


def predict_gam(fold, smooths, link: LinkSpec, f_lgb_val, base_model) -> pd.Series:
    """Val prediction Series (indexed like ``fold.Z_val``, name 'gam').

    ``smooths`` = the prior's full ``{feature: SmoothSpec}`` mapping. The routing-only rule
    ``g(E[Y | X_route]) = beta0 + f_route`` is realized ONCE PER routing feature in ``fold.feats``,
    each on its own border seeds transported jointly along its own conditional path; the blocks are
    then pooled. Two smooths are never summed into a single label, so this is not a joint additive
    surface over several features. ``f_lgb_val`` = the base LGBM's val predictions (served on core
    and border, and everywhere when nothing is injected); ``base_model`` = the fitted base LGBM,
    consulted for the in-range depth-0 conditional anchor at each seed.
    """
    f_lgb = pd.Series(np.asarray(f_lgb_val, dtype=float), index=fold.Z_val.index, name='gam')

    Z_syn, y_syn, w_syn = generate_synthetic_ood(fold, smooths, link, base_model)
    if not len(Z_syn):
        return f_lgb
    y_syn = np.asarray(y_syn, dtype=float)
    w_syn = np.asarray(w_syn, dtype=float)
    if len(Z_syn) > GAM_MAX_SYNTH:                       # bound the total soft-anchor mass (seeded)
        sel = np.sort(np.random.default_rng(RANDOM_STATE).choice(len(Z_syn), GAM_MAX_SYNTH, replace=False))
        Z_syn, y_syn, w_syn = Z_syn.iloc[sel].reset_index(drop=True), y_syn[sel], w_syn[sel]

    X_aug = pd.concat([fold.Z_tr, Z_syn], ignore_index=True)
    y_aug = np.concatenate([np.asarray(fold.y_tr, dtype=float), y_syn])
    w_aug = np.concatenate([np.ones(len(fold.Z_tr)), w_syn])
    model = fit_base_lgbm(X_aug, pd.Series(y_aug), sample_weight=w_aug)
    pred = predict_lgbm(model, fold.Z_val).rename('gam')

    # ood-only deployment: core & border stay plain LGBM. assemble_mixture (core_mask = NOT ood,
    # gate = 1) both enforces that and asserts no NaN slipped through / core+border == LGBM exactly.
    not_ood = pd.Series(fold.strata_val.to_numpy() != 'ood', index=fold.Z_val.index)
    return assemble_mixture(f_lgb, pred, core_mask=not_ood, gate_weight=1.0).rename('gam')
