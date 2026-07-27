"""The 8 core-preserving correction variants:
{ridge, lineartree} x {direct_y, residual} x {core_border, border_only}.

Core is always f_LGB (assemble_mixture enforces yhat[core] == f_lgb[core]). The correction acts
only on border/ood val points:
- direct_y : specialist predicts y; hard switch to f_ext on non-core (g = 1).
- residual : specialist predicts the OOF LGBM residual; yhat = f_lgb + resid_pred (g = 1).

The fit scope picks which train rows the specialist sees:
- core_border : all train rows (ood already dropped in fold_setup);
- border_only : only the train 'border' rows.

In residual mode the residual target is defined against the model that is actually corrected at
val time, the base LGBM fitted on ALL retained rows. The OOF predictions are therefore computed
once on the full retained fold and then restricted to the fit scope; a scope-local OOF would make
the border_only specialist regress the residual of a border-only learner while its prediction is
added to the full-fold learner.

Specialist predictions are unclipped, matching the pure-fit baseline rows.
"""

from experiments.lib.mixture import assemble_mixture
from experiments.lib.oof import oof_lgb_predictions
from experiments.lib.specialists.linear import RidgeSpecialist
from experiments.lib.specialists.tree import LinearTreeSpecialist
from experiments.method.config import (
    CORRECTION_SPECIALISTS,
    MIN_SCOPE_FIT,
    SCOPES,
)

SPECIALIST_FACTORIES = {'ridge': RidgeSpecialist, 'lineartree': LinearTreeSpecialist}


def _scope_subset(fold, scope):
    """(Z, y) for the specialist fit, restricted to the chosen scope."""
    if scope == 'core_border':
        return fold.Z_tr, fold.y_tr
    if scope == 'border_only':
        idx = fold.Z_tr.index[(fold.strata_tr == 'border').to_numpy()]
        return fold.Z_tr.loc[idx], fold.y_tr.loc[idx]
    raise ValueError(f'unknown scope {scope}')


def scope_oof(fold, scope):
    """OOF f_LGB of the DEPLOYED base model (fitted on all retained rows), restricted to ``scope``.

    One inner CV on the full retained fold, then a row subset, so ``residual`` mode regresses the
    residual of the same learner its prediction is added to at val time.
    """
    idx = _scope_subset(fold, scope)[0].index
    return oof_lgb_predictions(fold.Z_tr, fold.y_tr).loc[idx]


def precompute_shared_fits(fold):
    """Fit the per-fold pieces that ``correct`` cells share, once each, for ``run_xy`` to thread in.

    Returns ``(oof_by_scope, ext_by)``:
    - ``oof_by_scope[scope]`` = the deployed base model's OOF f_LGB restricted to the scope's train
      rows (used by residual), or ``None`` when the scope has too few rows to fit.
    - ``ext_by[spec, scope]`` = the direct-y specialist's val prediction (a function of
      (specialist, scope), used by direct_y), or ``None`` when unfittable. The
      ``core_border`` cell is always fit (even below ``MIN_SCOPE_FIT``) because its subset IS
      (fold.Z_tr, fold.y_tr), so those fits double as the ridge / linear-tree baseline rows.

    Every fit is deterministic (fixed seeds), so consuming these is prediction-identical to letting
    ``correct`` recompute them.
    """
    oof_by_scope, ext_by = {}, {}
    scope_subsets = {scope: _scope_subset(fold, scope) for scope in SCOPES}
    # Residual targets for every scope refer to the same deployed learner. Compute its full-fold
    # OOF predictions once, then restrict that Series to each fittable scope.
    oof_full = oof_lgb_predictions(fold.Z_tr, fold.y_tr)
    for scope in SCOPES:
        Z_s, y_s = scope_subsets[scope]
        fittable = len(Z_s) >= MIN_SCOPE_FIT
        oof_by_scope[scope] = oof_full.loc[Z_s.index] if fittable else None
        for sp in CORRECTION_SPECIALISTS:
            if fittable or scope == 'core_border':
                ext_by[sp, scope] = (SPECIALIST_FACTORIES[sp]()
                                     .fit(Z_s, y_s).predict(fold.Z_val))
            else:
                ext_by[sp, scope] = None
    return oof_by_scope, ext_by


def correct(fold, f_lgb_val, spec_name, mode, scope, oof_lgb_s=None, f_ext_val=None):
    """Return the core-preserving val prediction Series for one (specialist, mode, scope) cell.

    ``oof_lgb_s`` / ``f_ext_val`` are optional precomputed pieces: the deployed base model's OOF
    f_LGB restricted to this scope's train rows (a function of scope only) and the direct-y
    specialist's val prediction (a function of (specialist, scope) only). ``run_xy`` computes each
    once per fold and shares it across the modes that need it; every fit is deterministic (fixed
    seeds), so passing them is prediction-identical to recomputing. ``None`` -> computed here
    (direct callers / tests).
    """
    factory = SPECIALIST_FACTORIES[spec_name]

    Z_s, y_s = _scope_subset(fold, scope)

    if len(Z_s) < MIN_SCOPE_FIT:
        # too few train rows in this scope (e.g. an empty border band on a discrete top feature)
        # -> no correction; yhat = f_LGB everywhere (trivially core-preserving).
        return f_lgb_val.copy()

    if mode == 'direct_y':
        if f_ext_val is None:
            f_ext_val = factory().fit(Z_s, y_s).predict(fold.Z_val)
        return assemble_mixture(f_lgb_val, f_ext_val, fold.core_val, 1.0)

    if mode == 'residual':
        if oof_lgb_s is None:
            oof_lgb_s = scope_oof(fold, scope)
        resid_s = y_s - oof_lgb_s
        resid_pred_val = factory().fit(Z_s, resid_s).predict(fold.Z_val)
        f_ext_val = f_lgb_val + resid_pred_val
        return assemble_mixture(f_lgb_val, f_ext_val, fold.core_val, 1.0)

    raise ValueError(f'unknown mode {mode}')
