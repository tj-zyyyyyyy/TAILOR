"""Run one dataset under the merged k-fold min-max protocol.

Per fold: prepare_fold (min-max strata; train = core+border) -> fit base LGBM and the pure-row
baselines (lib.baselines registry; UNCLIPPED, fit on the retained train fold, predict every val
row) on train, predict val; run the 8 correction variants; bucket val squared errors by stratum
('core'/'border'/'ood' end-to-end). Squared errors are pooled across folds, then reduced via
build_table1_subset.

Shared fits (prediction-identical, deterministic seeds): the scope-level OOF f_LGB and each
(specialist, scope) direct-y fit are computed once per fold and passed into ``correct``. No row's
predictions are clipped, so every model in the table is compared under the same envelope; the
baseline rows are nonetheless fitted independently via the registry (no core-preservation).
"""

import warnings
from collections.abc import MutableMapping

import numpy as np

from experiments.lib.base_lgbm import fit_base_lgbm, predict_lgbm
from experiments.lib.baselines import BASELINE_REGISTRY, make_baseline
from experiments.lib.data import load_raw_features, lookup_dataset
from experiments.lib.evaluation.aggregation import STRATA, build_table1_subset
from experiments.lib.evaluation.metrics import squared_errors
from experiments.lib.splits import kfold_indices
from experiments.method.config import (
    BASELINES,
    CORRECTION_SPECIALISTS,
    CV_SPLITS,
    K_DEFAULT,
    MIN_ROWS,
    MODES,
    Q_BORDER,
    Q_OOD,
    RANDOM_STATE,
    ROUTED_ROWS,
    SCOPES,
)
from experiments.method.correctors import correct, precompute_shared_fits
from experiments.method.fold_setup import prepare_fold
from experiments.method.gam_corrector import predict_gam
from experiments.method.gam_generator import set_instrument_context

# Routed rows: opt-in rows that need the fold + base model, so they cannot be registry baselines.
# Imported lazily inside the callable so a missing optional dep drops the row, not the dataset.
def _routed_xtrapolation(fold, f_lgb_val, base_model):
    from experiments.method.xtrapolation_corrector import predict_xtrapolation
    return predict_xtrapolation(fold, f_lgb_val, base_model)


ROUTED_PREDICTORS = {'xtrapolation': _routed_xtrapolation}

# A name added to ROUTED_ROWS (method/config.py) without a matching ROUTED_PREDICTORS entry (or
# vice versa) passes CLI validation (run_benchmark.py checks against ROUTED_ROWS) and then silently
# drops the row on every dataset with a KeyError inside the fold loop's try/except -- so the
# mismatch surfaces as a missing row, not an error. Catch it at import time instead. Both sets must
# also stay disjoint from BASELINE_REGISTRY: a routed row cannot double as a registry row (the
# analogous precedent is lib.baselines.py's ``assert 'gam' not in BASELINE_REGISTRY``).
assert set(ROUTED_ROWS) == set(ROUTED_PREDICTORS), \
    f'ROUTED_ROWS {sorted(ROUTED_ROWS)} != ROUTED_PREDICTORS {sorted(ROUTED_PREDICTORS)}'
assert set(ROUTED_ROWS).isdisjoint(BASELINE_REGISTRY), \
    f'routed row(s) {sorted(set(ROUTED_ROWS) & set(BASELINE_REGISTRY))} also in BASELINE_REGISTRY'


def model_names(include_gam=False, extra_baselines=(), routed=()):
    names = list(BASELINES) + list(extra_baselines)
    names += [f'{sp}_{mode}_{scope}'
              for sp in CORRECTION_SPECIALISTS for mode in MODES for scope in SCOPES]
    names += list(routed)
    if include_gam:
        names.append('gam')                                       # only when a prior is supplied
    return names


def run_xy(X, y, *, dataset_key, dataset_label, k=K_DEFAULT, q_border=Q_BORDER, q_ood=Q_OOD,
           n_splits=CV_SPLITS, random_state=RANDOM_STATE, route_feature=None,
           extra_baselines=(), gam_prior=None, gam_only=False, only=None,
           run_diagnostics=None):
    """Run the merged k-fold min-max protocol on an in-memory (X, y) and return the Table-1 subset.

    Real datasets reach this via run_dataset; the test DGPs call it directly.
    ``route_feature`` pins the routing axis (e.g. 'x0') instead of leak-safe top-k
    selection; None -> auto (real data). ``gam_prior`` (a GAMPrior) enables the ood-only ``gam``
    row; None -> off -> byte-identical 11-row table. ``extra_baselines`` adds pure-row baselines
    from the lib.baselines registry to a full run. ``only`` (a tuple of registry names, and/or
    'gam', and/or ROUTED_ROWS entries such as 'xtrapolation') skips the default baseline/corrector
    rows and returns just {lgbm, *only} — the folds and base LGBM are identical to a full run, so
    run_benchmark can splice the fresh rows into an existing baseline table. ``gam_only=True`` is
    shorthand for ``only=('gam',)``. When ``run_diagnostics`` is a mutable mapping, routed-model
    diagnostics are appended by model and fold without changing prediction or aggregation.
    """
    include_gam = gam_prior is not None
    if run_diagnostics is not None and not isinstance(run_diagnostics, MutableMapping):
        raise TypeError('run_diagnostics must be a mutable mapping or None')
    if gam_only and not include_gam:
        raise ValueError('gam_only=True requires a gam_prior')
    if gam_only:
        only = ('gam',)
    if only is not None:
        only = tuple(only)
        bad = sorted(set(only) - {'gam'} - set(ROUTED_ROWS) - set(BASELINE_REGISTRY))
        if bad:
            raise ValueError(f'unknown only-row(s) {bad}; valid: gam + {sorted(ROUTED_ROWS)} + '
                             f'{sorted(BASELINE_REGISTRY)}')
        if 'gam' in only and not include_gam:
            raise ValueError("only containing 'gam' requires a gam_prior")
        include_gam = 'gam' in only
        models = ['lgbm', *only]
        registry_rows = [m for m in only if m in BASELINE_REGISTRY]
        routed_rows = [m for m in only if m in ROUTED_ROWS]
    else:
        models = model_names(include_gam=include_gam, extra_baselines=extra_baselines)
        registry_rows = [m for m in BASELINES if m != 'lgbm'] + list(extra_baselines)
        routed_rows = []
    pooled = {m: {st: [] for st in STRATA} for m in models}
    dropped = set()                       # registry rows that failed (missing dep / fit error)
    force_feats = None if route_feature is None else [route_feature]

    for fold_i, (tr_idx, val_idx) in enumerate(kfold_indices(X, n_splits, random_state)):
        fold = prepare_fold(X, y, tr_idx, val_idx, k, q_border, q_ood, force_feats=force_feats)
        if run_diagnostics is not None:
            run_diagnostics.setdefault('preprocessing', []).append({
                'fold': int(fold_i),
                'retained_train_rows': int(len(fold.Z_tr)),
                **fold.preprocessing,
            })
        base_model = fit_base_lgbm(fold.Z_tr, fold.y_tr)
        f_lgb_val = predict_lgbm(base_model, fold.Z_val)

        preds = {'lgbm': f_lgb_val}
        for name in registry_rows:
            if name in dropped:
                continue
            try:
                preds[name] = make_baseline(name).fit(fold.Z_tr, fold.y_tr).predict(fold.Z_val)
            except Exception as exc:  # noqa: BLE001  (drop the row, never the dataset)
                dropped.add(name)
                warnings.warn(f'{dataset_key}: baseline {name!r} dropped '
                              f'({type(exc).__name__}: {exc})')
        for name in routed_rows:
            if name in dropped:
                continue
            try:
                preds[name] = ROUTED_PREDICTORS[name](fold, f_lgb_val, base_model)
                if run_diagnostics is not None:
                    model_diagnostics = preds[name].attrs.get(
                        f'{name}_locpol_diagnostics'
                    )
                    if model_diagnostics is not None:
                        run_diagnostics.setdefault(name, []).append({
                            'fold': int(fold_i),
                            'retained_train_rows': int(len(fold.Z_tr)),
                            'route_features': [str(feature) for feature in fold.feats],
                            **model_diagnostics,
                        })
            except Exception as exc:  # noqa: BLE001  (drop the row, never the dataset)
                dropped.add(name)
                warnings.warn(f'{dataset_key}: routed row {name!r} dropped '
                              f'({type(exc).__name__}: {exc})')
        if only is None:
            # Shared fits (once per fold): the scope-level OOF f_LGB and each (specialist, scope)
            # direct-y fit, consumed by the 8 correction variants.
            oof_by_scope, ext_by = precompute_shared_fits(fold)
            for sp in CORRECTION_SPECIALISTS:
                for mode in MODES:
                    for scope in SCOPES:
                        preds[f'{sp}_{mode}_{scope}'] = correct(
                            fold, f_lgb_val, sp, mode, scope,
                            oof_lgb_s=oof_by_scope[scope], f_ext_val=ext_by[sp, scope])

        if include_gam:
            # Per-route-feature realization (g(E[Y | X_route]) = beta0 + f_route, applied once per
            # feature in fold.feats); non-routing rules stay dormant. A rule that abstains
            # (direction=0 / gate veto) is expected behavior => that feature contributes nothing;
            # only a MISSING rule for a routing feature signals a prior/feature-name mismatch.
            for route_feat in fold.feats:
                if gam_prior.smooth_for(route_feat) is None:
                    warnings.warn(f'{dataset_key}: gam prior has no rule for routing feature '
                                  f'{route_feat!r} — that feature injects nothing on this fold '
                                  f'(check the prior feature names)')
            set_instrument_context(dataset_key, fold_i)      # inert unless TAILOR_INSTRUMENT is set
            preds['gam'] = predict_gam(fold, gam_prior.smooths, gam_prior.link, f_lgb_val,
                                       base_model)

        strata = fold.strata_val.reindex(fold.y_val.index)   # same alignment for every model
        for m, yhat in preds.items():
            se = squared_errors(fold.y_val, yhat)
            for st in STRATA:
                pooled[m][st].append(se[strata == st].to_numpy())

    pooled = {m: {b: (np.concatenate(v) if v else np.array([])) for b, v in d.items()}
              for m, d in pooled.items() if m not in dropped}   # a dropped row emits no partials
    return build_table1_subset(pooled, dataset_key=dataset_key, dataset_label=dataset_label)


def run_dataset(key, k=K_DEFAULT, q_border=Q_BORDER, q_ood=Q_OOD, n_splits=CV_SPLITS,
                random_state=RANDOM_STATE, extra_baselines=(), gam_prior=None, gam_only=False,
                only=None):
    X, y = load_raw_features(key)
    if len(X) < MIN_ROWS:
        raise ValueError(f'only {len(X)} usable rows (< MIN_ROWS={MIN_ROWS})')
    return run_xy(X, y, dataset_key=key, dataset_label=lookup_dataset(key)['label'],
                  k=k, q_border=q_border, q_ood=q_ood, n_splits=n_splits, random_state=random_state,
                  extra_baselines=extra_baselines, gam_prior=gam_prior, gam_only=gam_only, only=only)
