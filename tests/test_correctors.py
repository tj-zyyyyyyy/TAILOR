"""Tests for the benchmark correctors + fold setup: core-preservation across all variants,
leak-safe thresholds (val points beyond the train range land in 'ood')."""

import numpy as np
import pandas as pd

from experiments.lib.base_lgbm import fit_base_lgbm, predict_lgbm
from experiments.method.config import CORRECTION_SPECIALISTS, MODES, SCOPES
from experiments.method.correctors import correct
from experiments.method.fold_setup import prepare_fold


def _data(n=400, seed=1):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({'x0': rng.uniform(0, 10, n), 'x1': rng.uniform(0, 10, n)})
    y = pd.Series(2.0 * X['x0'] + rng.normal(0, 0.5, n))
    return X, y


def test_thresholds_are_train_only_val_beyond_range_is_ood():
    X, y = _data()
    # put the largest x0 values in the validation fold -> they exceed the train range -> ood
    order = X['x0'].sort_values().index
    tr, val = order[:320], order[320:]
    fold = prepare_fold(X, y, tr, val, k=1, q_border=0.80, q_ood=0.90)
    assert fold.feats == ['x0']
    assert (fold.strata_val == 'ood').sum() > 0          # the held-out top tail is ood
    # train has no ood rows (they were dropped)
    assert (fold.strata_tr == 'ood').sum() == 0


def test_all_correctors_are_core_preserving():
    X, y = _data()
    tr, val = X.index[:300], X.index[300:]
    fold = prepare_fold(X, y, tr, val, k=1, q_border=0.80, q_ood=0.90)
    f_lgb_val = predict_lgbm(fit_base_lgbm(fold.Z_tr, fold.y_tr), fold.Z_val)
    core = fold.core_val.to_numpy()
    for sp in CORRECTION_SPECIALISTS:
        for mode in MODES:
            for scope in SCOPES:
                yhat = correct(fold, f_lgb_val, sp, mode, scope)
                assert yhat.notna().all(), (sp, mode, scope)
                assert np.allclose(yhat.to_numpy()[core], f_lgb_val.to_numpy()[core], atol=1e-8), \
                    (sp, mode, scope)


def test_residual_mode_adds_correction_off_core():
    X, y = _data()
    tr, val = X.index[:300], X.index[300:]
    fold = prepare_fold(X, y, tr, val, k=1, q_border=0.80, q_ood=0.90)
    f_lgb_val = predict_lgbm(fit_base_lgbm(fold.Z_tr, fold.y_tr), fold.Z_val)
    yhat = correct(fold, f_lgb_val, 'ridge', 'residual', 'core_border')
    noncore = ~fold.core_val.to_numpy()
    # residual mode changes at least some non-core predictions away from f_lgb
    assert not np.allclose(yhat.to_numpy()[noncore], f_lgb_val.to_numpy()[noncore])


def test_scope_oof_is_the_deployed_base_models_oof_restricted():
    """The residual target must be defined against the model that is corrected at val time, the base
    LGBM on ALL retained rows. So scope_oof is the full-fold OOF row-subset, not a scope-local fit."""
    from experiments.lib.oof import oof_lgb_predictions
    from experiments.method.correctors import _scope_subset, scope_oof

    X, y = _data()
    tr, val = X.index[:300], X.index[300:]
    fold = prepare_fold(X, y, tr, val, k=1, q_border=0.80, q_ood=0.90)
    oof_full = oof_lgb_predictions(fold.Z_tr, fold.y_tr)
    for scope in SCOPES:
        idx = _scope_subset(fold, scope)[0].index
        got = scope_oof(fold, scope)
        assert list(got.index) == list(idx)
        assert np.allclose(got.to_numpy(), oof_full.loc[idx].to_numpy(), atol=0.0)
    # and the border subset is a strict subset, so the two scopes are not trivially the same rows
    assert len(_scope_subset(fold, 'border_only')[0]) < len(fold.Z_tr)


def test_precomputed_shared_fits_are_prediction_identical():
    """run_xy's shared fits (scope-level OOF f_LGB, (specialist, scope) direct-y prediction) must
    reproduce correct()'s self-computed outputs exactly — the fits are deterministic."""
    from experiments.method.correctors import SPECIALIST_FACTORIES, _scope_subset, scope_oof

    X, y = _data()
    tr, val = X.index[:300], X.index[300:]
    fold = prepare_fold(X, y, tr, val, k=1, q_border=0.80, q_ood=0.90)
    f_lgb_val = predict_lgbm(fit_base_lgbm(fold.Z_tr, fold.y_tr), fold.Z_val)
    for sp in CORRECTION_SPECIALISTS:
        for scope in SCOPES:
            Z_s, y_s = _scope_subset(fold, scope)
            oof_lgb_s = scope_oof(fold, scope)
            f_ext_val = SPECIALIST_FACTORIES[sp]().fit(Z_s, y_s).predict(fold.Z_val)
            for mode in MODES:
                a = correct(fold, f_lgb_val, sp, mode, scope)
                b = correct(fold, f_lgb_val, sp, mode, scope,
                            oof_lgb_s=oof_lgb_s, f_ext_val=f_ext_val)
                assert np.allclose(a.to_numpy(), b.to_numpy(), atol=0.0), (sp, mode, scope)


def test_precomputed_shared_fits_compute_full_oof_once(monkeypatch):
    """Both scope subsets must reuse one full-retained-fold OOF computation."""
    import experiments.method.correctors as correctors

    X, y = _data()
    tr, val = X.index[:300], X.index[300:]
    fold = prepare_fold(X, y, tr, val, k=1, q_border=0.80, q_ood=0.90)
    calls = []

    def fake_oof(Z, target):
        calls.append((Z.index.copy(), target.index.copy()))
        return pd.Series(np.arange(len(Z), dtype=float), index=Z.index)

    class FakeSpecialist:
        def fit(self, Z, target):
            return self

        def predict(self, Z):
            return pd.Series(0.0, index=Z.index)

    monkeypatch.setattr(correctors, 'oof_lgb_predictions', fake_oof)
    monkeypatch.setattr(
        correctors,
        'SPECIALIST_FACTORIES',
        {name: FakeSpecialist for name in CORRECTION_SPECIALISTS},
    )

    oof_by_scope, _ = correctors.precompute_shared_fits(fold)

    assert len(calls) == 1
    assert calls[0][0].equals(fold.Z_tr.index)
    assert calls[0][1].equals(fold.y_tr.index)
    for scope in SCOPES:
        idx = correctors._scope_subset(fold, scope)[0].index
        assert oof_by_scope[scope].equals(
            pd.Series(np.arange(len(fold.Z_tr), dtype=float), index=fold.Z_tr.index).loc[idx]
        )
