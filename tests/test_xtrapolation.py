"""Xtrapolation (Pfister & Buhlmann, to appear JMLR) as an OOD-only routed row.

Contract: core and border are identically the base LightGBM, no OOD rows means exactly the base
LightGBM, and the row is deterministic.
"""

import numpy as np
import pandas as pd
import pytest

from experiments.lib.base_lgbm import fit_base_lgbm, predict_lgbm
from experiments.lib.baselines import cap_rows
from experiments.method.config import XTRA_DERIV, XTRA_EXTRA, XTRA_MAX_TRAIN_ROWS, XTRA_ORDERS
from experiments.method.fold_setup import prepare_fold

pytest.importorskip('adaXT')

from experiments.method.xtrapolation_corrector import predict_xtrapolation  # noqa: E402


def _fold(n=400, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({'x0': rng.uniform(0, 10, n), 'x1': rng.uniform(0, 10, n)})
    y = pd.Series(2.0 * X['x0'] + rng.normal(0, 0.3, n), name='y')
    tr = X.index[: int(0.8 * n)]
    val = X.index[int(0.8 * n):]
    fold = prepare_fold(X, y, tr, val, k=1, q_border=0.90, q_ood=0.90, force_feats=['x0'])
    base = fit_base_lgbm(fold.Z_tr, fold.y_tr)
    return fold, base, predict_lgbm(base, fold.Z_val)


def test_core_and_border_are_exactly_the_base_lgbm():
    fold, base, f_lgb = _fold()
    pred = predict_xtrapolation(fold, f_lgb, base)
    not_ood = fold.strata_val.to_numpy() != 'ood'
    assert (fold.strata_val == 'border').sum() > 0    # the fixture must actually exercise border
    assert np.array_equal(pred.to_numpy()[not_ood], f_lgb.to_numpy()[not_ood])


def test_ood_rows_are_actually_changed():
    fold, base, f_lgb = _fold()
    pred = predict_xtrapolation(fold, f_lgb, base)
    ood = fold.strata_val.to_numpy() == 'ood'
    assert ood.sum() > 0                                  # the fixture must produce an OOD stratum
    assert not np.allclose(pred.to_numpy()[ood], f_lgb.to_numpy()[ood])


def test_no_ood_rows_returns_the_base_lgbm_unchanged():
    fold, base, f_lgb = _fold()
    empty = fold._replace(strata_val=pd.Series('core', index=fold.Z_val.index))
    pred = predict_xtrapolation(empty, f_lgb, base)
    assert np.array_equal(pred.to_numpy(), f_lgb.to_numpy())


def test_determinism():
    fold, base, f_lgb = _fold()
    a = predict_xtrapolation(fold, f_lgb, base).to_numpy()
    b = predict_xtrapolation(fold, f_lgb, base).to_numpy()
    assert np.array_equal(a, b)


def test_prediction_is_finite_and_indexed():
    fold, base, f_lgb = _fold()
    pred = predict_xtrapolation(fold, f_lgb, base)
    assert isinstance(pred, pd.Series)
    assert list(pred.index) == list(fold.Z_val.index)
    assert np.isfinite(pred.to_numpy(dtype=float)).all()


def test_p_equals_1_does_not_break():
    """p == 1 occurs in 7 of the 51 datasets; ``no_xtra_features == []`` takes different branches
    inside the vendored ``apply_feature_transform``/``fit_derivatives`` than the p > 1 case above,
    so this is a distinct code path, not just a smaller instance of the other tests."""
    rng = np.random.RandomState(0)
    n = 400
    X = pd.DataFrame({'x0': rng.uniform(0, 10, n)})           # single feature: p == 1
    y = pd.Series(2.0 * X['x0'] + rng.normal(0, 0.3, n), name='y')
    tr = X.index[: int(0.8 * n)]
    val = X.index[int(0.8 * n):]
    fold = prepare_fold(X, y, tr, val, k=1, q_border=0.90, q_ood=0.90, force_feats=['x0'])
    base = fit_base_lgbm(fold.Z_tr, fold.y_tr)
    f_lgb = predict_lgbm(base, fold.Z_val)

    pred = predict_xtrapolation(fold, f_lgb, base)

    ood = fold.strata_val.to_numpy() == 'ood'
    not_ood = ~ood
    assert ood.sum() > 0
    assert np.isfinite(pred.to_numpy(dtype=float)).all()
    assert np.array_equal(pred.to_numpy()[not_ood], f_lgb.to_numpy()[not_ood])
    assert not np.allclose(pred.to_numpy()[ood], f_lgb.to_numpy()[ood])


def test_served_value_is_the_midpoint_channel():
    """Pin the served channel. ``bounds`` is (n0, n_orders, 3) = [lower, upper, middle], and
    nothing else in this file stops a regression from serving ``bounds[:, 0, 2]`` (the intended
    midpoint) to ``bounds[:, 0, 0]`` (the lower bound) -- all six other tests here would still
    pass, since they only check shape/determinism/finiteness/core-preservation, never the actual
    value against an independent computation. The vendored ``aggregate_bounds`` (helpers.py)
    defines ``middle = (lower + upper) / 2`` for every aggregation method, so that mean is a
    behavioural pin: call ``prediction_bounds`` directly on the same support/anchors the corrector
    builds, and check the corrector's ood output against the mean of the lower/upper channels."""
    from third_party.xtrapolation import DerivativeConfig, ExtrapolationConfig, Xtrapolation

    fold, base, f_lgb = _fold()
    pred = predict_xtrapolation(fold, f_lgb, base)
    is_ood = fold.strata_val.to_numpy() == 'ood'
    assert is_ood.sum() > 0

    # Reproduce the corrector's support/anchor construction independently (same deterministic
    # seeded cap + fold/base model), then call prediction_bounds directly.
    X_sup, _ = cap_rows(fold.Z_tr, fold.y_tr, XTRA_MAX_TRAIN_ROWS, 'xtrapolation')
    fval = np.asarray(predict_lgbm(base, X_sup), dtype=float).reshape(-1, 1)
    routing = set(fold.feats)
    no_xtra = [i for i, c in enumerate(fold.Z_tr.columns) if c not in routing]
    xtra = Xtrapolation(orders=list(XTRA_ORDERS), deriv_config=DerivativeConfig(**XTRA_DERIV),
                        extra_config=ExtrapolationConfig(**XTRA_EXTRA))
    x0 = fold.Z_val.loc[is_ood, list(fold.Z_tr.columns)].to_numpy(dtype=float)
    bounds = xtra.prediction_bounds(X_sup.to_numpy(dtype=float), fval, x0=x0,
                                    no_xtra_features=no_xtra)
    expected_mid = (bounds[:, 0, 0] + bounds[:, 0, 1]) / 2.0

    assert np.allclose(pred.to_numpy()[is_ood], expected_mid)
