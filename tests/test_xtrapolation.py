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
    fold = prepare_fold(X, y, tr, val, k=1, q_border=0.90, q_ood=0.90, force_feats=['x0'], sides=('upper',))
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
    """With p == 1, ``no_xtra_features == []`` takes different branches inside the vendored
    ``apply_feature_transform``/``fit_derivatives`` than the p > 1 case."""
    rng = np.random.RandomState(0)
    n = 400
    X = pd.DataFrame({'x0': rng.uniform(0, 10, n)})           # single feature: p == 1
    y = pd.Series(2.0 * X['x0'] + rng.normal(0, 0.3, n), name='y')
    tr = X.index[: int(0.8 * n)]
    val = X.index[int(0.8 * n):]
    fold = prepare_fold(X, y, tr, val, k=1, q_border=0.90, q_ood=0.90, force_feats=['x0'], sides=('upper',))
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
    """The served ood value is the midpoint channel of ``bounds``, shaped (n0, n_orders, 3) =
    [lower, upper, middle]. The vendored ``aggregate_bounds`` (helpers.py) defines
    ``middle = (lower + upper) / 2`` for every aggregation method, so this pins the served value
    against a direct ``prediction_bounds`` call on the same support/anchors."""
    from third_party.xtrapolation import DerivativeConfig, ExtrapolationConfig, Xtrapolation

    fold, base, f_lgb = _fold()
    pred = predict_xtrapolation(fold, f_lgb, base)
    is_ood = fold.strata_val.to_numpy() == 'ood'
    assert is_ood.sum() > 0

    # rebuild the corrector's support/anchors independently (same seeded cap, fold and base model)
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


def test_eval_batching_does_not_move_any_served_value(monkeypatch):
    """Batching x0 is a memory knob, not a modelling one: same midpoints, split or whole.

    The corrector batches the beyond-range points because the vendored anchor-weight step
    materializes one dense (n_eval x n_support) matrix. The derivative fit reads only the support
    set and each point's bound comes from its own anchor row, so a batch size of one must reproduce
    a single call exactly.
    """
    import experiments.method.xtrapolation_corrector as xc

    fold, base, f_lgb = _fold()
    is_ood = fold.strata_val.to_numpy() == 'ood'
    assert is_ood.sum() > 2                      # more than one batch at the size set below

    monkeypatch.setattr(xc, 'XTRA_EVAL_BATCH', 10 ** 9)
    whole = xc.predict_xtrapolation(fold, f_lgb, base)
    monkeypatch.setattr(xc, 'XTRA_EVAL_BATCH', 1)
    split = xc.predict_xtrapolation(fold, f_lgb, base)

    assert np.array_equal(whole.to_numpy(), split.to_numpy())
