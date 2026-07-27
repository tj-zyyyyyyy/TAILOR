"""RERF (Zhang, Nettleton & Zhu 2017): Lasso for the global trend, RF on its residual.

The Lasso penalty is applied on a fit-scope-standardized y (glmnet's gaussian convention), so
the pinned alpha means the same thing on a 1e-2-scale and a 1e6-scale target.
"""

import numpy as np
import pandas as pd

from experiments.lib.baselines import make_baseline
from experiments.lib.specialists.rerf import RERFSpecialist


def _data(n=200, seed=0, y_scale=1.0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({'x0': rng.uniform(0, 10, n), 'x1': rng.uniform(0, 10, n),
                      'x2': rng.normal(0, 1, n)})
    y = pd.Series(y_scale * (2.0 * X['x0'] + rng.normal(0, 0.3, n)), name='y')
    return X, y


def test_prediction_is_the_two_stage_sum():
    X, y = _data()
    m = RERFSpecialist().fit(X, y)
    lin = m.lasso_.predict(X.to_numpy(dtype=float))
    rf = m.rf_.predict(X.to_numpy(dtype=float))
    expected = (lin + rf) * m.y_sd_ + m.y_mu_
    assert np.allclose(m.predict(X).to_numpy(dtype=float), expected)


def test_scale_equivariance():
    """y -> a*y + b must map predictions to a*pred + b: the whole point of in-scope standardization."""
    X, y = _data()
    p1 = RERFSpecialist().fit(X, y).predict(X).to_numpy(dtype=float)
    p2 = RERFSpecialist().fit(X, 1e6 * y + 5.0).predict(X).to_numpy(dtype=float)
    assert np.allclose(p2, 1e6 * p1 + 5.0, rtol=1e-9)


def test_lasso_stage_is_not_degenerate_at_the_pinned_alpha():
    """A pinned alpha that zeroes nothing (OLS) or everything (plain RF) would void the method.
    At the pinned alpha the fixture's coefficients are [0.3455, 0., 0.] -- neither direction is
    a no-op, so both must be checked (the second assert alone would pass even if the alpha were
    so small that nothing was ever zeroed, i.e. plain OLS)."""
    X, y = _data()
    coef = RERFSpecialist().fit(X, y).lasso_.coef_
    assert np.any(coef != 0.0)                      # not plain RF (everything zeroed)
    assert np.any(coef == 0.0)                       # not plain OLS (nothing zeroed)


def test_single_feature_dataset():
    X, y = _data()
    X1 = X[['x0']]
    pred = RERFSpecialist().fit(X1, y).predict(X1.iloc[:5])
    assert isinstance(pred, pd.Series) and np.isfinite(pred.to_numpy(dtype=float)).all()


def test_registry_row_is_unclipped_and_extrapolates():
    X, y = _data()
    X_ood = pd.DataFrame({'x0': [40.0], 'x1': [5.0], 'x2': [0.0]})
    pred = make_baseline('rerf').fit(X, y).predict(X_ood)
    assert float(pred.iloc[0]) > float(y.max())     # the Lasso term carries the trend outward


def test_determinism():
    X, y = _data()
    a = make_baseline('rerf').fit(X, y).predict(X).to_numpy(dtype=float)
    b = make_baseline('rerf').fit(X, y).predict(X).to_numpy(dtype=float)
    assert np.array_equal(a, b)
