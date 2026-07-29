"""Registry contract for the pure-fit baselines (lib.baselines): every available factory
fits/predicts an index-aligned Series, predictions are UNCLIPPED, and the deterministic
training-row cap is honored. Rows whose optional dep is missing are skipped, not failed."""

import numpy as np
import pandas as pd
import pytest

from experiments.lib.baselines import BASELINE_REGISTRY, SklearnBaseline, make_baseline


def _data(n=150, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({'x0': rng.uniform(0, 10, n), 'x1': rng.uniform(0, 10, n),
                      'x2': rng.normal(0, 1, n)})
    y = pd.Series(2.0 * X['x0'] + rng.normal(0, 0.3, n), name='y')
    return X, y


def _available(name):
    try:
        make_baseline(name)
        return True
    except ImportError:
        return False


AVAILABLE = [n for n in sorted(BASELINE_REGISTRY) if _available(n)]


def test_gam_name_is_reserved():
    assert 'gam' not in BASELINE_REGISTRY


@pytest.mark.parametrize('name', AVAILABLE)
def test_registry_fit_predict_contract(name):
    X, y = _data()
    X_val = X.iloc[:17]
    pred = make_baseline(name).fit(X, y).predict(X_val)
    assert isinstance(pred, pd.Series)
    assert list(pred.index) == list(X_val.index)
    assert np.isfinite(pred.to_numpy(dtype=float)).all()


def test_baselines_are_unclipped():
    # a linear trend evaluated beyond the train x-range must exceed the train y-range
    X, y = _data()
    X_ood = pd.DataFrame({'x0': [25.0], 'x1': [5.0], 'x2': [0.0]})
    pred = make_baseline('ridge').fit(X, y).predict(X_ood)
    assert float(pred.iloc[0]) > float(y.max())


class _Recorder:
    """Minimal sklearn-style estimator that records what it was fit on."""

    def fit(self, X, y):
        self.X_fit_ = np.asarray(X, dtype=float)
        return self

    def predict(self, X):
        return np.zeros(len(X))


def test_row_cap_is_honored_and_deterministic():
    X, y = _data(n=80)
    a = SklearnBaseline('rec', _Recorder(), max_train_rows=30).fit(X, y)
    b = SklearnBaseline('rec', _Recorder(), max_train_rows=30).fit(X, y)
    assert a.model_.X_fit_.shape[0] == 30
    assert np.array_equal(a.model_.X_fit_, b.model_.X_fit_)       # same seed => same subsample
    # a different name draws a different (still deterministic) subsample
    c = SklearnBaseline('other', _Recorder(), max_train_rows=30).fit(X, y)
    assert not np.array_equal(a.model_.X_fit_, c.model_.X_fit_)
    # no cap / under the cap => the full fit scope
    d = SklearnBaseline('rec', _Recorder()).fit(X, y)
    assert d.model_.X_fit_.shape[0] == len(X)


def test_row_cap_accepts_a_feature_dependent_callable():
    X, y = _data(n=80)
    m = SklearnBaseline('rec', _Recorder(), max_train_rows=lambda p: 10 * p).fit(X, y)
    assert m.model_.X_fit_.shape[0] == 10 * X.shape[1]
