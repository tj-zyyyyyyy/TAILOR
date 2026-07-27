"""Engression (Shen & Meinshausen, JRSS-B 2025) as a pure row.

The package needs torch float32 tensors and a (n,1) y, and its 'mean' prediction is a Monte-Carlo
average, so the shim owns dtype, shape, thread count and seeding.
"""

import numpy as np
import pandas as pd
import pytest

from experiments.lib.baselines import make_baseline

pytest.importorskip('engression')


def _data(n=300, seed=0, y_scale=1.0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({'x0': rng.uniform(0, 10, n), 'x1': rng.uniform(0, 10, n)})
    y = pd.Series(y_scale * (2.0 * X['x0'] + rng.normal(0, 0.3, n)), name='y')
    return X, y


def _fast():
    """A 20-epoch instance: the pinned 500 epochs are far too slow for a unit test."""
    from experiments.lib.specialists.engression import EngressionEstimator
    from experiments.lib.baselines import SklearnBaseline
    from experiments.lib.config import ENGRESSION_PARAMS, RANDOM_STATE
    params = dict(ENGRESSION_PARAMS, num_epochs=20)
    return SklearnBaseline('engression', EngressionEstimator(params, 100, RANDOM_STATE))


def test_fit_predict_contract():
    X, y = _data()
    pred = _fast().fit(X, y).predict(X.iloc[:11])
    assert isinstance(pred, pd.Series)
    assert list(pred.index) == list(X.iloc[:11].index)
    assert pred.dtype == np.float64
    assert np.isfinite(pred.to_numpy(dtype=float)).all()


def test_determinism_covers_the_monte_carlo_prediction():
    X, y = _data()
    a = _fast().fit(X, y).predict(X).to_numpy(dtype=float)
    b = _fast().fit(X, y).predict(X).to_numpy(dtype=float)
    assert np.array_equal(a, b)


def test_raw_scale_target_is_tracked():
    """standardize=True must un-transform: a 1e6-scale target may not come back near zero."""
    X, y = _data(y_scale=1e6)
    pred = _fast().fit(X, y).predict(X).to_numpy(dtype=float)
    assert abs(pred.mean()) > 0.1 * abs(float(y.mean()))


def test_single_feature_dataset():
    X, y = _data()
    X1 = X[['x0']]
    pred = _fast().fit(X1, y).predict(X1.iloc[:5])
    assert np.isfinite(pred.to_numpy(dtype=float)).all()


def test_pinned_learning_rate_is_the_published_one():
    from experiments.lib.config import ENGRESSION_PARAMS
    assert ENGRESSION_PARAMS['lr'] == 1e-3          # package default 1e-4 is unpublished + underfits
    assert ENGRESSION_PARAMS['standardize'] is True  # required for raw-scale targets


def test_factory_probes_the_optional_dependency(monkeypatch):
    """make_baseline must raise ImportError when the package is absent, so _available() skips the row."""
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'engression':
            raise ImportError('simulated missing engression')
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', fake_import)
    with pytest.raises(ImportError):
        make_baseline('engression')
