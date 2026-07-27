"""Tests for the benchmark min-max router: top-k selection, thresholds, OR strata."""

import numpy as np
import pandas as pd

from experiments.method.minmax_router import (
    core_mask,
    strata_labels,
    top_k_features,
)


def _frame(n=300, seed=0):
    rng = np.random.RandomState(seed)
    Z = pd.DataFrame({'x0': rng.uniform(0, 10, n), 'x1': rng.uniform(0, 10, n)})
    y = pd.Series(3.0 * Z['x0'] + rng.normal(0, 0.1, n))   # x0 is the y-relevant axis, x1 irrelevant
    return Z, y


def test_top_k_picks_the_relevant_axis():
    Z, y = _frame()
    assert top_k_features(Z, y, 1) == ['x0']


def test_strata_or_semantics_single_feature():
    Z = pd.DataFrame({'x0': np.arange(100.0)})
    thr = {'x0': (80.0, 90.0)}
    s = strata_labels(Z, ['x0'], thr)
    assert (s == 'ood').sum() == int((Z['x0'] >= thr['x0'][1]).sum())
    assert (s == 'core').sum() == int((Z['x0'] < thr['x0'][0]).sum())
    assert s.iloc[-1] == 'ood' and s.iloc[0] == 'core'
    assert core_mask(s).sum() == (s == 'core').sum()


def test_strata_or_over_two_features():
    Z = pd.DataFrame({'x0': [0., 0, 100, 0], 'x1': [0., 100, 0, 0]})
    thr = {'x0': (50, 90), 'x1': (50, 90)}
    s = strata_labels(Z, ['x0', 'x1'], thr)
    assert s.iloc[1] == 'ood' and s.iloc[2] == 'ood'   # OR: high on either axis -> ood
    assert s.iloc[3] == 'core'
