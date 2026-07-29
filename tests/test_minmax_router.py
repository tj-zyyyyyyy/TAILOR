"""Benchmark min-max router: top-k selection, thresholds, OR strata.

The routing unit is a route, a ``(feature, side)`` pair, so every threshold map here is keyed by
route. These cases spell ``'upper'`` at each call site; the two-sided composition, the side
validators and the quantile-level direction live in ``tests/test_two_sided.py``.
"""

import numpy as np
import pandas as pd

from experiments.method.minmax_router import (
    core_mask,
    strata_labels,
    top_k_features,
)

UP = ('x0', 'upper')                                       # the single route these frames route on


def _frame(n=300, seed=0):
    rng = np.random.RandomState(seed)
    Z = pd.DataFrame({'x0': rng.uniform(0, 10, n), 'x1': rng.uniform(0, 10, n)})
    y = pd.Series(3.0 * Z['x0'] + rng.normal(0, 0.1, n))   # x0 is y-relevant, x1 irrelevant
    return Z, y


def test_top_k_picks_the_relevant_axis():
    Z, y = _frame()
    assert top_k_features(Z, y, 1) == ['x0']


def test_strata_or_semantics_single_feature():
    Z = pd.DataFrame({'x0': np.arange(100.0)})
    thr = {UP: (80.0, 90.0)}
    s = strata_labels(Z, [UP], thr)
    assert (s == 'ood').sum() == int((Z['x0'] >= thr[UP][1]).sum())
    assert (s == 'core').sum() == int((Z['x0'] < thr[UP][0]).sum())
    assert s.iloc[-1] == 'ood' and s.iloc[0] == 'core'
    assert core_mask(s).sum() == (s == 'core').sum()
    # upper-side bands are closed at each threshold going outward, so 80 is border and 90 is ood
    assert (s.iloc[79], s.iloc[80], s.iloc[89], s.iloc[90]) == ('core', 'border', 'border', 'ood')


def test_strata_or_over_two_features():
    Z = pd.DataFrame({'x0': [0., 0, 100, 0], 'x1': [0., 100, 0, 0]})
    routes = [('x0', 'upper'), ('x1', 'upper')]
    thr = {('x0', 'upper'): (50, 90), ('x1', 'upper'): (50, 90)}
    s = strata_labels(Z, routes, thr)
    assert s.iloc[1] == 'ood' and s.iloc[2] == 'ood'   # OR: high on either axis -> ood
    assert s.iloc[3] == 'core'
