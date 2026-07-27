"""Tests for the shared lib primitives: mixture, metrics, aggregation."""

import numpy as np
import pandas as pd

from experiments.lib.evaluation.aggregation import build_table1_subset
from experiments.lib.evaluation.metrics import rmse_from_pooled_sq
from experiments.lib.mixture import assemble_mixture


def test_assemble_mixture_core_preserved_and_blended():
    idx = pd.RangeIndex(6)
    f_lgb = pd.Series(np.arange(6, dtype=float), index=idx)
    f_ext = pd.Series(np.full(6, 100.0), index=idx)
    core = pd.Series([True, True, True, False, False, False], index=idx)
    yhat = assemble_mixture(f_lgb, f_ext, core, pd.Series(0.5, index=idx))
    assert np.allclose(yhat[core], f_lgb[core])                 # core untouched
    assert np.allclose(yhat[~core], (f_lgb + 0.5 * (f_ext - f_lgb))[~core])


def test_assemble_mixture_g1_is_hard_switch():
    idx = pd.RangeIndex(4)
    f_lgb = pd.Series([0., 1, 2, 3], index=idx)
    f_ext = pd.Series([10., 11, 12, 13], index=idx)
    core = pd.Series([True, False, False, False], index=idx)
    yhat = assemble_mixture(f_lgb, f_ext, core, 1.0)
    assert yhat.iloc[0] == 0.0                                  # core -> f_lgb
    assert np.allclose(yhat.iloc[1:], f_ext.iloc[1:])           # non-core -> f_ext


def test_pooled_rmse_and_table1_ratios():
    assert np.isclose(rmse_from_pooled_sq(np.array([1.0, 1.0, 1.0])), 1.0)
    pooled = {
        'lgbm': {'core': np.array([1., 1, 1]), 'border': np.array([4., 4]), 'ood': np.array([9.])},
        'm':    {'core': np.array([1., 1, 1]), 'border': np.array([1., 1]), 'ood': np.array([4.])},
    }
    t = build_table1_subset(pooled, dataset_key='d', dataset_label='D', lgbm_key='lgbm')
    lg = t[t.model == 'lgbm'].iloc[0]
    assert np.isclose(lg.RMSE_core, 1.0) and np.isclose(lg.RMSE_border, 2.0) and np.isclose(lg.RMSE_ood, 3.0)
    assert np.isclose(t[t.model == 'm'].iloc[0].ratio_ood, 2.0 / 3.0)


def test_feature_stats_truncation_hides_beyond_frontier_range():
    from experiments.lib.data.common import feature_stats

    x = pd.DataFrame({'a': np.arange(100, dtype=float),          # continuous 0..99
                      'b': np.r_[np.zeros(95), np.full(5, 7.0)],  # q90 == 0 -> empty truncation
                      'c': np.full(100, np.nan)})                 # all-NaN
    full = feature_stats(x)
    cut = feature_stats(x, below_quantile=0.9)
    # full-range stats expose the true max; retained-range stats end at ≈ the q90 frontier
    assert full['a']['max'] == 99.0
    assert cut['a']['max'] < x['a'].quantile(0.9) <= full['a']['max']
    assert cut['a']['count'] < full['a']['count']
    # a column whose q-quantile equals its minimum leaves nothing below -> None, never full-range
    assert cut['b'] is None
    # all-NaN column -> None under both scopes
    assert cut['c'] is None and full['c'] is None
