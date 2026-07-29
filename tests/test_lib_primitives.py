"""Tests for the shared lib primitives: mixture, metrics, aggregation."""

import numpy as np
import pandas as pd

from experiments.lib.evaluation.aggregation import build_table1_subset
from experiments.lib.evaluation.metrics import rmse_from_pooled_sq
from experiments.lib.mixture import assemble_mixture


def test_assemble_mixture_is_a_hard_switch_on_the_core():
    idx = pd.RangeIndex(4)
    f_lgb = pd.Series([0., 1, 2, 3], index=idx)
    f_ext = pd.Series([10., 11, 12, 13], index=idx)
    core = pd.Series([True, False, False, False], index=idx)
    yhat = assemble_mixture(f_lgb, f_ext, core)
    assert yhat.iloc[0] == 0.0                                  # core -> f_lgb
    assert np.allclose(yhat.iloc[1:], f_ext.iloc[1:])           # non-core -> f_ext


def test_assemble_mixture_keeps_the_core_when_f_ext_is_nan_there():
    """A NaN f_ext on a core row must not reach the output: core rows come from f_lgb."""
    idx = pd.RangeIndex(3)
    f_lgb = pd.Series([0., 1, 2], index=idx)
    f_ext = pd.Series([np.nan, 11, 12], index=idx)
    core = pd.Series([True, False, False], index=idx)
    yhat = assemble_mixture(f_lgb, f_ext, core)
    assert np.allclose(yhat.to_numpy(), [0.0, 11.0, 12.0])


def test_pooled_rmse_and_table1_ratios():
    assert np.isclose(rmse_from_pooled_sq(np.array([1.0, 1.0, 1.0])), 1.0)
    pooled = {
        'lgbm': {'core': np.array([1., 1, 1]), 'border': np.array([4., 4]), 'ood': np.array([9.])},
        'm':    {'core': np.array([1., 1, 1]), 'border': np.array([1., 1]), 'ood': np.array([4.])},
    }
    t = build_table1_subset(pooled, dataset_key='d', dataset_label='D')
    lg = t[t.model == 'lgbm'].iloc[0]
    assert np.isclose(lg.RMSE_core, 1.0) and np.isclose(lg.RMSE_border, 2.0) and np.isclose(lg.RMSE_ood, 3.0)
    assert np.isclose(t[t.model == 'm'].iloc[0].ratio_ood, 2.0 / 3.0)


def test_feature_stats_summarizes_the_full_range_and_nulls_an_empty_column():
    from experiments.lib.data.common import feature_stats

    x = pd.DataFrame({'a': np.arange(100, dtype=float),          # continuous 0..99
                      'c': np.full(100, np.nan)})                 # all-NaN
    stats = feature_stats(x)
    assert stats['a']['max'] == 99.0 and stats['a']['count'] == 100.0
    assert stats['c'] is None
