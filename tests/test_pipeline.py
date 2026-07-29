"""Smoke test for the benchmark pipeline: table shape + the core-preservation consistency check."""

import numpy as np

from experiments.method.pipeline import model_names, run_dataset


def test_pipeline_table_shape_and_core_consistency():
    t = run_dataset('energy_efficiency', n_splits=3)
    assert len(t) == len(model_names()) == 11

    lgb_core = float(t.loc[t.model == 'lgbm', 'RMSE_core'].iloc[0])
    lgb_ood = float(t.loc[t.model == 'lgbm', 'RMSE_ood'].iloc[0])
    correction_rows = t[t.model.str.contains('_')]              # the 8 variants (mode_scope suffix)
    assert len(correction_rows) == 8
    for _, row in correction_rows.iterrows():
        # core-preserving by construction => RMSE_core identical to the LGBM baseline
        assert np.isclose(row.RMSE_core, lgb_core, atol=1e-6), row.model
    # every corrector must also differ from LightGBM on the ood stratum, so the check above is not
    # satisfied by rows that are plain LightGBM everywhere
    assert all(not np.isclose(row.RMSE_ood, lgb_ood, atol=1e-6)
               for _, row in correction_rows.iterrows())


def test_splice_rows_refuses_stale_baseline_and_is_idempotent():
    import pandas as pd
    import pytest

    from experiments.method.config import LGBM_CHECK_COLS
    from experiments.method.run_benchmark import _splice_rows

    def row(model, rmse_ood=2.0, n_ood=10):
        r = {'dataset_key': 'd', 'model': model,
             'n_core': 80, 'n_border': 10, 'n_ood': n_ood,
             'RMSE_core': 1.0, 'RMSE_border': 1.5, 'RMSE_ood': rmse_ood}
        assert set(LGBM_CHECK_COLS) <= set(r)
        return r

    baseline = pd.DataFrame([row('lgbm'), row('ridge', 2.2), row('gam', 1.9)])
    fresh = pd.DataFrame([row('lgbm'), row('gam', 1.7)])

    out = _splice_rows('d', fresh, baseline, ('gam',))
    # idempotent: the stored gam row is replaced by the fresh one; baseline rows kept
    assert float(out.loc[out.model == 'gam', 'RMSE_ood'].iloc[0]) == 1.7
    assert set(out.model) == {'lgbm', 'ridge', 'gam'} and len(out) == 3

    # a stale baseline (different folds => different lgbm RMSE or stratum counts) is refused
    with pytest.raises(ValueError, match='RMSE_ood mismatch'):
        _splice_rows('d', pd.DataFrame([row('lgbm', rmse_ood=2.5), row('gam', 1.7)]),
                     baseline, ('gam',))
    with pytest.raises(ValueError, match='n_ood mismatch'):
        _splice_rows('d', pd.DataFrame([row('lgbm', n_ood=11), row('gam', 1.7)]),
                     baseline, ('gam',))

    # registry-baseline splice: a new row is appended, an existing one replaced; a requested row
    # MISSING from fresh (e.g. dropped on a missing dep) keeps the stored version untouched
    fresh2 = pd.DataFrame([row('lgbm'), row('ridge', 2.4), row('xgboost', 1.8)])
    out2 = _splice_rows('d', fresh2, baseline, ('ridge', 'xgboost', 'catboost'))
    assert set(out2.model) == {'lgbm', 'ridge', 'gam', 'xgboost'} and len(out2) == 4
    assert float(out2.loc[out2.model == 'ridge', 'RMSE_ood'].iloc[0]) == 2.4


def test_run_xy_extra_baselines_and_only_modes():
    import numpy as np
    import pandas as pd
    import pytest

    from experiments.method.pipeline import run_xy

    rng = np.random.RandomState(0)
    X = pd.DataFrame({'x0': rng.uniform(0, 10, 300), 'x1': rng.uniform(0, 10, 300)})
    y = pd.Series(2.0 * X['x0'] + rng.normal(0, 0.5, 300))
    kw = dict(dataset_key='dgp', dataset_label='DGP', n_splits=3, route_feature='x0')

    full = run_xy(X, y, **kw, extra_baselines=('lasso',)).set_index('model')
    assert 'lasso' in full.index and len(full) == 12     # 11 default rows + the extra pure row

    only = run_xy(X, y, **kw, only=('lasso',)).set_index('model')
    assert set(only.index) == {'lgbm', 'lasso'}
    # the splice premise: identical folds/seeds => the only-mode row equals the full-run row
    for c in ('RMSE_core', 'RMSE_border', 'RMSE_ood'):
        assert np.isclose(only.loc['lasso', c], full.loc['lasso', c], equal_nan=True), c
        assert np.isclose(only.loc['lgbm', c], full.loc['lgbm', c], equal_nan=True), c

    with pytest.raises(ValueError, match='unknown only-row'):
        run_xy(X, y, **kw, only=('nope',))
    with pytest.raises(ValueError, match="requires a gam_prior"):
        run_xy(X, y, **kw, only=('gam',))


def test_summary_over_datasets_median_wtl_and_tie_tolerance():
    import pandas as pd

    from experiments.lib.evaluation.aggregation import summary_over_datasets

    def row(ds, model, ratio_ood):
        return {'dataset_key': ds, 'model': model, 'ratio_border': 1.0,
                'ratio_ood': ratio_ood, 'ratio_overall': ratio_ood}

    ratios = [0.90, 0.95, 1.0005, 1.10]                     # win, win, tie (|r-1| <= 1e-3), loss
    rows = [row(f'd{i}', 'm', r) for i, r in enumerate(ratios)]
    rows += [row(f'd{i}', 'lgbm', 1.0) for i in range(len(ratios))]
    rows.append({'dataset_key': '__mean__', 'model': 'm', 'ratio_border': 9.9,
                 'ratio_ood': 9.9, 'ratio_overall': 9.9})        # aggregate row must be ignored
    s = summary_over_datasets(pd.DataFrame(rows)).set_index('model')

    assert s.loc['m', 'n_datasets'] == 4
    assert (s.loc['m', 'ood_win'], s.loc['m', 'ood_tie'], s.loc['m', 'ood_loss']) == (2, 1, 1)
    assert np.isclose(s.loc['m', 'median_ratio_ood'], np.median(ratios))
    assert 0.0 <= s.loc['m', 'wilcoxon_p_ood'] <= 1.0
    # the all-tie lgbm reference row: Wilcoxon on all-zero differences is undefined -> nan
    assert np.isnan(s.loc['lgbm', 'wilcoxon_p_ood'])


def test_default_model_names_exclude_routed_rows():
    """Routed rows are opt-in: a default run stays the 11/12-row table."""
    from experiments.method.pipeline import model_names
    from experiments.method.config import ROUTED_ROWS
    names = model_names()
    assert not (set(names) & set(ROUTED_ROWS))
    assert len(names) == 11                       # lgbm, ridge, lineartree + 8 correctors
    assert len(model_names(include_gam=True)) == 12


def test_only_accepts_a_routed_row():
    """--add xtrapolation reaches run_xy as only=('xtrapolation',) and returns {lgbm, that row}."""
    import numpy as np
    import pandas as pd
    import pytest
    pytest.importorskip('adaXT')
    from experiments.method.pipeline import run_xy

    rng = np.random.RandomState(0)
    n = 400
    X = pd.DataFrame({'x0': rng.uniform(0, 10, n), 'x1': rng.uniform(0, 10, n)})
    y = pd.Series(2.0 * X['x0'] + rng.normal(0, 0.3, n), name='y')
    t = run_xy(X, y, dataset_key='synth', dataset_label='synth', route_feature='x0',
               n_splits=3, only=('xtrapolation',))
    assert set(t['model']) == {'lgbm', 'xtrapolation'}
    # ood-only deployment: core and border must equal the lgbm row exactly
    lg = t[t['model'] == 'lgbm'].iloc[0]
    xt = t[t['model'] == 'xtrapolation'].iloc[0]
    assert np.isclose(float(xt['RMSE_core']), float(lg['RMSE_core']), rtol=1e-12)
    assert np.isclose(float(xt['RMSE_border']), float(lg['RMSE_border']), rtol=1e-12)
