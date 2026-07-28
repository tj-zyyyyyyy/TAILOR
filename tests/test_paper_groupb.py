"""Paper Group B replacement-corrector cells: {direct-y, residual} x {global, border},
all deployed as OOD-only replacement (core+border == LightGBM by construction)."""

import numpy as np
import pandas as pd
import pytest

from experiments.paper.groupb import CELLS, _validate_resume_rows, run_groupb_xy


def _dgp(n=900, seed=0):
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0.0, 10.0, n)
    X = pd.DataFrame({'x0': x0} | {f'n{j}': rng.normal(0.0, 1.0, n) for j in range(3)})
    return X, pd.Series(1.0 * x0 + rng.normal(0.0, 0.3, n))


def test_cells_exist_and_preserve_core_border():
    X, y = _dgp()
    t = run_groupb_xy(X, y, dataset_key='dgp', dataset_label='DGP',
                      specs=('ridge',)).set_index('model')
    assert set(t.index) == {'lgbm'} | {f'ood_repl_ridge_{c}' for c in CELLS}
    for cell in CELLS:                         # OOD-only replacement: core+border == LightGBM
        row = t.loc[f'ood_repl_ridge_{cell}']
        assert np.isclose(row['RMSE_core'], t.loc['lgbm', 'RMSE_core'], rtol=1e-12)
        assert np.isclose(row['RMSE_border'], t.loc['lgbm', 'RMSE_border'], rtol=1e-12)
    # the four cells are genuinely different fits on the OOD stratum
    oods = [float(t.loc[f'ood_repl_ridge_{c}', 'RMSE_ood']) for c in CELLS]
    assert len({round(v, 9) for v in oods}) > 1


def test_small_border_scope_falls_back_to_lgbm():
    X, y = _dgp(n=80)                          # ~6 border rows < MIN_SCOPE_FIT
    t = run_groupb_xy(X, y, dataset_key='dgp', dataset_label='DGP',
                      specs=('ridge',)).set_index('model')
    for cell in ('dy_border', 'res_border'):
        row = t.loc[f'ood_repl_ridge_{cell}']
        for col in ('RMSE_core', 'RMSE_border', 'RMSE_ood'):
            assert np.isclose(row[col], t.loc['lgbm', col], rtol=1e-12)


def test_partial_fresh_dataset_is_refused_before_resume_output():
    def row(model):
        return {
            'dataset_key': 'd0',
            'model': model,
            'n_core': 10,
            'n_border': 4,
            'n_ood': 3,
            'RMSE_core': 1.0,
            'RMSE_border': 1.0,
            'RMSE_ood': 1.0,
        }

    expected = ['lgbm', *(f'ood_repl_ridge_{cell}' for cell in CELLS)]
    incomplete = pd.DataFrame([row(model) for model in expected[:-1]])
    stored = pd.DataFrame([row('lgbm')])
    with pytest.raises(RuntimeError, match='incomplete'):
        _validate_resume_rows(incomplete, stored, ('ridge',))
