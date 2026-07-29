"""Paper Group B replacement-corrector cells: {direct-y, residual} x {global, border},
all deployed as OOD-only replacement (core+border == LightGBM by construction)."""

import numpy as np
import pandas as pd

from experiments.paper.groupb import CELLS, run_groupb_xy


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
    # one side leaves ~6 border rows, under MIN_SCOPE_FIT; both sides land ~12 and skip the fallback
    X, y = _dgp(n=80)
    t = run_groupb_xy(X, y, dataset_key='dgp', dataset_label='DGP',
                      specs=('ridge',), sides=('upper',)).set_index('model')
    for cell in ('dy_border', 'res_border'):
        row = t.loc[f'ood_repl_ridge_{cell}']
        for col in ('RMSE_core', 'RMSE_border', 'RMSE_ood'):
            assert np.isclose(row[col], t.loc['lgbm', col], rtol=1e-12)
    # the global-scope cells do not fall back, so the equalities above are specific to the scope
    for cell in ('dy_global', 'res_global'):
        assert not np.isclose(t.loc[f'ood_repl_ridge_{cell}', 'RMSE_ood'],
                              t.loc['lgbm', 'RMSE_ood'], rtol=1e-12)
