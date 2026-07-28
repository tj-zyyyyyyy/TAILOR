"""Focused contracts for raw routing calibration and the train-OOD firewall."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from experiments.lib.data import feature_roles, geometry_columns, uci
from experiments.method import fold_setup


def test_uci_loader_drops_missing_target_only_and_preserves_feature_nans(monkeypatch):
    features = pd.DataFrame({'measurement': [1.0, np.nan, np.inf, 4.0, 5.0]})
    targets = pd.DataFrame({'target': [10.0, 20.0, 30.0, np.nan, 50.0]})
    variables = pd.DataFrame({
        'name': ['measurement', 'target'],
        'role': ['Feature', 'Target'],
        'type': ['Continuous', 'Continuous'],
    })
    raw = SimpleNamespace(
        data=SimpleNamespace(features=features, targets=targets),
        variables=variables,
    )
    monkeypatch.setattr(uci, '_fetch_ucirepo_cached', lambda _uci_id: raw)

    X, y = uci.load_uci_dataset({
        'uci_id': 999_999,
        'label': 'Missing-value fixture',
        'target_name': 'target',
    })

    assert len(X) == len(y) == 4                         # only the missing-y row is gone
    assert isinstance(X.index, pd.RangeIndex) and isinstance(y.index, pd.RangeIndex)
    assert X['measurement'].isna().sum() == 2            # original NaN + inf -> NaN survive
    assert y.notna().all()


def test_uci_loader_retains_model_context_but_marks_only_continuous_geometry(monkeypatch):
    features = pd.DataFrame({
        'measurement': [1.0, 2.0, 3.0, 4.0],
        'count': [1, 2, 3, 4],
        'group': ['a', 'b', 'a', 'b'],
        'word_count': ['two', 'four', 'two', 'four'],
        'identifier': [100, 101, 102, 103],
    })
    targets = pd.DataFrame({'target': [10.0, 20.0, 30.0, 40.0]})
    variables = pd.DataFrame({
        'name': [*features.columns, 'target'],
        'role': ['Feature', 'Feature', 'Feature', 'Feature', 'ID', 'Target'],
        'type': [
            'Continuous', 'Integer', 'Categorical', 'Integer', 'Integer', 'Continuous',
        ],
    })
    raw = SimpleNamespace(
        data=SimpleNamespace(features=features, targets=targets),
        variables=variables,
    )
    monkeypatch.setattr(uci, '_fetch_ucirepo_cached', lambda _uci_id: raw)

    X, _ = uci.load_uci_dataset({
        'uci_id': 999_998,
        'label': 'Mixed fixture',
        'target_name': 'target',
    })
    assert set(X) == {'measurement', 'count', 'group', 'word_count'}
    assert feature_roles(X) == {
        'measurement': 'continuous',
        'count': 'numeric',
        'group': 'categorical',
        'word_count': 'categorical',
    }
    assert geometry_columns(X) == ['measurement']


def test_fold_scaler_is_fitted_on_retained_rows_and_thresholds_are_translated():
    X = pd.DataFrame({
        'route': np.arange(12, dtype=float),
        'aux': [*np.arange(8, dtype=float), 1_000.0, 2_000.0, 10.0, 11.0],
        'constant': 3.0,
        'all_nan': np.nan,
    })
    y = pd.Series(2.0 * X['route'])
    tr, val = X.index[:10], X.index[10:]

    fold = fold_setup.prepare_fold(
        X, y, tr, val, k=1, q_border=0.60, q_ood=0.80, force_feats=['route'])

    # Two-pass calibration: tau_ood = raw q80 of the COMPLETE train fold (7.2) -> rows 8 and 9 are
    # frozen as train-OOD and removed; tau_border = raw q60 of the RETAINED rows only (post-drop).
    retained = np.arange(8, dtype=float)
    retained_mean, retained_scale = retained.mean(), retained.std(ddof=0)
    tau_ood = np.quantile(np.arange(10.0), 0.80)
    tau_border = np.quantile(retained, 0.60)
    expected_route_thr = tuple(
        (q - retained_mean) / retained_scale for q in (tau_border, tau_ood))
    assert np.allclose(fold.thr['route'], expected_route_thr)

    # The discarded 1000/2000 values cannot influence the definitive aux scaler.
    assert np.allclose(fold.Z_tr['aux'].to_numpy(), (retained - retained_mean) / retained_scale)
    # Thresholds exist ONLY for the routing feature(s): no per-feature full-fold quantile summary
    # survives on FoldData (the generator needs none — routing-only realization, depth-0 anchor).
    assert set(fold.thr) == {'route'}
    assert not hasattr(fold, 'feature_thr')
    assert set(fold.Z_tr.columns) == {'route', 'aux'}
    assert (fold.strata_tr == 'ood').sum() == 0


def test_raw_calibration_allows_nans_but_excludes_unusable_columns(monkeypatch):
    X = pd.DataFrame({
        'route': [0.0, 1.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
        'aux': np.linspace(-1.0, 1.0, 12),
        'constant': 7.0,
        'all_nan': np.nan,
    })
    y = pd.Series(np.arange(12, dtype=float))
    seen = {}

    def fake_top_k(X_cal, _y, _k):
        seen['columns'] = list(X_cal.columns)
        seen['has_nan'] = bool(X_cal['route'].isna().any())
        return ['route']

    monkeypatch.setattr(fold_setup, 'top_k_features', fake_top_k)
    fold_setup.prepare_fold(X, y, X.index[:10], X.index[10:], 1, 0.60, 0.80)

    assert seen == {'columns': ['route', 'aux'], 'has_nan': True}


def test_routing_axis_survives_when_ood_drop_makes_it_constant_and_full_arrays_are_absent():
    X = pd.DataFrame({
        'route': [*([0.0] * 18), 1.0, 1.0, 0.0, 1.0],
        'aux': np.arange(22, dtype=float),
    })
    y = pd.Series(np.arange(22, dtype=float))
    fold = fold_setup.prepare_fold(
        X, y, X.index[:20], X.index[20:], 1, 0.80, 0.90, force_feats=['route'])

    assert 'route' in fold.Z_tr.columns
    assert fold.Z_tr['route'].nunique() == 1
    assert np.isfinite(fold.thr['route']).all()
    assert not hasattr(fold, 'Z_tr_full')
    assert not hasattr(fold, 'y_tr_full')
