"""Contracts for leakage-safe mixed-feature preprocessing and geometry separation."""

import numpy as np
import pandas as pd
import pytest

from experiments.lib.data.common import FEATURE_ROLES_ATTR, feature_roles
from experiments.lib.preprocessing import (
    CATEGORICAL_MIN_FREQUENCY,
    fit_fold_preprocessor,
)
from experiments.method.fold_setup import prepare_fold
from experiments.method.gam_generator import _conditional_slopes, _transport


def _roles(frame, mapping):
    frame.attrs[FEATURE_ROLES_ATTR] = mapping
    return frame


def test_fold_encoder_is_train_only_unknown_safe_and_singleton_pooled():
    train = _roles(
        pd.DataFrame({
            'route': [0.0, 1.0, 2.0, 3.0, 4.0],
            'count': [1.0, 2.0, np.nan, 4.0, 5.0],
            'group': ['a', 'a', 'b', None, 'a'],
        }),
        {'route': 'continuous', 'count': 'numeric', 'group': 'categorical'},
    )
    evaluation = train.iloc[[0, 1]].copy()
    evaluation.loc[:, 'group'] = ['never-seen', 'b']

    prep = fit_fold_preprocessor(train, roles=feature_roles(train))
    Z_train = prep.transform(train)
    Z_eval = prep.transform(evaluation)
    categorical = prep.categorical_output_columns_

    assert prep.geometry_columns_ == ['route']
    assert prep.numeric_columns_ == ['route', 'count']
    assert CATEGORICAL_MIN_FREQUENCY == 2
    assert np.isfinite(Z_train.to_numpy()).all()
    assert np.isfinite(Z_eval.to_numpy()).all()
    # Singleton b and missing share the learned infrequent indicator; a novel level maps there.
    assert np.array_equal(
        Z_eval.loc[evaluation.index[0], categorical].to_numpy(),
        Z_train.loc[train.index[2], categorical].to_numpy(),
    )
    assert Z_eval.loc[evaluation.index[0], categorical].sum() == 1.0
    diagnostics = prep.diagnostics(evaluation)
    assert diagnostics['categorical_unknown_evaluation_rows'] == {'group': 1}
    assert diagnostics['categorical_min_frequency'] == 2


def test_role_metadata_fails_closed_if_a_column_is_untyped():
    X = pd.DataFrame({'x': [1.0, 2.0], 'group': ['a', 'b']})
    X.attrs[FEATURE_ROLES_ATTR] = {'x': 'continuous'}
    with pytest.raises(ValueError, match='does not match the frame'):
        feature_roles(X)


def test_prepare_fold_uses_all_predictors_for_models_but_only_continuous_geometry():
    X = _roles(
        pd.DataFrame({
            'route': np.arange(14, dtype=float),
            'count': np.arange(14, dtype=float) % 4,
            'group': ['a', 'b'] * 6 + ['new-a', 'new-b'],
        }),
        {'route': 'continuous', 'count': 'numeric', 'group': 'categorical'},
    )
    y = pd.Series(2.0 * X['route'] + (X['group'] == 'b').astype(float))
    fold = prepare_fold(
        X,
        y,
        X.index[:12],
        X.index[12:],
        k=1,
        q_border=0.60,
        q_ood=0.80,
        force_feats=['route'],
    )

    assert fold.feats == ['route']
    assert fold.geometry_columns == ['route']
    assert {'route', 'count'} <= set(fold.Z_tr.columns)
    assert any(column.startswith('cat__') for column in fold.Z_tr.columns)
    assert fold.preprocessing['categorical_source_columns'] == ['group']
    assert fold.preprocessing['categorical_unknown_evaluation_rows']['group'] == 2

    slopes = _conditional_slopes(fold, 'route')
    assert set(slopes) == {'route'}
    seeds = fold.Z_tr.iloc[:3]
    moved = _transport(
        seeds,
        'route',
        fold.thr['route'][1],
        1.0,
        slopes,
        target_depth=1.0,
    )
    fixed_columns = [column for column in fold.Z_tr if column != 'route']
    assert np.array_equal(
        moved[fixed_columns].to_numpy(),
        seeds[fixed_columns].to_numpy(),
    )

    with pytest.raises(ValueError, match='force_feats'):
        prepare_fold(
            X,
            y,
            X.index[:12],
            X.index[12:],
            k=1,
            q_border=0.60,
            q_ood=0.80,
            force_feats=['group'],
        )
