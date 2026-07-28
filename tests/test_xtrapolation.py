"""Xtrapolation reference-wrapper contracts.

The row uses all retained support rows, extrapolates on the benchmark's routing axis, conditions
both forests on all continuous features, and serves the published midpoint on every validation
row. Tests use fewer trees but preserve the production algorithm/config shape.
"""

import numpy as np
import pandas as pd
import pytest

from experiments.lib.base_lgbm import fit_base_lgbm, predict_lgbm
from experiments.method.fold_setup import prepare_fold

pytest.importorskip('adaXT')

import experiments.method.xtrapolation_corrector as xc  # noqa: E402
from experiments.method.config import (  # noqa: E402
    XTRA_DERIV,
    XTRA_DIRECTION_BATCH_SIZE,
    XTRA_EXTRA,
    XTRA_ORDERS,
    XTRA_SUPPORT_BATCH_SIZE,
    XTRA_TARGET_BATCH_SIZE,
)


@pytest.fixture(autouse=True)
def _fast_forests(monkeypatch):
    deriv = dict(XTRA_DERIV)
    deriv['num_trees'] = 5
    deriv['rf_pars'] = dict(deriv['rf_pars'], min_samples_leaf=5)
    extra = dict(XTRA_EXTRA)
    extra.update(num_trees=5, nn=10)
    monkeypatch.setattr(xc, 'XTRA_DERIV', deriv)
    monkeypatch.setattr(xc, 'XTRA_EXTRA', extra)


def _fold(n=400, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({'x0': rng.uniform(0, 10, n), 'x1': rng.uniform(0, 10, n)})
    y = pd.Series(2.0 * X['x0'] + 0.7 * X['x1'] + rng.normal(0, 0.3, n), name='y')
    tr = X.index[: int(0.8 * n)]
    val = X.index[int(0.8 * n):]
    fold = prepare_fold(X, y, tr, val, k=1, q_border=0.90, q_ood=0.90, force_feats=['x0'])
    base = fit_base_lgbm(fold.Z_tr, fold.y_tr)
    return fold, base, predict_lgbm(base, fold.Z_val)


def test_uses_complete_support_route_axis_and_all_validation_rows(monkeypatch):
    import third_party.xtrapolation as upstream

    seen = {}

    class FakeXtrapolation:
        def __init__(self, **kwargs):
            seen['init'] = kwargs

        def prediction_bounds_order1_streamed(
            self, X, fval, x0, no_xtra_features, **batch_sizes
        ):
            seen.update(X=X.copy(), fval=fval.copy(), x0=x0.copy(),
                        no_xtra_features=no_xtra_features, batch_sizes=batch_sizes)
            bounds = np.zeros((len(x0), 1, 3))
            bounds[:, 0, 2] = np.arange(len(x0), dtype=float)
            return bounds

    monkeypatch.setattr(upstream, 'Xtrapolation', FakeXtrapolation)
    fold, base, f_lgb = _fold()
    pred = xc.predict_xtrapolation(fold, f_lgb, base)

    assert seen['X'].shape == fold.Z_tr.shape          # no support-row cap
    assert seen['x0'].shape == fold.Z_val.shape        # no OOD-only serving restriction
    expected_no_xtra = [
        index for index, column in enumerate(fold.Z_tr.columns)
        if column not in set(fold.feats)
    ]
    assert seen['no_xtra_features'] == expected_no_xtra
    assert seen['batch_sizes'] == {
        'target_batch_size': XTRA_TARGET_BATCH_SIZE,
        'direction_batch_size': XTRA_DIRECTION_BATCH_SIZE,
        'support_batch_size': XTRA_SUPPORT_BATCH_SIZE,
    }
    assert np.array_equal(pred.to_numpy(), np.arange(len(fold.Z_val), dtype=float))
    assert list(pred.index) == list(fold.Z_val.index)


def test_categorical_indicators_condition_forests_but_are_no_xtra(monkeypatch):
    import third_party.xtrapolation as upstream
    from experiments.lib.data.common import FEATURE_ROLES_ATTR

    seen = {}

    class FakeXtrapolation:
        def __init__(self, **kwargs):
            pass

        def prediction_bounds_order1_streamed(
            self, X, fval, x0, no_xtra_features, **kwargs
        ):
            seen.update(X=X, x0=x0, no_xtra_features=no_xtra_features)
            return np.zeros((len(x0), 1, 3))

    monkeypatch.setattr(upstream, 'Xtrapolation', FakeXtrapolation)
    rng = np.random.RandomState(101)
    X = pd.DataFrame({
        'route': rng.uniform(0, 10, 400),
        'count': rng.randint(0, 4, 400),
        'group': np.where(np.arange(400) % 2, 'a', 'b'),
    })
    X.attrs[FEATURE_ROLES_ATTR] = {
        'route': 'continuous',
        'count': 'numeric',
        'group': 'categorical',
    }
    y = pd.Series(
        2.0 * X['route'] + 3.0 * (X['group'] == 'b') + rng.normal(0, 0.2, 400)
    )
    fold = prepare_fold(
        X, y, X.index[:320], X.index[320:], 1, 0.90, 0.90,
        force_feats=['route'],
    )
    base = fit_base_lgbm(fold.Z_tr, fold.y_tr)
    xc.predict_xtrapolation(fold, predict_lgbm(base, fold.Z_val), base)

    columns = list(fold.Z_tr.columns)
    route_index = columns.index('route')
    categorical_indices = [
        index for index, column in enumerate(columns) if column.startswith('cat__')
    ]
    assert seen['X'].shape[1] > len(fold.geometry_columns)
    assert route_index not in seen['no_xtra_features']
    assert set(categorical_indices) <= set(seen['no_xtra_features'])
    assert columns[route_index] == fold.geometry_columns[0]


def test_prediction_is_exactly_the_midpoint_channel_for_every_row():
    from third_party.xtrapolation import DerivativeConfig, ExtrapolationConfig, Xtrapolation

    fold, base, f_lgb = _fold()
    pred = xc.predict_xtrapolation(fold, f_lgb, base)
    X_sup = fold.Z_tr.to_numpy(dtype=float)
    fval = np.asarray(predict_lgbm(base, fold.Z_tr), dtype=float).reshape(-1, 1)
    xtra = Xtrapolation(
        orders=list(XTRA_ORDERS),
        deriv_config=DerivativeConfig(**xc.XTRA_DERIV),
        extra_config=ExtrapolationConfig(**xc.XTRA_EXTRA),
    )
    no_xtra_features = [
        index for index, column in enumerate(fold.Z_tr.columns)
        if column not in set(fold.feats)
    ]
    bounds = xtra.prediction_bounds(
        X_sup,
        fval,
        x0=fold.Z_val.to_numpy(dtype=float),
        no_xtra_features=no_xtra_features,
    )
    expected = (bounds[:, 0, 0] + bounds[:, 0, 1]) / 2.0
    assert np.allclose(pred.to_numpy(dtype=float), expected)


def test_streamed_derivatives_equal_authors_unbatched_rf_locpol():
    from third_party.xtrapolation import DerivativeConfig, ExtrapolationConfig, Xtrapolation

    rng = np.random.RandomState(4)
    X = rng.normal(size=(45, 2))
    fval = 1.3 * X[:, 0] - 0.4 * X[:, 1] + 0.2 * X[:, 0] ** 2
    deriv_config = DerivativeConfig(**xc.XTRA_DERIV)
    extra_config = ExtrapolationConfig(**xc.XTRA_EXTRA)
    unbatched = Xtrapolation(
        orders=[1], deriv_config=deriv_config, extra_config=extra_config
    )
    expected = unbatched.fit_derivatives(X, fval)

    streamed = Xtrapolation(
        orders=[1],
        deriv_config=DerivativeConfig(**xc.XTRA_DERIV),
        extra_config=ExtrapolationConfig(**xc.XTRA_EXTRA),
    )
    actual = streamed.fit_derivatives_order1_streamed(X, fval)
    assert np.allclose(actual, expected, rtol=1e-9, atol=1e-10)


def test_streamed_bounds_equal_authors_unbatched_order1():
    from third_party.xtrapolation import DerivativeConfig, ExtrapolationConfig, Xtrapolation

    rng = np.random.RandomState(7)
    X = rng.normal(size=(45, 2))
    fval = 0.8 * X[:, 0] + 0.5 * X[:, 1] ** 2
    x0 = rng.normal(size=(9, 2))
    unbatched = Xtrapolation(
        orders=[1],
        deriv_config=DerivativeConfig(**xc.XTRA_DERIV),
        extra_config=ExtrapolationConfig(**xc.XTRA_EXTRA),
    )
    expected = unbatched.prediction_bounds(X, fval, x0)

    streamed = Xtrapolation(
        orders=[1],
        deriv_config=DerivativeConfig(**xc.XTRA_DERIV),
        extra_config=ExtrapolationConfig(**xc.XTRA_EXTRA),
    )
    actual = streamed.prediction_bounds_order1_streamed(
        X,
        fval,
        x0,
        target_batch_size=3,
        direction_batch_size=11,
        support_batch_size=13,
    )
    assert np.allclose(actual, expected, rtol=1e-9, atol=1e-10)


def test_one_axis_directional_extrema_fast_path_is_exact(monkeypatch):
    import third_party.xtrapolation.xtrapolation as implementation

    gradients = np.array([[-2.0], [0.5], [3.0]])
    directions = np.array([[-1.0], [0.0], [1.0]])

    def dense_projection_must_not_run(*args, **kwargs):
        raise AssertionError("the one-axis path must not form support-by-anchor projections")

    monkeypatch.setattr(
        implementation, '_project_gradient_batch', dense_projection_must_not_run
    )
    lower, upper = implementation._directional_extrema_streamed(
        gradients,
        directions,
        support_batch_size=1,
        direction_batch_size=1,
    )
    assert np.array_equal(lower, np.array([-3.0, 0.0, -2.0]))
    assert np.array_equal(upper, np.array([2.0, 0.0, 3.0]))


def test_leaf_moments_equal_dense_adaxt_weights_with_honest_duplicates():
    import importlib
    import third_party.xtrapolation  # establishes the vendored top-level compatibility alias

    helpers = importlib.import_module('xtrapolation.helpers')
    rng = np.random.RandomState(19)
    X = rng.normal(size=(43, 3))
    fval = 0.6 * X[:, 0] - X[:, 1] ** 2 + rng.normal(scale=0.1, size=len(X))
    forest = helpers.fit_rf_weight_forest(
        X,
        fval,
        rf_pars={'seed': 91, 'n_jobs': 1, 'min_samples_leaf': 2},
        num_trees=9,
        criteria='PartialQuadratic',
    )
    assert any(
        len(indices) != len(np.unique(indices))
        for indices in forest.prediction_indices
    )

    coordinate = X[:, 1]
    coordinate_basis = np.column_stack(
        [coordinate ** power for power in range(5)]
    )
    response_basis = coordinate_basis[:, :3] * fval[:, None]
    dense_weights = forest.predict_weights(X, scale=True)
    expected_moments = dense_weights @ coordinate_basis
    expected_response_moments = dense_weights @ response_basis
    actual_moments, actual_response_moments = (
        helpers.forest_weighted_raw_quadratic_moments(
            forest, X, coordinate, fval
        )
    )

    assert np.allclose(actual_moments, expected_moments, rtol=2e-15, atol=2e-15)
    assert np.allclose(
        actual_response_moments,
        expected_response_moments,
        rtol=2e-15,
        atol=2e-15,
    )


def test_rank_deficient_constant_coordinate_uses_minimum_norm_solution():
    import importlib
    import third_party.xtrapolation  # establishes the vendored top-level compatibility alias

    helpers = importlib.import_module('xtrapolation.helpers')
    # Unit weight at raw coordinate x=2 with response 3. Centering at x=2 leaves only the
    # intercept identifiable: argmin = {(3, arbitrary, arbitrary)}.
    raw_moments = np.array([[1.0, 2.0, 4.0, 8.0, 16.0]])
    raw_response_moments = np.array([[3.0, 6.0, 12.0]])
    diagnostics = {}
    coefficients = helpers._unpenalized_quadratic_from_raw_moments(
        raw_moments,
        raw_response_moments,
        np.array([2.0]),
        diagnostics=diagnostics,
    )
    assert np.allclose(coefficients, np.array([[3.0, 0.0, 0.0]]), atol=1e-14)
    assert diagnostics['total_local_quadratics'] == 1
    assert diagnostics['rank_deficient_local_quadratics'] == 1
    assert diagnostics['rank_counts'] == [0, 1, 0, 0]
    assert diagnostics['rank_deficient_solver'] == 'Moore-Penrose minimum-norm'


def test_sparse_anchor_weights_and_tied_top_n_equal_dense_adaxt_path(monkeypatch):
    import importlib
    import third_party.xtrapolation  # establishes the vendored top-level compatibility alias

    helpers = importlib.import_module('xtrapolation.helpers')
    rng = np.random.RandomState(29)
    X = rng.normal(size=(47, 2))
    fval = X[:, 0] + 0.3 * X[:, 1]
    x0 = rng.normal(size=(7, 2))
    forest = helpers.fit_rf_weight_forest(
        X,
        fval,
        rf_pars={'seed': 37, 'n_jobs': 1, 'min_samples_leaf': 2},
        num_trees=11,
        criteria='SquaredError',
    )

    expected_weights = forest.predict_weights(x0, scale=True)
    sparse_rows = helpers.predict_rf_weights_sparse(forest, x0)
    actual_weights = np.zeros_like(expected_weights)
    for target, row in enumerate(sparse_rows):
        for support_index, weight in row.items():
            actual_weights[target, support_index] = weight
    assert np.allclose(actual_weights, expected_weights, rtol=1e-15, atol=1e-15)

    for nn in (1, 5, 13):
        actual_anchors = helpers.predict_rfnn_anchor_indices_sparse(
            forest, x0, nn
        )
        expected_anchors = []
        for row in expected_weights:
            n_anchor = min(int(np.count_nonzero(row > 0)), nn)
            expected_anchors.append(np.sort(np.argsort(row)[-n_anchor:]))
        assert all(
            np.array_equal(actual, expected)
            for actual, expected in zip(actual_anchors, expected_anchors)
        )

    # Force a cutoff through a tied group and reproduce upstream's full-row default quicksort.
    tied_sparse_row = {index: 0.25 for index in (1, 4, 7, 8)}
    tied_dense_row = np.zeros(10)
    for index, weight in tied_sparse_row.items():
        tied_dense_row[index] = weight
    expected_tied = np.sort(np.argsort(tied_dense_row)[-2:])
    actual_tied = helpers._authors_top_rfnn_indices(
        tied_sparse_row, len(tied_dense_row), 2
    )
    assert np.array_equal(actual_tied, expected_tied)

    monkeypatch.setattr(
        helpers,
        'rf_weights_adaXT',
        lambda *args, **kwargs: np.array(
            [[0.0, 0.25, 0.0, 0.0, 0.25, 0.0, 0.0, 0.25, 0.25, 0.0]]
        ),
    )
    dense_tied = helpers.compute_anchor_weights(
        np.zeros((10, 1)),
        np.zeros((1, 1)),
        np.zeros(10),
        helpers.ExtrapolationConfig(nn=2, dist='rfnn'),
    )
    assert np.array_equal(np.flatnonzero(dense_tied[0]), expected_tied)


@pytest.mark.parametrize(
    ('n_train', 'sparse_row', 'nn'),
    [
        (10, {1: 0.25, 4: 0.25, 7: 0.25, 8: 0.25}, 2),
        (17, {2: 0.5, 4: 0.25, 7: 0.25, 12: 0.25, 15: 0.1}, 3),
        (64, {0: 0.4, 9: 0.2, 31: 0.2, 47: 0.2, 63: 0.2}, 4),
    ],
)
def test_sparse_cutoff_ties_match_unmodified_upstream_argsort(
    n_train, sparse_row, nn
):
    import importlib
    import third_party.xtrapolation  # establishes the vendored top-level compatibility alias

    helpers = importlib.import_module('xtrapolation.helpers')
    dense_row = np.zeros(n_train)
    for index, weight in sparse_row.items():
        dense_row[index] = weight
    n_anchor = min(int(np.count_nonzero(dense_row > 0)), nn)
    expected = np.sort(np.argsort(dense_row)[-n_anchor:])
    actual = helpers._authors_top_rfnn_indices(sparse_row, n_train, nn)
    assert np.array_equal(actual, expected)


def test_route_axis_derivative_and_direction_keep_all_forest_columns(monkeypatch):
    import importlib
    import third_party.xtrapolation  # establishes the vendored top-level compatibility alias

    helpers = importlib.import_module('xtrapolation.helpers')
    import third_party.xtrapolation.xtrapolation as implementation
    from third_party.xtrapolation import DerivativeConfig, ExtrapolationConfig, Xtrapolation

    rng = np.random.RandomState(31)
    X = rng.normal(size=(29, 3))
    fval = X[:, 0] + 0.4 * X[:, 1] - 0.2 * X[:, 2]
    x0 = rng.normal(size=(6, 3))
    forest_feature_counts = []
    extrema_dimensions = []

    class UniformLeafTree:
        def __init__(self, n_train):
            self.n_train = n_train

        def predict_leaf(self, values):
            if values is None:
                return {0: np.arange(self.n_train, dtype=np.int32)}
            return {0: np.arange(len(values), dtype=np.int32)}

    class UniformLeafForest:
        def __init__(self, n_train):
            self.X_n_rows = n_train
            self.trees = [UniformLeafTree(n_train)]

    def fake_fit_forest(values, response, **kwargs):
        forest_feature_counts.append(values.shape[1])
        return UniformLeafForest(len(values))

    original_extrema = implementation._directional_extrema_streamed

    def recording_extrema(gradients, directions, **kwargs):
        extrema_dimensions.append((gradients.shape[1], directions.shape[1]))
        return original_extrema(gradients, directions, **kwargs)

    monkeypatch.setattr(helpers, 'fit_rf_weight_forest', fake_fit_forest)
    monkeypatch.setattr(implementation, 'fit_rf_weight_forest', fake_fit_forest)
    monkeypatch.setattr(
        implementation, '_directional_extrema_streamed', recording_extrema
    )
    model = Xtrapolation(
        orders=[1],
        deriv_config=DerivativeConfig(**xc.XTRA_DERIV),
        extra_config=ExtrapolationConfig(**xc.XTRA_EXTRA),
    )
    bounds = model.prediction_bounds_order1_streamed(
        X,
        fval,
        x0,
        no_xtra_features=[1, 2],
        target_batch_size=3,
    )

    assert bounds.shape == (len(x0), 1, 3)
    assert forest_feature_counts == [X.shape[1], X.shape[1]]
    assert model.derivatives_.shape == (2, len(X), 1)
    assert extrema_dimensions and set(extrema_dimensions) == {(1, 1)}
    assert model.locpol_diagnostics_['total_local_quadratics'] == len(X)


def test_streaming_bounds_temporary_matrix_shapes(monkeypatch):
    import importlib
    import third_party.xtrapolation  # establishes the vendored top-level compatibility alias

    helpers = importlib.import_module('xtrapolation.helpers')
    import third_party.xtrapolation.xtrapolation as implementation
    from third_party.xtrapolation import DerivativeConfig, ExtrapolationConfig, Xtrapolation

    rng = np.random.RandomState(11)
    X = rng.normal(size=(23, 2))
    fval = X[:, 0] + 0.5 * X[:, 1] ** 2
    x0 = rng.normal(size=(8, 2))
    leaf_query_shapes = []
    projection_shapes = []
    allocated_shapes = []

    class UniformLeafTree:
        def __init__(self, n_train):
            self.n_train = n_train

        def predict_leaf(self, values):
            if values is None:
                return {0: np.arange(self.n_train, dtype=np.int32)}
            leaf_query_shapes.append(len(values))
            return {0: np.arange(len(values), dtype=np.int32)}

    class UniformLeafForest:
        def __init__(self, n_train):
            self.X_n_rows = n_train
            self.trees = [UniformLeafTree(n_train)]

    def fake_fit_forest(values, response, **kwargs):
        return UniformLeafForest(len(values))

    original_project = implementation._project_gradient_batch
    original_zeros = helpers.np.zeros

    def recording_project(gradient_batch, direction_batch):
        projection_shapes.append((len(gradient_batch), len(direction_batch)))
        return original_project(gradient_batch, direction_batch)

    def recording_zeros(shape, *args, **kwargs):
        if isinstance(shape, tuple):
            allocated_shapes.append(shape)
        return original_zeros(shape, *args, **kwargs)

    monkeypatch.setattr(helpers, 'fit_rf_weight_forest', fake_fit_forest)
    monkeypatch.setattr(implementation, 'fit_rf_weight_forest', fake_fit_forest)
    monkeypatch.setattr(implementation, '_project_gradient_batch', recording_project)
    monkeypatch.setattr(helpers.np, 'zeros', recording_zeros)
    model = Xtrapolation(
        orders=[1],
        deriv_config=DerivativeConfig(**xc.XTRA_DERIV),
        extra_config=ExtrapolationConfig(**xc.XTRA_EXTRA),
    )
    bounds = model.prediction_bounds_order1_streamed(
        X,
        fval,
        x0,
        target_batch_size=3,
        direction_batch_size=5,
        support_batch_size=6,
    )
    assert bounds.shape == (len(x0), 1, 3)
    assert leaf_query_shapes
    # Derivative forests hash all n anchors once; the final anchor forest hashes only target batches.
    assert leaf_query_shapes.count(len(X)) == X.shape[1]
    assert all(
        rows <= 3 for rows in leaf_query_shapes[X.shape[1]:]
    )
    assert (len(X), len(X)) not in allocated_shapes
    assert not any(
        len(shape) == 2 and shape[1] == len(X) and shape[0] == len(x0)
        for shape in allocated_shapes
    )
    assert projection_shapes
    assert all(rows <= 6 and cols <= 5 for rows, cols in projection_shapes)


def test_deterministic_and_finite():
    fold, base, f_lgb = _fold()
    a = xc.predict_xtrapolation(fold, f_lgb, base)
    b = xc.predict_xtrapolation(fold, f_lgb, base)
    assert np.array_equal(a.to_numpy(), b.to_numpy())
    assert np.isfinite(a.to_numpy(dtype=float)).all()


def test_single_feature_dataset():
    rng = np.random.RandomState(0)
    n = 400
    X = pd.DataFrame({'x0': rng.uniform(0, 10, n)})
    y = pd.Series(2.0 * X['x0'] + rng.normal(0, 0.3, n), name='y')
    tr, val = X.index[:320], X.index[320:]
    fold = prepare_fold(X, y, tr, val, k=1, q_border=0.90, q_ood=0.90, force_feats=['x0'])
    base = fit_base_lgbm(fold.Z_tr, fold.y_tr)
    pred = xc.predict_xtrapolation(fold, predict_lgbm(base, fold.Z_val), base)
    assert pred.shape == (len(fold.Z_val),)
    assert np.isfinite(pred.to_numpy(dtype=float)).all()


def test_production_configuration_is_the_declared_fixed_paper_era_hybrid():
    assert XTRA_ORDERS == (1,)
    assert XTRA_DERIV['num_trees'] == 200
    assert XTRA_DERIV['no_locpol'] is False
    assert XTRA_DERIV['criteria'] == 'PartialQuadratic'
    assert XTRA_DERIV['pen'] == 0.0
    assert XTRA_DERIV['penalize_intercept'] is True
    assert XTRA_DERIV['rf_pars']['min_samples_leaf'] == 10
    assert XTRA_EXTRA['nn'] == 100
    assert XTRA_EXTRA['dist'] == 'rfnn'
    assert XTRA_EXTRA['num_trees'] == 200
    assert XTRA_EXTRA['alpha'] == 0.0
    assert XTRA_EXTRA['aggregation'] == 'intersection-corrected'
    assert 'min_samples_leaf' not in XTRA_EXTRA['rf_pars']
    assert XTRA_TARGET_BATCH_SIZE == 256
