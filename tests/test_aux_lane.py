"""Two-lane feature matrix: the aux lane reaches the models and nothing else.

Every routing quantity (feature selection, min-max thresholds, elicitation card, generator) comes
from the continuous lane; Integer, Binary and one-hot categorical columns are ordinary model
inputs. These tests pin both halves: the aux lane is encoded and appended, and its presence changes
no routing quantity.
"""

import numpy as np
import pandas as pd
import pytest

from experiments.lib.base_lgbm import fit_base_lgbm
from experiments.lib.data.common import AUX_MAX_LEVELS, encode_aux, finalize, split_columns
from experiments.lib.splits import kfold_indices
from experiments.method.config import K_DEFAULT, Q_BORDER, Q_OOD
from experiments.method.fold_setup import prepare_fold
from experiments.method.gam_generator import _conditional_slopes, generate_synthetic_ood
from experiments.method.gam_rules import LinkSpec, SmoothSpec


# --------------------------------------------------------------------------------------------------
# encode_aux — ordinary preprocessing for the non-routable lane
# --------------------------------------------------------------------------------------------------

def test_encode_aux_passes_numeric_and_boolean_through():
    frame = pd.DataFrame({'count': [1, 2, 3, 4], 'flag': [True, False, True, False]})
    out, dropped = encode_aux(frame)
    assert dropped == []
    assert list(out.columns) == ['count', 'flag']
    assert all(out.dtypes == float)
    assert out['flag'].tolist() == [1.0, 0.0, 1.0, 0.0]


def test_encode_aux_one_hots_low_cardinality_strings():
    frame = pd.DataFrame({'fuel': ['gas', 'diesel', 'gas', 'ev']})
    out, dropped = encode_aux(frame)
    assert dropped == []
    assert list(out.columns) == ['fuel=diesel', 'fuel=ev', 'fuel=gas']   # sorted -> deterministic
    assert out['fuel=gas'].tolist() == [1.0, 0.0, 1.0, 0.0]


def test_encode_aux_drops_identifier_like_columns():
    frame = pd.DataFrame({'name': [f'row{i}' for i in range(AUX_MAX_LEVELS + 1)]})
    out, dropped = encode_aux(frame)
    assert dropped == ['name'] and out.shape[1] == 0


def test_encode_aux_keeps_a_column_exactly_at_the_ceiling():
    frame = pd.DataFrame({'lvl': [f'v{i}' for i in range(AUX_MAX_LEVELS)]})
    out, dropped = encode_aux(frame)
    assert dropped == [] and out.shape[1] == AUX_MAX_LEVELS


def test_encode_aux_marks_missing_only_when_present():
    with_na = pd.DataFrame({'c': ['a', 'b', None, 'a']})
    out, _ = encode_aux(with_na)
    assert 'c=nan' in [str(c) for c in out.columns] or out.shape[1] == 3
    assert out.sum(axis=1).tolist() == [1.0, 1.0, 1.0, 1.0]      # every row still encoded
    without_na = pd.DataFrame({'c': ['a', 'b', 'a', 'a']})
    assert encode_aux(without_na)[0].shape[1] == 2


def test_encode_aux_skips_constant_and_empty_string_columns():
    frame = pd.DataFrame({'same': ['x', 'x', 'x'], 'none': [None, None, None]})
    out, dropped = encode_aux(frame)
    assert sorted(dropped) == ['none', 'same'] and out.shape[1] == 0


# --------------------------------------------------------------------------------------------------
# split_columns / finalize — which lane a column lands in
# --------------------------------------------------------------------------------------------------

def _frame():
    return pd.DataFrame({'a': [1.0, 2.0, 3.0], 'n': [1, 2, 3], 's': ['x', 'y', 'x']})


def test_split_columns_uses_the_type_schema():
    cont, aux = split_columns(_frame(), {'a': 'Continuous', 'n': 'Integer'}, empty_error='none')
    assert cont == ['a'] and aux == ['n', 's']


def test_split_columns_keeps_an_object_column_the_schema_calls_continuous():
    """The schema label decides the lane, so an object column labelled Continuous stays routable
    (UCI communities_crime stores Continuous police columns as objects with '?' markers)."""
    frame = pd.DataFrame({'a': [1.0, 2.0, 3.0], 'q': ['?', '2.5', '?']})
    cont, aux = split_columns(frame, {'a': 'Continuous', 'q': 'Continuous'}, empty_error='none')
    assert cont == ['a', 'q'] and aux == []
    X, _, kept = finalize(frame, pd.Series([1.0, 2.0, 3.0]), 'target',
                          {'a': 'Continuous', 'q': 'Continuous'})
    assert kept == ['a', 'q'] and X['q'].isna().sum() == 2       # '?' -> NaN, column retained


def test_split_columns_sends_an_unlabelled_string_column_to_aux():
    cont, aux = split_columns(_frame(), {'a': 'Continuous'}, empty_error='none')
    assert cont == ['a'] and 's' in aux


def test_split_columns_without_a_schema_keeps_every_numeric_column():
    cont, aux = split_columns(_frame(), None, empty_error='none')
    assert cont == ['a', 'n'] and aux == ['s']


def test_split_columns_raises_when_no_continuous_column_survives():
    with pytest.raises(ValueError, match='dropped'):
        split_columns(_frame(), {'a': 'Integer'}, empty_error='dropped')


def test_finalize_leaves_the_continuous_lane_bit_identical():
    X = pd.DataFrame({'a': [1.0, 2.0, 3.0, 4.0], 'n': [5, 6, 7, 8],
                      's': ['p', 'q', 'p', 'q']})
    y = pd.Series([1.0, 2.0, 3.0, 4.0])
    types = {'a': 'Continuous', 'n': 'Integer'}
    full, y_full, cont = finalize(X, y, 'target', types)
    cont_only, y_cont, _ = finalize(X[['a']], y, 'target', {'a': 'Continuous'})
    assert cont == ['a']
    assert full[cont].equals(cont_only)                          # same values, same order
    assert y_full.equals(y_cont)
    assert list(full.columns) == ['a', 'n', 's=p', 's=q']        # continuous first, aux appended


# --------------------------------------------------------------------------------------------------
# prepare_fold — the aux lane acquires no routing role
# --------------------------------------------------------------------------------------------------

def _two_lane_dgp(n=800, seed=0):
    """y depends on the aux column MORE strongly than on any continuous one, so a router that
    ignored the lane split would select it."""
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0.0, 10.0, n)
    x1 = rng.normal(0.0, 1.0, n)
    grp = rng.integers(0, 3, n)                                  # aux: 3-level integer code
    X = pd.DataFrame({'x0': x0, 'x1': x1, 'grp': grp.astype(float)})
    y = pd.Series(50.0 * grp + 1.0 * x0 + 0.1 * x1 + rng.normal(0.0, 0.2, n))
    return X, y, ['x0', 'x1']


def test_aux_column_is_never_selected_as_a_routing_feature():
    X, y, continuous = _two_lane_dgp()
    tr_idx, val_idx = next(iter(kfold_indices(X, 5, 42)))
    # the aux column really is the most important feature to the model
    gain = fit_base_lgbm(X.loc[tr_idx], y.loc[tr_idx]).booster_.feature_importance('gain')
    assert X.columns[int(np.argmax(gain))] == 'grp'

    fold = prepare_fold(X, y, tr_idx, val_idx, K_DEFAULT, Q_BORDER, Q_OOD, continuous=continuous)
    assert fold.feats == [f for f in fold.feats if f in continuous]   # routed on the lane
    assert 'grp' not in fold.feats
    assert all(feat != 'grp' for feat, _ in fold.routes)         # no route, hence no threshold
    assert all(feat != 'grp' for feat, _ in fold.thr)
    assert fold.aux == frozenset({'grp'})
    assert 'grp' in fold.Z_tr.columns                            # still a model input


def test_adding_an_aux_column_moves_no_routing_quantity():
    X, y, continuous = _two_lane_dgp()
    tr_idx, val_idx = next(iter(kfold_indices(X, 5, 42)))
    with_aux = prepare_fold(X, y, tr_idx, val_idx, K_DEFAULT, Q_BORDER, Q_OOD,
                            continuous=continuous)
    without = prepare_fold(X[continuous], y, tr_idx, val_idx, K_DEFAULT, Q_BORDER, Q_OOD)

    assert with_aux.feats == without.feats
    assert with_aux.thr == without.thr
    assert with_aux.strata_val.tolist() == without.strata_val.tolist()
    assert with_aux.strata_tr.tolist() == without.strata_tr.tolist()
    assert with_aux.routes == without.routes
    for route in with_aux.routes:
        assert np.array_equal(with_aux.border_bands[route], without.border_bands[route])
    # the continuous lane's standardized values are untouched by the extra column
    for col in continuous:
        assert np.allclose(with_aux.Z_tr[col].to_numpy(), without.Z_tr[col].to_numpy())
        assert np.allclose(with_aux.Z_val[col].to_numpy(), without.Z_val[col].to_numpy())


def test_prepare_fold_without_a_lane_keeps_every_column_eligible():
    X, y, _ = _two_lane_dgp()
    tr_idx, val_idx = next(iter(kfold_indices(X, 5, 42)))
    fold = prepare_fold(X, y, tr_idx, val_idx, K_DEFAULT, Q_BORDER, Q_OOD)
    assert fold.aux == frozenset()
    assert fold.feats == ['grp']


# --------------------------------------------------------------------------------------------------
# generator — aux coordinates are held at their observed seed values
# --------------------------------------------------------------------------------------------------

def _gam_fold(n=1200, seed=0):
    """A clean rising signal on x0, so the two-scope gate confirms the elicited direction, with a
    3-level aux code alongside."""
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0.0, 10.0, n)
    grp = rng.integers(0, 3, n).astype(float)
    X = pd.DataFrame({'x0': x0, 'x1': rng.normal(0.0, 1.0, n), 'grp': grp})
    y = pd.Series(1.0 * x0 + 2.0 * grp + rng.normal(0.0, 0.3, n))
    tr_idx, val_idx = next(iter(kfold_indices(X, 5, 42)))
    return prepare_fold(X, y, tr_idx, val_idx, K_DEFAULT, Q_BORDER, Q_OOD,
                        force_feats=['x0'], continuous=['x0', 'x1'])


def test_conditional_slopes_are_zero_on_the_aux_lane():
    fold = _gam_fold()
    slopes = _conditional_slopes(fold, 'x0', 'upper')
    assert slopes['grp'] == 0.0


def test_synthetic_blocks_reuse_the_seed_values_of_aux_coordinates():
    fold = _gam_fold()
    base = fit_base_lgbm(fold.Z_tr, fold.y_tr)
    smooths = {('x0', 'upper'): SmoothSpec(direction=1, regime='steady', confidence=1.0)}
    Z_syn, y_syn, _ = generate_synthetic_ood(fold, smooths, LinkSpec(), base)
    assert len(Z_syn) > 0                                        # the smooth actually fired

    seeds = fold.Z_tr[fold.border_bands[('x0', 'upper')]]
    n_blocks = len(Z_syn) // len(seeds)
    expected = np.tile(seeds['grp'].to_numpy(), n_blocks)
    assert np.array_equal(Z_syn['grp'].to_numpy(), expected)
    # and the aux coordinate never leaves the observed level set
    assert set(np.unique(Z_syn['grp'])) <= set(np.unique(fold.Z_tr['grp']))
