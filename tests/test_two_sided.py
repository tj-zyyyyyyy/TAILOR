"""Two-sided routing: the route vocabulary, the mirrored strata, the firewall on both tails, the
oriented generator, the lower-side shape vocabulary, and the two-sided prior schema.

Folds here run ``sides=('lower',)`` and ``sides=('lower', 'upper')``; the one-sided path is pinned
in ``test_gam.py``, ``test_minmax_router.py`` and ``test_information_firewall.py``, which all pass
``sides=('upper',)`` explicitly. Where a claim is about the two sides agreeing, the assertion is
exact equality rather than a tolerance.

Orientation conventions the mirror section pins: ``x = tau_ood^s + s*u`` is affine, so
``c1 = s*mu'(x)`` absorbs the orientation while ``c2 = (1/2)*s^2*mu''(x)`` does not and
``_link_scale_derivative`` takes no side argument; and the conditional transport slopes are fitted
against the oriented ``u``, so the aux update does not multiply by ``s`` again.
"""

import inspect
import json
import warnings

import numpy as np
import pandas as pd
import pytest

from experiments.lib.base_lgbm import fit_base_lgbm, predict_lgbm
from experiments.lib.config import SIDE_SIGN, SIDES_ALL, SIDES_DEFAULT
from experiments.lib.data import load_raw_numeric
from experiments.lib.splits import kfold_indices
from experiments.method import gam_generator
from experiments.method.elicit_rules import _sided_rule_to_direction, worded_rules_to_stored_schema
from experiments.method.config import (
    CV_SPLITS,
    GAM_DEPTH_MULTIPLIERS,
    GAM_W0,
    K_DEFAULT,
    Q_BORDER,
    Q_OOD,
    RANDOM_STATE,
    RULES_DIRS,
)
from experiments.method.fold_setup import prepare_fold
from experiments.method.gam_corrector import predict_gam
from experiments.method.gam_generator import (
    _conditional_slopes,
    _fan_gijbels_fit,
    _link_scale_derivative,
    _threshold_geometry,
    fit_smooth,
    generate_synthetic_ood,
)
from experiments.method.gam_rules import (
    GAMPrior,
    LinkSpec,
    SmoothSpec,
    from_dict,
    from_json,
    iter_rule_dicts,
    outward_direction,
    to_json,
)
from experiments.method.minmax_router import (
    beyond,
    beyond_any,
    route_keys,
    side_quantile_level,
    strata_labels,
)
from experiments.method.pipeline import run_xy
from tests.conftest import upper_smooths

REAL = LinkSpec()
BOTH = SIDES_ALL                                     # ('lower', 'upper'), also the canonical order
LO, HI = ('x0', 'lower'), ('x0', 'upper')

# Real-data invariants, read from local files (two Kaggle CSVs and the UCI cache). The three keys
# cover the three routing-axis geometries: continuous, discrete, and point-mass degenerate.
REAL_KEYS = ('insurance_usa', 'energy_efficiency', 'life_exp')


# --------------------------------------------------------------------------------------------------
# Control DGPs. x0 is the routing axis; a falling mean makes the two sides different claims:
# outward below the range the target rises (outward direction +1), outward above it it falls (-1).
# --------------------------------------------------------------------------------------------------

def _dgp(mean_fn, n=1200, seed=0, noise=0.3, aux=False):
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0.0, 10.0, n)
    cols = {'x0': x0}
    if aux:
        cols['c'] = 2.0 * x0 + rng.normal(0.0, 0.5, n)     # correlated with the route
        cols['ind'] = rng.normal(0.0, 1.0, n)              # independent nuisance
    else:
        cols |= {f'n{j}': rng.normal(0.0, 1.0, n) for j in range(3)}
    return pd.DataFrame(cols), pd.Series(mean_fn(x0) + rng.normal(0.0, noise, n))


_FALLING = lambda x0: 10.0 - 0.9 * x0                       # noqa: E731  rises outward on the LOWER side
_LO_HUMP_AHEAD = lambda x0: -2.0 * (x0 - 0.5) ** 2          # noqa: E731  peak BELOW tau_ood^- (~1.0)
_LO_HUMP_BEHIND = lambda x0: -1.0 * (x0 - 1.5) ** 2         # noqa: E731  peak still inside the range
_LO_ACCEL = lambda x0: 0.5 * (10.0 - x0) ** 2               # noqa: E731  steepens outward, lower side


def _fold(mean_fn, *, sides=BOTH, n=1200, seed=0, noise=0.3, aux=False, k=K_DEFAULT,
          force_feats=('x0',)):
    X, y = _dgp(mean_fn, n, seed, noise, aux=aux)
    tr, va = next(iter(kfold_indices(X, 5, 42)))
    return prepare_fold(X, y, tr, va, k, Q_BORDER, Q_OOD, force_feats=list(force_feats),
                        sides=sides)


def _base(fold):
    return fit_base_lgbm(fold.Z_tr, fold.y_tr)


def _real_folds(key, sides=BOTH):
    """Every fold of one real dataset under ``sides``. The point-mass warning is expected here."""
    X, y, continuous = load_raw_numeric(key)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Routing feature')
        for tr, va in kfold_indices(X, CV_SPLITS, RANDOM_STATE):
            yield prepare_fold(X, y, tr, va, K_DEFAULT, Q_BORDER, Q_OOD, sides=sides,
                               continuous=continuous)


# --------------------------------------------------------------------------------------------------
# 1. Route vocabulary and strata
# --------------------------------------------------------------------------------------------------

def test_route_keys_order_is_feature_major_side_minor_and_caller_order_free():
    """Route order is a function of (feats, sides) as sets, following SIDES_ALL.

    Threshold freezing, band seeding and synthetic generation each iterate this list independently,
    so the order must not depend on the caller's argument order.
    """
    assert route_keys(['a', 'b'], BOTH) == [('a', 'lower'), ('a', 'upper'),
                                            ('b', 'lower'), ('b', 'upper')]
    # the caller's argument order does not leak into the result
    assert route_keys(['a'], ('upper', 'lower')) == route_keys(['a'], ('lower', 'upper'))
    assert route_keys(['a'], ('upper',)) == [('a', 'upper')]
    assert route_keys(['a'], ('lower',)) == [('a', 'lower')]


def test_route_keys_rejects_empty_unknown_and_duplicate_sides():
    with pytest.raises(ValueError, match='empty'):
        route_keys(['a'], ())
    with pytest.raises(ValueError, match='Unknown routing side'):
        route_keys(['a'], ('uppper',))                       # a typo, not a side
    with pytest.raises(ValueError, match='Unknown routing side'):
        route_keys(['a'], (1,))                              # an int where a label was meant
    with pytest.raises(ValueError, match='Duplicated routing side'):
        route_keys(['a'], ('upper', 'upper'))


def test_side_quantile_level_is_the_only_source_of_the_level():
    """``q`` on the upper side, ``1 - q`` on the lower, deliberately unrounded.

    ``1.0 - 0.9`` is 0.09999999999999998 and pandas interpolates, so ``quantile(0.1)`` and
    ``quantile(1.0 - 0.9)`` disagree in the last bits: rounding would move the lower threshold.
    """
    assert side_quantile_level(0.9, 'upper') == 0.9
    assert side_quantile_level(0.9, 'lower') == 1.0 - 0.9
    assert side_quantile_level(0.9, 'lower') != 0.1          # the unrounded value, on purpose
    s = pd.Series(np.arange(100.0))
    assert s.quantile(side_quantile_level(0.9, 'lower')) != s.quantile(0.1)   # 9.8999... vs 9.9


def test_beyond_is_mirrored_rejects_unknown_sides_and_never_fires_on_nan():
    x = np.array([-1.0, 0.0, 1.0, np.nan])
    assert list(beyond(x, 0.0, 'upper')) == [False, True, True, False]       # x >= tau
    assert list(beyond(x, 0.0, 'lower')) == [True, True, False, False]       # x <= tau
    # an unrecognized side must raise rather than fall through to one of the two comparisons:
    # callers reach this with hand-built route lists
    for bad in ('uppper', 'Upper', 1, None):
        with pytest.raises(ValueError, match='unknown routing side'):
            beyond(x, 0.0, bad)
    # NaN is never ood and never a band member, on either side
    for side in BOTH:
        assert not beyond(np.array([np.nan]), 0.0, side)[0]


def test_one_sided_strata_are_the_hardcoded_upper_bands():
    """``sides=('upper',)``: one upper band, with the labels spelled out rather than recomputed."""
    Z = pd.DataFrame({'x0': np.arange(10.0)})
    got = list(strata_labels(Z, route_keys(['x0'], ('upper',)), {HI: (7.0, 9.0)}))
    assert got == ['core'] * 7 + ['border', 'border', 'ood']


def test_two_sided_strata_are_the_hardcoded_union_of_both_bands():
    """Both sides ORed: closed at each threshold going outward, mirror-symmetric."""
    Z = pd.DataFrame({'x0': np.arange(10.0)})
    thr = {LO: (2.0, 0.0), HI: (7.0, 9.0)}
    got = list(strata_labels(Z, route_keys(['x0'], BOTH), thr))
    assert got == ['ood', 'border', 'border', 'core', 'core', 'core', 'core',
                   'border', 'border', 'ood']


def test_strata_labels_rejects_a_bare_feature_name_list():
    """A bare ``['x0']`` where routes are expected raises rather than mis-stratifying silently.

    ``for feat, side in routes`` unpacks a 2-character name into ``('x', '0')``, which ``beyond``
    rejects; a longer name fails to unpack. Which check trips first varies, so only the refusal is
    pinned.
    """
    Z = pd.DataFrame({'x': np.arange(10.0), 'x0': np.arange(10.0)})
    with pytest.raises((ValueError, KeyError, TypeError)):
        strata_labels(Z, ['x0'], {'x0': (7.0, 9.0)})


def test_default_sides_holds_out_both_ends():
    """An unflagged run holds out both ends of every routing axis.

    Pinned as an exact tuple: the default is what every deliverable inherits, so a caller spelling
    ``('upper',)`` is departing from it on purpose."""
    assert tuple(SIDES_DEFAULT) == ('lower', 'upper')
    assert SIDES_ALL == ('lower', 'upper') and SIDE_SIGN == {'lower': -1, 'upper': +1}


@pytest.mark.parametrize('key', REAL_KEYS)
def test_threshold_ordering_invariant_on_real_data(key):
    """tau_ood^- < tau_border^- <= tau_border^+ < tau_ood^+ on every fold.

    The outer bounds are strict because tau_border is a quantile of the retained rows, which lie
    strictly inside both OOD thresholds; the inner pair may coincide on a concentrated marginal.
    """
    for fold in _real_folds(key):
        feat = fold.feats[0]
        tb_lo, to_lo = fold.thr[(feat, 'lower')]
        tb_hi, to_hi = fold.thr[(feat, 'upper')]
        assert to_lo < tb_lo, f'{key}: tau_border^- must sit inward of tau_ood^-'
        assert tb_lo <= tb_hi, f'{key}: the two border thresholds crossed'
        assert tb_hi < to_hi, f'{key}: tau_border^+ must sit inward of tau_ood^+'


@pytest.mark.parametrize('key', REAL_KEYS)
def test_band_identity_at_k1_on_real_data(key):
    """G3: at k=1 the two raw border bands partition the border stratum exactly.

    The retained rows carry no ood stratum, so ``band_lower | band_upper == (strata_tr ==
    'border')``. The bands can only share a row when the border thresholds cross, which the ordering
    invariant forbids.
    """
    for fold in _real_folds(key):
        feat = fold.feats[0]
        lo = fold.border_bands[(feat, 'lower')]
        hi = fold.border_bands[(feat, 'upper')]
        border = (fold.strata_tr == 'border').to_numpy()
        assert (fold.strata_tr == 'ood').sum() == 0
        assert np.array_equal(lo | hi, border), f'{key}: bands are not the border stratum'
        tb_lo, tb_hi = fold.thr[(feat, 'lower')][0], fold.thr[(feat, 'upper')][0]
        assert bool((lo & hi).any()) == (tb_lo >= tb_hi)     # overlap iff the thresholds cross
        assert lo.sum() > 0 and hi.sum() > 0


def test_ood_implies_border_per_route_so_the_cascade_composes_at_k3():
    """G4: the OR-over-routes cascade is well posed for any k and any sides.

    ``is_ood`` implies ``is_border`` route by route (upper: x >= tau_ood^+ implies
    x >= tau_border^+, lower mirrored), and an implication survives an OR, so no point is ood
    without being border-eligible.
    """
    rng = np.random.default_rng(0)
    n = 1600
    X = pd.DataFrame({f'x{j}': rng.uniform(0.0, 10.0, n) for j in range(3)}
                     | {'n0': rng.normal(0.0, 1.0, n)})
    y = pd.Series(X['x0'] + X['x1'] + X['x2'] + rng.normal(0.0, 0.3, n))
    tr, va = next(iter(kfold_indices(X, 5, 42)))
    fold = prepare_fold(X, y, tr, va, 3, Q_BORDER, Q_OOD,
                        force_feats=['x0', 'x1', 'x2'], sides=BOTH)
    assert fold.routes == tuple(route_keys(['x0', 'x1', 'x2'], BOTH)) and len(fold.routes) == 6
    Z = fold.Z_val
    for route in fold.routes:
        feat, side = route
        tau_border, tau_ood = fold.thr[route]
        col = Z[feat].to_numpy(dtype=float)
        route_ood = beyond(col, tau_ood, side)
        assert route_ood.sum() > 0                                    # the route is live
        assert np.all(beyond(col, tau_border, side)[route_ood])       # ood subset of border
    # the cascade the router actually applies matches the OR of those per-route predicates
    is_ood = beyond_any(Z, fold.routes, {r: fold.thr[r][1] for r in fold.routes})
    is_border = beyond_any(Z, fold.routes, {r: fold.thr[r][0] for r in fold.routes})
    strata = fold.strata_val.to_numpy()
    assert np.array_equal(strata == 'ood', is_ood)
    assert np.array_equal(strata == 'core', ~is_border)
    assert np.array_equal(strata == 'border', is_border & ~is_ood)


# --------------------------------------------------------------------------------------------------
# 2. Information firewall with both tails dropped
# --------------------------------------------------------------------------------------------------

# ``aux`` is a set of column names (the non-continuous lane), derived from the loader's lane split
# and the retained frame's columns, so it carries no rows across the firewall.
_FOLD_FIELDS = {'Z_tr', 'y_tr', 'strata_tr', 'core_tr', 'Z_val', 'y_val', 'strata_val', 'core_val',
                'feats', 'sides', 'routes', 'thr', 'border_bands', 'aux'}


def test_two_sided_firewall_drops_both_tails_and_exposes_no_pre_drop_arrays():
    """With both sides active, only the retained middle reaches anything estimated.

    Sentinel aux values sit on the four rows the two tails drop, so the retained aux column must be
    the plain standardization of 2..7 that this test recomputes.
    """
    route = np.arange(12, dtype=float)
    X = pd.DataFrame({
        'route': route,
        # sentinels on rows 0,1 (lower-dropped) and 8,9 (upper-dropped)
        'aux': [-1e4, -2e4, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 1e4, 2e4, 10.0, 11.0],
        'constant': 3.0,
        'all_nan': np.nan,
    })
    y = pd.Series(100.0 + route)
    tr, val = X.index[:10], X.index[10:]

    fold = prepare_fold(X, y, tr, val, k=1, q_border=0.60, q_ood=0.80,
                        force_feats=['route'], sides=BOTH)

    # pass 1: tau_ood per side on the complete train fold, at that side's own level
    train_route = pd.Series(np.arange(10.0))
    tau_ood = {s: float(train_route.quantile(side_quantile_level(0.80, s))) for s in BOTH}
    dropped = [i for i in range(10)
               if any(beyond(np.array([float(i)]), tau_ood[s], s)[0] for s in BOTH)]
    assert dropped == [0, 1, 8, 9]                                  # both tails, two rows each
    retained = np.arange(2.0, 8.0)
    assert list(fold.Z_tr.index) == [2, 3, 4, 5, 6, 7]
    assert list(fold.y_tr.to_numpy()) == list(100.0 + retained)
    assert not set(fold.y_tr.to_numpy()) & {100.0, 101.0, 108.0, 109.0}   # dropped y unreachable

    # every retained routing value lies strictly inside both frozen OOD thresholds
    raw = X.loc[fold.Z_tr.index, 'route'].to_numpy(dtype=float)
    assert np.all((raw > tau_ood['lower']) & (raw < tau_ood['upper']))

    # pass 2: tau_border per side from the retained rows only, through the retained scaler
    mean, scale = retained.mean(), retained.std(ddof=0)
    ret = pd.Series(retained)
    for side in BOTH:
        tau_border = float(ret.quantile(side_quantile_level(0.60, side)))
        expected = tuple((q - mean) / scale for q in (tau_border, tau_ood[side]))
        assert np.allclose(fold.thr[('route', side)], expected), side
    # the discarded sentinels cannot influence the definitive aux scaler
    assert np.allclose(fold.Z_tr['aux'].to_numpy(), (retained - mean) / scale)

    assert set(fold.thr) == {('route', 'lower'), ('route', 'upper')}
    assert set(fold.border_bands) == set(fold.thr)
    assert fold.sides == BOTH and fold.feats == ['route']
    # no field on FoldData carries pre-drop rows; an exact set, so a new field gets reviewed
    assert set(fold._fields) == _FOLD_FIELDS
    assert not hasattr(fold, 'feature_thr')


# --------------------------------------------------------------------------------------------------
# 3. Generator mirror invariance (the decisive test for both sign traps)
# --------------------------------------------------------------------------------------------------

def _mirror_fold(fold, route_feat):
    """The same fold with ``route_feat`` negated and its upper route relabeled as the lower route.

    Mirroring an existing fold keeps the two folds on exactly the same rows, which re-running
    ``prepare_fold`` on negated data would not (``Q_{1-q}(-x)`` and ``-Q_q(x)`` differ in the last
    bits). The band mask transfers unchanged: ``x >= tau_border`` and ``-x <= -tau_border`` are the
    same predicate, as are ``x < tau_ood`` and ``-x > -tau_ood``.
    """
    Z_tr = fold.Z_tr.copy()
    Z_tr[route_feat] = -Z_tr[route_feat].to_numpy(dtype=float)
    Z_val = fold.Z_val.copy()
    Z_val[route_feat] = -Z_val[route_feat].to_numpy(dtype=float)
    tau_border, tau_ood = fold.thr[(route_feat, 'upper')]
    return fold._replace(
        Z_tr=Z_tr, Z_val=Z_val, sides=('lower',), routes=((route_feat, 'lower'),),
        thr={(route_feat, 'lower'): (-tau_border, -tau_ood)},
        border_bands={(route_feat, 'lower'): fold.border_bands[(route_feat, 'upper')]},
    )


class _MirrorModel:
    """f_LGB composed with the mirror: undo the negation, then ask the original model.

    Wrapping keeps ``f(mirror(x)) == f(x)`` exactly, so the mirror tests can demand exact label
    equality. A refit on the mirrored frame would not: bin edges come from the sorted values and the
    split test is ``<=``, neither symmetric under negation.
    """

    def __init__(self, model, route_feat):
        self._model, self._route = model, route_feat

    def predict(self, X):
        Xu = X.copy()
        Xu[self._route] = -Xu[self._route].to_numpy(dtype=float)
        return self._model.predict(Xu)


def test_link_scale_derivative_takes_no_side_argument():
    """``c2`` does not flip between sides, only ``c1``; pinned by signature and by value.

    The oriented reparameterization is affine, so the ``mu'`` term of the second-derivative chain
    rule vanishes and ``s`` cancels in ``c1^2``. Both returns are therefore already the outward
    link-scale derivatives on either side, and ``_link_scale_derivative`` needs no side argument.

    The value check is the stronger of the two: on an exact quadratic the order-2 read is identical
    on the two sides while the order-1 read is the outward derivative on each, which no placement of
    a stray ``s`` at any frame satisfies.
    """
    assert list(inspect.signature(_link_scale_derivative).parameters) == \
        ['fit', 'order', 'link', 'eps']

    # mu(x) = a0 + a1 x + a2 x^2 sampled densely, so the local fits recover the analytic coefficients
    a0, a1, a2 = 3.0, 1.5, -0.25
    x = np.linspace(0.0, 10.0, 4001)
    mu = a0 + a1 * x + a2 * x ** 2
    tau_hi, tau_lo = float(np.quantile(x, 0.90)), float(np.quantile(x, 0.10))
    reads, raw_slope = {}, {}
    for side, tau, tau_b in (('upper', tau_hi, float(np.quantile(x, 0.80))),
                             ('lower', tau_lo, float(np.quantile(x, 0.20)))):
        s = SIDE_SIGN[side]
        band = (x < tau) & (x >= tau_b) if s > 0 else (x > tau) & (x <= tau_b)
        # un-oriented OLS slope of mu on x over the same band, i.e. mu' at the window's midpoint
        # rather than at tau; measured rather than hardcoded so the test is about orientation only
        raw_slope[side] = float(np.polyfit(x[band], mu[band], 1)[0])
        for order in (1, 2):
            fit = _fan_gijbels_fit(x, mu, tau_b, tau, order, 'threshold', s)
            reads[side, order] = _link_scale_derivative(fit, order, REAL, None)

    # order 1 is the outward derivative = raw slope * s: unchanged upward, negated downward
    assert reads['upper', 1] == pytest.approx(+raw_slope['upper'], rel=1e-9)
    assert reads['lower', 1] == pytest.approx(-raw_slope['lower'], rel=1e-9)
    # order 2 is side-invariant (s^2 = 1) and equals mu'' = 2*a2 under the identity link
    assert reads['upper', 2] == pytest.approx(2.0 * a2, abs=1e-9)
    assert reads['lower', 2] == pytest.approx(2.0 * a2, abs=1e-9)
    assert reads['upper', 2] == pytest.approx(reads['lower', 2], abs=1e-12)


@pytest.mark.parametrize('spec', [
    SmoothSpec(1, 'steady', confidence=0.7),
    SmoothSpec(1, 'decelerating', confidence=1.0),
    SmoothSpec(1, 'accelerating', confidence=0.5),
])
def test_generator_is_exactly_mirror_invariant(spec):
    """Negate the routing feature, move the same spec to the opposite side: identical output.

    Labels, weights and every non-routing coordinate are bit-identical and the routing coordinate
    is exactly negated, which pins both orientation conventions at once: a stray ``s`` in the chain
    rule changes the betas, one in the aux transport moves the correlated coordinates the wrong way.
    """
    fold = _fold(lambda x0: 1.0 * x0, sides=('upper',), aux=True, n=1400)
    mirrored = _mirror_fold(fold, 'x0')
    base = _base(fold)

    up = fit_smooth(fold, 'x0', 'upper', spec, REAL)
    lo = fit_smooth(mirrored, 'x0', 'lower', spec, REAL)
    assert up != (0.0, 0.0)                                  # the fixture really does fit
    assert up == lo                                          # exact, not allclose

    assert _conditional_slopes(fold, 'x0', 'upper') == _conditional_slopes(mirrored, 'x0', 'lower')

    Z_up, y_up, w_up = generate_synthetic_ood(fold, {HI: spec}, REAL, base)
    Z_lo, y_lo, w_lo = generate_synthetic_ood(mirrored, {LO: spec}, REAL,
                                              _MirrorModel(base, 'x0'))
    assert len(Z_up) > 0 and len(Z_lo) == len(Z_up)
    assert list(Z_lo.columns) == list(Z_up.columns)
    np.testing.assert_array_equal(y_lo.to_numpy(), y_up.to_numpy())
    np.testing.assert_array_equal(w_lo, w_up)
    np.testing.assert_array_equal(Z_lo['x0'].to_numpy(), -Z_up['x0'].to_numpy())
    for feat in ('c', 'ind'):
        np.testing.assert_array_equal(Z_lo[feat].to_numpy(), Z_up[feat].to_numpy())


def test_mirror_route_placement_and_geometry_are_oriented():
    """The lower side reads its own oriented geometry: ``side_sign = -1``, and every synthetic
    routing coordinate lies strictly below tau_ood^-, as far out as the upper side reaches above."""
    fold = _fold(lambda x0: 1.0 * x0, sides=('upper',), aux=True, n=1400)
    mirrored = _mirror_fold(fold, 'x0')
    _, to_up, s_up = _threshold_geometry(fold, 'x0', 'upper')
    _, to_lo, s_lo = _threshold_geometry(mirrored, 'x0', 'lower')
    assert (s_up, s_lo) == (+1, -1)
    assert to_lo == -to_up
    spec = SmoothSpec(1, 'steady', confidence=1.0)
    Z_lo, _, _ = generate_synthetic_ood(mirrored, {LO: spec}, REAL,
                                        _MirrorModel(_base(fold), 'x0'))
    assert np.all(Z_lo['x0'].to_numpy() < to_lo)             # outward on the lower side is down


# --------------------------------------------------------------------------------------------------
# 4. Lower-side shape vocabulary
#
# The regime words are read outward, so one word means one thing at either end of an axis. On a mean
# that falls in x0 the target rises outward below the range, hence direction=+1 on the lower side
# and direction=-1 on the upper side of the same DGP.
# --------------------------------------------------------------------------------------------------

def test_outward_direction_is_side_free_and_validates_the_side():
    """``direction`` is already the outward direction on either side.

    mu(u) is fitted in the oriented coordinate and the gate's required sign is omega_g * a with no
    factor of s, so a is itself outward. An unknown side raises rather than reading as "no
    reorientation".
    """
    for spec in (SmoothSpec(1, 'steady'), SmoothSpec(-1, 'turning'), SmoothSpec(0, 'steady')):
        assert outward_direction(spec, 'lower') == outward_direction(spec, 'upper') == spec.direction
    with pytest.raises(ValueError, match='unknown feature side'):
        outward_direction(SmoothSpec(1, 'steady'), 'uppper')


def test_lower_side_steady_injects_with_labels_rising_in_depth():
    fold = _fold(_FALLING)
    base = _base(fold)
    spec = SmoothSpec(1, 'steady', confidence=1.0)           # outward-rising below the range
    beta1, beta2 = fit_smooth(fold, 'x0', 'lower', spec, REAL)
    assert beta1 > 0 and beta2 == 0.0
    Z_syn, y_syn, _ = generate_synthetic_ood(fold, {LO: spec}, REAL, base)
    tau_ood = fold.thr[LO][1]
    assert len(Z_syn) > 0 and np.all(Z_syn['x0'].to_numpy() < tau_ood)
    # labels increase with outward depth, i.e. as the routing coordinate falls further below tau_ood
    n_seed = len(Z_syn) // len(GAM_DEPTH_MULTIPLIERS)
    blocks = y_syn.to_numpy().reshape(len(GAM_DEPTH_MULTIPLIERS), n_seed)
    for j in range(1, len(GAM_DEPTH_MULTIPLIERS)):           # the grid is sorted ascending
        assert np.all(blocks[j] > blocks[j - 1])


def test_lower_side_wrong_direction_is_vetoed_and_the_upper_side_mirrors_it():
    """One DGP, opposite outward directions: +1 fits below the range, -1 above it, and each side
    vetoes the other's sign."""
    fold = _fold(_FALLING)
    base = _base(fold)
    assert fit_smooth(fold, 'x0', 'lower', SmoothSpec(1, 'steady'), REAL)[0] > 0
    assert fit_smooth(fold, 'x0', 'lower', SmoothSpec(-1, 'steady'), REAL) == (0.0, 0.0)
    assert fit_smooth(fold, 'x0', 'upper', SmoothSpec(-1, 'steady'), REAL)[0] < 0
    assert fit_smooth(fold, 'x0', 'upper', SmoothSpec(1, 'steady'), REAL) == (0.0, 0.0)
    # and at the generator: the vetoed side injects nothing while the other side does
    wrong = generate_synthetic_ood(fold, {LO: SmoothSpec(-1, 'steady', confidence=1.0)}, REAL, base)
    assert len(wrong[0]) == 0 and len(wrong[1]) == 0 and len(wrong[2]) == 0
    right = generate_synthetic_ood(fold, {LO: SmoothSpec(1, 'steady', confidence=1.0)}, REAL, base)
    assert len(right[0]) > 0                                 # companion: the fixture does inject


def test_lower_side_decelerating_labels_are_concave_in_depth():
    """``decelerating`` means levelling off further out on either side: the log family with
    beta1 > 0 gives strictly increasing but concave labels along the depth grid."""
    fold = _fold(_FALLING)
    spec = SmoothSpec(1, 'decelerating', confidence=1.0)
    Z_syn, y_syn, _ = generate_synthetic_ood(fold, {LO: spec}, REAL, _base(fold))
    assert len(Z_syn) > 0
    n_seed = len(Z_syn) // len(GAM_DEPTH_MULTIPLIERS)
    blocks = y_syn.to_numpy().reshape(len(GAM_DEPTH_MULTIPLIERS), n_seed)
    steps = np.diff(blocks, axis=0)                          # depth grid 0.5, 1, 2, 3
    assert np.all(steps > 0)                                 # still rising outward
    # concave in depth: per unit of lambda the increment shrinks as the grid moves out
    per_lam = steps / np.diff(np.asarray(sorted(GAM_DEPTH_MULTIPLIERS)))[:, None]
    assert np.all(np.diff(per_lam, axis=0) < 0)


def test_lower_side_turning_reverses_at_a_positive_outward_depth():
    """``turning`` needs no per-side case: s2 = -s1 with positive magnitudes gives beta1*beta2 < 0,
    so d* = -beta1/(2*beta2) is a positive outward depth on both sides. Peak-behind still abstains."""
    ahead = _fold(_LO_HUMP_AHEAD)                            # peak below tau_ood^-, i.e. ahead
    spec = SmoothSpec(1, 'turning', confidence=1.0)
    beta1, beta2 = fit_smooth(ahead, 'x0', 'lower', spec, REAL)
    assert beta1 > 0 and beta2 < 0                           # rising then cresting outward
    assert -beta1 / (2.0 * beta2) > 0.0                      # the turn is at a positive depth
    assert len(generate_synthetic_ood(ahead, {LO: spec}, REAL, _base(ahead))[0]) > 0
    behind = _fold(_LO_HUMP_BEHIND)                          # peak still inside the range
    assert fit_smooth(behind, 'x0', 'lower', spec, REAL) == (0.0, 0.0)


def test_lower_side_accelerating_confirms_curvature_or_degrades_to_linear():
    """``accelerating`` means steepening further out. Curvature is optional (poly2 -> linear weakens
    in the same direction); the direction is not, so a vetoed slope abstains entirely."""
    steep = _fold(_LO_ACCEL, noise=0.0)
    spec = SmoothSpec(1, 'accelerating', confidence=1.0)
    beta1, beta2 = fit_smooth(steep, 'x0', 'lower', spec, REAL)
    assert beta1 > 0 and beta2 > 0                            # confirmed acceleration outward
    linear = _fold(_FALLING)                                  # no curvature to confirm
    b1l, b2l = fit_smooth(linear, 'x0', 'lower', spec, REAL)
    # linear fallback: beta1 kept, curvature only weakens toward 0; on a noisy linear tail the
    # second-order gate passes at a negligible magnitude rather than exactly 0
    assert b1l > 0 and b2l >= 0.0
    assert b2l < 0.05 * b1l
    assert fit_smooth(linear, 'x0', 'lower', SmoothSpec(-1, 'accelerating'), REAL) == (0.0, 0.0)


# --------------------------------------------------------------------------------------------------
# 5. Two-sided end to end
# --------------------------------------------------------------------------------------------------

def test_no_tail_transport_ablation_places_rows_outward_on_both_sides(monkeypatch):
    """The ablation arm places the routing coordinate itself, so it carries its own orientation.

    ``_feature_blocks``' ``no_tail_transport`` branch freezes the aux coordinates at the depth-0
    anchor and advances only the routing coordinate, outward on whichever side it is running.
    """
    monkeypatch.setattr(gam_generator, '_ABLATION', 'no_tail_transport')
    fold = _fold(_FALLING)
    smooths = {LO: SmoothSpec(1, 'steady', confidence=1.0),
               HI: SmoothSpec(-1, 'steady', confidence=1.0)}
    Z_syn, _, _ = generate_synthetic_ood(fold, smooths, REAL, _base(fold))
    route = Z_syn['x0'].to_numpy(dtype=float)
    tau_lo, tau_hi = fold.thr[LO][1], fold.thr[HI][1]
    assert len(Z_syn) > 0
    # every row is strictly beyond one frontier or the other, and both sides are represented
    assert np.all((route < tau_lo) | (route > tau_hi))
    assert (route < tau_lo).sum() > 0 and (route > tau_hi).sum() > 0
    # the aux coordinates are frozen at the anchor: exactly one value per side per column
    for col in [c for c in Z_syn.columns if c != 'x0']:
        for mask in ((route < tau_lo), (route > tau_hi)):
            per_depth = Z_syn.loc[mask, col].to_numpy(dtype=float)
            assert np.unique(np.round(per_depth, 12)).size <= len(per_depth) // len(
                GAM_DEPTH_MULTIPLIERS) + 1


def test_transport_slopes_are_oriented_so_aux_moves_outward_on_both_sides():
    """The fitted transport slope already carries ``s``, pinned without the mirror machinery.

    ``_conditional_slopes`` regresses each aux on the oriented depth, so for an aux that rises with
    the route (``c = 2 x0 + noise``) the slope is positive on the upper side and negative on the
    lower, and the transported coordinate moves outward at both ends.
    """
    fold = _fold(_FALLING, aux=True)
    slopes = {side: _conditional_slopes(fold, 'x0', side) for side in BOTH}
    # oriented slope of the positively-correlated aux: positive upward, negative downward
    assert slopes['upper']['c'] > 0.0
    assert slopes['lower']['c'] < 0.0
    smooths = {LO: SmoothSpec(1, 'steady', confidence=1.0),
               HI: SmoothSpec(-1, 'steady', confidence=1.0)}
    Z_syn, _, _ = generate_synthetic_ood(fold, smooths, REAL, _base(fold))
    route = Z_syn['x0'].to_numpy(dtype=float)
    c = Z_syn['c'].to_numpy(dtype=float)
    lo, hi = route < fold.thr[LO][1], route > fold.thr[HI][1]
    assert lo.sum() > 0 and hi.sum() > 0
    # the aux tracks the route in raw terms on both sides: deeper out below gives a smaller c,
    # deeper out above a larger one
    assert np.corrcoef(route[lo], c[lo])[0, 1] > 0.5
    assert np.corrcoef(route[hi], c[hi])[0, 1] > 0.5
    assert c[lo].mean() < c[hi].mean()


def test_two_sided_generation_pools_both_tails_with_per_side_confidence():
    """Both routes realized in ``fold.routes`` order (lower first), each with its own weight."""
    fold = _fold(_FALLING)
    base = _base(fold)
    smooths = {LO: SmoothSpec(1, 'steady', confidence=0.9),
               HI: SmoothSpec(-1, 'steady', confidence=0.4)}
    Z_syn, y_syn, w_syn = generate_synthetic_ood(fold, smooths, REAL, base)
    to_lo, to_hi = fold.thr[LO][1], fold.thr[HI][1]
    route = Z_syn['x0'].to_numpy(dtype=float)
    assert np.any(route < to_lo) and np.any(route > to_hi)    # rows strictly beyond BOTH thresholds
    assert np.all((route < to_lo) | (route > to_hi))          # and never in between
    # decomposition: the pooled frame is the two per-route frames concatenated in routes order
    only_lo = generate_synthetic_ood(fold, {LO: smooths[LO]}, REAL, base)
    only_hi = generate_synthetic_ood(fold, {HI: smooths[HI]}, REAL, base)
    assert len(only_lo[0]) > 0 and len(only_hi[0]) > 0
    pd.testing.assert_frame_equal(
        Z_syn, pd.concat([only_lo[0], only_hi[0]], ignore_index=True))
    np.testing.assert_allclose(
        y_syn.to_numpy(), np.concatenate([only_lo[1].to_numpy(), only_hi[1].to_numpy()]))
    # per-side confidence reaches the weights: two distinct values, in routes order
    assert np.allclose(w_syn[:len(only_lo[0])], GAM_W0 * 0.9)
    assert np.allclose(w_syn[len(only_lo[0]):], GAM_W0 * 0.4)


def test_a_one_sided_prior_on_a_two_sided_fold_injects_on_that_side_only():
    """A rule set covering one side only injects on that side; the unrouted half stays dormant."""
    fold = _fold(_FALLING)
    base = _base(fold)
    upper_only = generate_synthetic_ood(
        fold, upper_smooths({'x0': SmoothSpec(-1, 'steady', confidence=1.0)}), REAL, base)
    assert len(upper_only[0]) > 0
    assert np.all(upper_only[0]['x0'].to_numpy() > fold.thr[HI][1])
    lower_only = generate_synthetic_ood(
        fold, {LO: SmoothSpec(1, 'steady', confidence=1.0)}, REAL, base)
    assert len(lower_only[0]) > 0
    assert np.all(lower_only[0]['x0'].to_numpy() < fold.thr[LO][1])
    # the two sides inject on disjoint sites, and neither is the pooled set on its own
    both = generate_synthetic_ood(
        fold, {LO: SmoothSpec(1, 'steady', confidence=1.0),
               HI: SmoothSpec(-1, 'steady', confidence=1.0)}, REAL, base)
    assert len(both[0]) == len(upper_only[0]) + len(lower_only[0])


def test_all_abstaining_two_sided_prior_is_exactly_plain_lgbm():
    fold = _fold(_FALLING)
    base = _base(fold)
    f_lgb = predict_lgbm(base, fold.Z_val)
    dead = {LO: SmoothSpec(0, 'steady'), HI: SmoothSpec(0, 'steady')}
    out = predict_gam(fold, dead, REAL, f_lgb, base)
    np.testing.assert_array_equal(out.to_numpy(), np.asarray(f_lgb, dtype=float))
    # companion: the same two-sided fold and base model do move the ood rows under live rules
    live = predict_gam(fold, {LO: SmoothSpec(1, 'steady', confidence=1.0),
                              HI: SmoothSpec(-1, 'steady', confidence=1.0)}, REAL, f_lgb, base)
    ood = fold.strata_val.to_numpy() == 'ood'
    assert ood.any() and not np.allclose(live.to_numpy()[ood], np.asarray(f_lgb, dtype=float)[ood])


def test_core_preservation_survives_two_sidedness():
    """gam is deployed ood-only, so RMSE_core and RMSE_border are exactly the LightGBM values even
    though the border stratum is two disjoint windows and the ood stratum pools both tails."""
    X, y = _dgp(_FALLING)
    prior = GAMPrior(dataset_key='dgp', dataset_label='DGP', link=REAL,
                     smooths={LO: SmoothSpec(1, 'steady', confidence=0.9),
                              HI: SmoothSpec(-1, 'steady', confidence=0.4)})
    t = run_xy(X, y, dataset_key='dgp', dataset_label='DGP', route_feature='x0',
               gam_prior=prior, only=('gam',), sides=BOTH).set_index('model')
    assert float(t.loc['gam', 'RMSE_core']) == float(t.loc['lgbm', 'RMSE_core'])
    assert float(t.loc['gam', 'RMSE_border']) == float(t.loc['lgbm', 'RMSE_border'])
    # companion: the ood column did move, so the two exact equalities are the deployment mask
    assert float(t.loc['gam', 'RMSE_ood']) != float(t.loc['lgbm', 'RMSE_ood'])
    # both tails are in the pooled ood stratum, so it is roughly twice the one-sided share
    one = run_xy(X, y, dataset_key='dgp', dataset_label='DGP', route_feature='x0',
                 gam_prior=prior, only=('gam',), sides=('upper',)).set_index('model')
    assert float(t.loc['lgbm', 'n_ood']) > 1.7 * float(one.loc['lgbm', 'n_ood'])


# --------------------------------------------------------------------------------------------------
# 6. Guards
# --------------------------------------------------------------------------------------------------

def test_prepare_fold_raises_when_both_sides_empty_the_retained_fold():
    """Two-sided routing on a near-binary axis can hold out both groups and empty the retained fold,
    which raises; one-sided routing on the same axis keeps the low group."""
    route = np.concatenate([np.zeros(40), np.ones(40), np.array([0.0, 1.0, 0.0, 1.0])])
    X = pd.DataFrame({'route': route, 'aux': np.arange(float(len(route)))})
    y = pd.Series(np.arange(float(len(route))))
    tr, val = X.index[:80], X.index[80:]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Routing feature')
        with pytest.raises(ValueError, match='No train rows retained'):
            prepare_fold(X, y, tr, val, 1, 0.80, 0.90, force_feats=['route'], sides=BOTH)
        # companion: the same fixture one-sided keeps the low group
        fold = prepare_fold(X, y, tr, val, 1, 0.80, 0.90, force_feats=['route'], sides=('upper',))
    assert len(fold.Z_tr) == 40


def test_point_mass_on_one_side_warns_but_still_runs():
    """A large point mass at a side's ood quantile is swept into that band by the weak inequality:
    the fold warns and still completes."""
    route = np.concatenate([np.zeros(60), np.arange(1.0, 41.0)])
    X = pd.DataFrame({'route': route, 'aux': np.arange(float(len(route)))})
    y = pd.Series(2.0 * route)
    with pytest.warns(UserWarning, match=r"'route' on its lower side holds out"):
        fold = prepare_fold(X, y, X.index[:80], X.index[80:], 1, 0.80, 0.90,
                            force_feats=['route'], sides=BOTH)
    assert len(fold.Z_tr) > 0


def test_threshold_geometry_raises_for_a_route_the_fold_never_froze():
    """A missing route is a caller error: it raises rather than returning None, which every caller
    would read as an abstention."""
    fold = _fold(_FALLING, sides=('upper',))
    assert _threshold_geometry(fold, 'x0', 'upper') is not None
    with pytest.raises(KeyError, match='no route'):
        _threshold_geometry(fold, 'x0', 'lower')
    with pytest.raises(KeyError, match='no route'):
        _threshold_geometry(fold, 'n0', 'upper')              # a non-routing feature
    # companion: a fold that does carry the route still injects
    two = _fold(_FALLING, sides=BOTH)
    assert len(generate_synthetic_ood(
        two, {LO: SmoothSpec(1, 'steady', confidence=1.0)}, REAL, _base(two))[0]) > 0


@pytest.mark.parametrize('argv,flag', [
    (['--catalog', 'all', '--sides', 'upper'], '--sides'),
    (['--sides', 'lower'], '--sides'),
    (['--k', '3'], '--k'),
    (['--catalog', 'all', '--q-ood', '0.95'], '--q-ood'),
])
def test_run_benchmark_refuses_an_off_protocol_run_without_out(monkeypatch, argv, flag):
    """A fresh run writes <out>/table_core_border_ood.csv unconditionally and --out defaults to the
    published directory, so any knob that moves the folds or the strata is refused rather than
    warned about.

    ``run_dataset`` is stubbed so this test cannot touch a published directory even if the guard it
    asserts is broken.
    """
    from experiments.method import run_benchmark

    def _refuse(*a, **k):
        raise AssertionError('run_dataset must not be reached: the refusal should precede all work')

    monkeypatch.setattr(run_benchmark, 'run_dataset', _refuse)
    monkeypatch.setattr('sys.argv', ['run_benchmark', *argv])
    with pytest.raises(SystemExit) as exc:
        run_benchmark.main()
    message = str(exc.value)
    assert 'refusing to write an off-protocol run' in message
    assert flag in message and 'results/paper/runs/' in message


# --------------------------------------------------------------------------------------------------
# 7. Prior schema: the nested per-side spelling and the legacy flat one
# --------------------------------------------------------------------------------------------------

def _two_sided_prior():
    return GAMPrior(
        dataset_key='dgp', dataset_label='DGP',
        link=LinkSpec(support='lower', lower=0.0, rationale='count'),
        smooths={('f', 'lower'): SmoothSpec(-1, 'turning', 0.4, 'reverses below'),
                 ('f', 'upper'): SmoothSpec(1, 'decelerating', 0.7, 'saturates above'),
                 ('g', 'upper'): SmoothSpec(1, 'steady', 0.6, '')},
    )


def test_nested_prior_round_trips(tmp_path):
    prior = _two_sided_prior()
    path = tmp_path / 'dgp.json'
    to_json(prior, str(path))
    assert from_json(str(path)) == prior
    doc = json.loads(path.read_text())
    # every feature is written nested, whether it carries one side or both
    assert set(doc['feature_rules']['f']) == set(SIDES_ALL)
    assert set(doc['feature_rules']['g']) == {'upper'}
    assert [(n, s) for n, s, _ in iter_rule_dicts(doc)] == [
        ('f', 'lower'), ('f', 'upper'), ('g', 'upper')]


def test_a_one_sided_feature_carries_no_rule_on_the_other_side():
    prior = from_dict({'dataset_key': 'd', 'target': {'support': 'real'},
                       'feature_rules': {'f': {'upper': {'direction': 1, 'regime': 'steady',
                                                         'confidence': 0.5}}}})
    assert set(prior.smooths) == {('f', 'upper')}
    assert prior.smooth_for('f', 'upper').direction == 1
    assert prior.smooth_for('f', 'lower') is None            # a missing side is not an error
    assert prior.has_feature('f')                            # a missing name is the real mismatch
    assert not prior.has_feature('nope')
    with pytest.raises(ValueError, match='unknown feature side'):
        prior.smooth_for('f', 'uppper')


def test_frozen_priors_are_two_sided_and_round_trip_byte_for_byte():
    """All 50 committed priors: every feature carries a rule on both ends of its range, so a
    two-sided run has a rule for every route it opens.

    ``to_json(from_json(p))`` reproduces the file byte for byte, which keeps every ablation
    directory derived from these files diffable against the originals.
    """
    paths = sorted(p for d in RULES_DIRS.values() if d.exists() for p in d.glob('*.json'))
    assert len(paths) == 50, f'expected the 50 frozen priors, found {len(paths)}'
    for path in paths:
        prior = from_json(str(path))
        assert set(prior.smooths), path.name
        feats = {name for name, _ in prior.smooths}
        for feat in feats:
            for side in SIDES_ALL:
                assert prior.smooth_for(feat, side) is not None, f'{path.name}: {feat} has no {side}'
        out = path.parent / '__roundtrip__.json'             # never written: to_json needs a path
        try:
            to_json(prior, str(out))
            assert out.read_bytes() == path.read_bytes(), path.name
        finally:
            out.unlink(missing_ok=True)


def test_unsided_and_misspelled_rule_keys_raise():
    base = {'dataset_key': 'd', 'target': {'support': 'real'}}
    for bad in (
        {'uppper': {'direction': 1, 'regime': 'steady'}},           # a misspelled side
        {'direction': 1, 'regime': 'steady'},                       # no side key at all
        {'upper': {'direction': 1, 'regime': 'steady'}, 'direction': -1},   # a mix
    ):
        with pytest.raises(ValueError, match='expected per-side rule'):
            from_dict({**base, 'feature_rules': {'f': bad}})
    # per-side validation names the side, so a bad nested rule is locatable in the file
    with pytest.raises(ValueError, match="side 'lower'"):
        from_dict({**base, 'feature_rules': {
            'f': {'lower': {'direction': 1, 'regime': 'exponential'}}}})


# --------------------------------------------------------------------------------------------------
# 8. Elicitation wire format: the worded movement and its sentence checksum
# --------------------------------------------------------------------------------------------------

def _worded(side, movement, ending=None, rationale='mechanism'):
    """One worded per-side reply. ``ending`` defaults to matching ``movement`` (a consistent reply)."""
    travel = 'decreases below its lowest observed value' if side == 'lower' \
        else 'increases beyond its highest observed value'
    verb = ending if ending is not None else movement
    return {'movement': movement, 'regime': 'steady', 'confidence': 0.5, 'rationale': rationale,
            'outward_statement': f'As x {travel}, y {verb}.'}


@pytest.mark.parametrize('side', SIDES_ALL)
@pytest.mark.parametrize('movement,direction', [('rises', 1), ('falls', -1),
                                                ('has no clear direction', 0)])
def test_worded_movement_maps_to_a_direction_on_both_sides(side, movement, direction):
    """The stored schema keeps the signed direction; the wire format is a word.

    ``direction`` is outward on both sides, so one word maps to one sign whichever end is described:
    on the lower side 'rises' means the target goes up as the feature goes down.
    """
    ending = 'no clear direction' if direction == 0 else movement
    out = _sided_rule_to_direction('x', side, _worded(side, ending))
    assert out['direction'] == direction
    assert out['regime'] == 'steady' and out['confidence'] == 0.5


def test_the_outward_sentence_is_kept_at_the_front_of_the_rationale():
    """The outward sentence is stored, not only checked: it is the unambiguous form of the claim."""
    out = _sided_rule_to_direction('x', 'lower', _worded('lower', 'rises', rationale='scarcity bites'))
    assert out['rationale'] == ('As x decreases below its lowest observed value, y rises. '
                                'scarcity bites')
    # an empty rationale leaves the sentence alone rather than trailing a space
    bare = _sided_rule_to_direction('x', 'lower', _worded('lower', 'falls', rationale=''))
    assert bare['rationale'] == 'As x decreases below its lowest observed value, y falls.'


def test_a_movement_contradicting_its_own_sentence_is_rejected():
    """A movement label contradicting its own outward_statement is rejected, not stored."""
    with pytest.raises(ValueError, match='contradicts its own outward_statement'):
        _sided_rule_to_direction('x', 'lower', _worded('lower', 'falls', ending='rises'))


def test_a_sentence_describing_the_other_side_is_rejected():
    """A sentence describing the other side's travel is rejected on the shape of the sentence."""
    reply = _worded('upper', 'rises')                     # 'increases beyond ...' handed to 'lower'
    with pytest.raises(ValueError, match='does not describe the lower side'):
        _sided_rule_to_direction('x', 'lower', reply)


def test_an_ambiguous_or_unknown_movement_is_rejected():
    two_endings = dict(_worded('lower', 'rises'),
                       outward_statement='As x decreases below its lowest observed value, y rises '
                                         'then falls.')
    with pytest.raises(ValueError, match='exactly one of'):
        _sided_rule_to_direction('x', 'lower', two_endings)
    with pytest.raises(ValueError, match='movement'):
        _sided_rule_to_direction('x', 'lower', dict(_worded('lower', 'rises'), movement='up'))
    # the underscored spelling of the abstention is accepted: it is the same answer
    assert _sided_rule_to_direction('x', 'lower', dict(
        _worded('lower', 'no clear direction'), movement='no_clear_direction'))['direction'] == 0


def test_worded_rules_convert_a_whole_document_and_locate_a_bad_one_by_name():
    rules = {'a': {'lower': _worded('lower', 'rises'), 'upper': _worded('upper', 'falls')},
             'b': {'upper': _worded('upper', 'no clear direction')}}
    out = worded_rules_to_stored_schema(rules)
    assert out['a']['lower']['direction'] == 1 and out['a']['upper']['direction'] == -1
    assert out['b']['upper']['direction'] == 0
    # the converted document is what from_dict consumes, per side
    prior = from_dict({'dataset_key': 'd', 'target': {'support': 'real'}, 'feature_rules': out})
    assert {k for k in prior.smooths} == {('a', 'lower'), ('a', 'upper'), ('b', 'upper')}
    with pytest.raises(ValueError, match="feature 'a'"):
        worded_rules_to_stored_schema({'a': {'lower': _worded('lower', 'rises', ending='falls')}})
