"""LLM-elicited GAM prior unit tests: shape schema + compile bijection, exact link
transforms + Pi_{S_eps}, the raw-y Fan--Gijbels two-scope operator + chain rule + per-class
link-scale gating, the routing-only joint conditional generator, and the run_xy control DGPs
(network-free; routing pinned to x0)."""

import numpy as np
import pandas as pd
import pytest

from experiments.lib.base_lgbm import fit_base_lgbm, lgbm_safe_columns, predict_lgbm
from experiments.lib.splits import kfold_indices
from experiments.method.config import (
    GAM_DEPTH_MULTIPLIERS,
    GAM_W0,
    K_DEFAULT,
    Q_BORDER,
    Q_OOD,
)
from experiments.method.gam_generator import (
    LocalPolyFit,
    _conditional_slopes,
    _fan_gijbels_fit,
    _feature_border_seeds,
    _link_scale_derivative,
    _threshold_geometry,
    _transport,
    fit_smooth,
    generate_synthetic_ood,
)
from experiments.method.fold_setup import prepare_fold
from experiments.method.gam_corrector import predict_gam
from experiments.method.gam_rules import (
    GAMPrior,
    LinkSpec,
    SmoothSpec,
    from_dict,
    from_json,
    from_link,
    g_double_prime,
    g_prime,
    gam_label,
    project_support,
    to_json,
    to_link,
)
from experiments.method.pipeline import model_names, run_xy

REAL = LinkSpec()                                     # support='real' -> identity link


# --------------------------------------------------------------------------------------------------
# Control DGPs (x0 = the y-relevant axis; nuisance N(0,1) dims; ood cut = the train q90 of x0)
# --------------------------------------------------------------------------------------------------

def _dgp(mean_fn, n=1200, seed=0, noise=0.3, x0_dist='uniform'):
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0.0, 10.0, n) if x0_dist == 'uniform' else rng.exponential(2.0, n)
    X = pd.DataFrame({'x0': x0} | {f'n{j}': rng.normal(0.0, 1.0, n) for j in range(3)})
    return X, pd.Series(mean_fn(x0) + rng.normal(0.0, noise, n))


_LINEAR = lambda x0: 1.0 * x0                              # noqa: E731
_SATURATING = lambda x0: 5.0 * (1.0 - np.exp(-x0 / 2.0))   # noqa: E731  flattening tail
_ACCEL = lambda x0: 0.5 * x0 ** 2                          # noqa: E731  accelerating rise
_HUMP_BEHIND = lambda x0: -1.0 * (x0 - 6.5) ** 2           # noqa: E731  peak below q80: band slope reversed
_HUMP_AHEAD = lambda x0: -2.0 * (x0 - 9.5) ** 2            # noqa: E731  peak BEYOND the threshold (> q90)
_FALLING = lambda x0: 10.0 - 0.9 * x0                      # noqa: E731  falls toward (not through) 0


def _fold(mean_fn, n=1200, seed=0, noise=0.3, force_feats=('x0',)):
    X, y = _dgp(mean_fn, n, seed, noise)
    tr_idx, val_idx = next(iter(kfold_indices(X, 5, 42)))
    return prepare_fold(X, y, tr_idx, val_idx, K_DEFAULT, Q_BORDER, Q_OOD,
                        force_feats=list(force_feats))


def _base(fold):
    return fit_base_lgbm(fold.Z_tr, fold.y_tr)


def _gam_run(mean_fn, spec, *, link=REAL, n=1200, seed=0, x0_dist='uniform'):
    X, y = _dgp(mean_fn, n, seed, x0_dist=x0_dist)
    prior = GAMPrior(dataset_key='dgp', dataset_label='DGP', link=link,
                     smooths={'x0': spec}, meta={'source': 'test'})
    t = run_xy(X, y, dataset_key='dgp', dataset_label='DGP', route_feature='x0', gam_prior=prior)
    b = t.set_index('model')
    return {m: {'ratio_ood': float(b.loc[m, 'ratio_ood']),
                'rmse_core': float(b.loc[m, 'RMSE_core']),
                'rmse_border': float(b.loc[m, 'RMSE_border']),
                'rmse_ood': float(b.loc[m, 'RMSE_ood'])} for m in ('lgbm', 'gam')}


# --------------------------------------------------------------------------------------------------
# Schema: LinkSpec derivation, SmoothSpec compile bijection, JSON I/O + validation
# --------------------------------------------------------------------------------------------------

def test_link_g_derived_from_support():
    assert LinkSpec(support='real').g == 'identity'
    assert LinkSpec(support='lower', lower=0.0).g == 'log'
    assert LinkSpec(support='upper', upper=1.0).g == 'log_mirror'         # mirrored: decreasing in y
    assert LinkSpec(support='interval', lower=0.0, upper=1.0).g == 'logit'


def test_link_orientation():
    for s, kw in (('real', {}), ('lower', {'lower': 0.0}), ('interval', {'lower': 0.0, 'upper': 1.0})):
        assert LinkSpec(support=s, **kw).orientation == 1                 # increasing in y
    assert LinkSpec(support='upper', upper=1.0).orientation == -1         # mirrored log


def test_compile_bijection():
    expected = {
        (+1, 'steady'): ('linear', +1, 0), (-1, 'steady'): ('linear', -1, 0),
        (+1, 'decelerating'): ('log', +1, 0), (-1, 'decelerating'): ('log', -1, 0),
        (+1, 'accelerating'): ('poly2', +1, +1), (-1, 'accelerating'): ('poly2', -1, -1),
        (+1, 'turning'): ('poly2', +1, -1), (-1, 'turning'): ('poly2', -1, +1),
    }
    for (d, regime), (family, s1, s2) in expected.items():
        spec = SmoothSpec(d, regime)
        assert (spec.family, spec.sign_beta1, spec.sign_beta2) == (family, s1, s2)
        assert spec.active
    for regime in ('steady', 'decelerating', 'accelerating', 'turning'):
        assert not SmoothSpec(0, regime).active                           # direction 0 = abstention


def _example_prior():
    return GAMPrior(
        dataset_key='abalone', dataset_label='Abalone',
        link=LinkSpec(support='lower', lower=0.0, rationale='count'),
        smooths={'shell_weight': SmoothSpec(1, 'decelerating', 0.7, 'growth decelerates'),
                 'length': SmoothSpec(1, 'steady', 0.6, '')},
        meta={'model': 'm', 'prompt_version': 'v3'},
    )


def test_prior_json_roundtrip(tmp_path):
    p = tmp_path / 'abalone.json'
    to_json(_example_prior(), str(p))
    assert from_json(str(p)) == _example_prior()


def test_from_dict_validation():
    base = {'dataset_key': 'd', 'target': {'support': 'real'}, 'feature_rules': {}}
    with pytest.raises(ValueError):                                       # unknown support
        from_dict({**base, 'target': {'support': 'bounded'}})
    with pytest.raises(ValueError):                                       # interval without bounds
        from_dict({**base, 'target': {'support': 'interval', 'lower': 0.0}})
    with pytest.raises(ValueError):                                       # lower without a bound
        from_dict({**base, 'target': {'support': 'lower'}})
    with pytest.raises(ValueError):                                       # interval with lower == upper
        from_dict({**base, 'target': {'support': 'interval', 'lower': 1.0, 'upper': 1.0}})
    with pytest.raises(ValueError):                                       # interval with lower > upper
        from_dict({**base, 'target': {'support': 'interval', 'lower': 2.0, 'upper': 1.0}})
    with pytest.raises(ValueError):                                       # unknown regime
        from_dict({**base, 'feature_rules': {'f': {'regime': 'exponential', 'direction': 1}}})
    with pytest.raises(ValueError):                                       # bad direction
        from_dict({**base, 'feature_rules': {'f': {'regime': 'steady', 'direction': 2}}})
    ok = from_dict({**base, 'feature_rules': {'f': {'regime': 'turning', 'direction': 1,
                                                    'confidence': 0.5}}})
    assert ok.smooth_for('f').active and ok.smooth_for('f').sign_beta2 == -1
    assert ok.link.g == 'identity'


def test_from_dict_explicit_null_means_missing():
    base = {'dataset_key': 'd', 'target': {'support': 'real'}}
    p = from_dict({**base, 'feature_rules': {'f': {'regime': 'steady', 'direction': None,
                                                   'confidence': None, 'rationale': None}}})
    s = p.smooth_for('f')
    assert not s.active and s.direction == 0 and s.confidence == 0.0 and s.rationale == ''


# --------------------------------------------------------------------------------------------------
# Exact link transforms: interior inverses, open-support range, Pi_{S_eps}, chain-rule helpers
# --------------------------------------------------------------------------------------------------

def test_link_round_trips_interior_and_open_support():
    y = np.array([0.5, 1.0, 2.5, 9.0])                                    # interior of every support
    lower = LinkSpec(support='lower', lower=0.0)
    assert np.allclose(from_link(to_link(y, lower), lower), y)            # exact log inverse
    upper = LinkSpec(support='upper', upper=10.0)
    assert np.allclose(from_link(to_link(y, upper), upper), y)
    interval = LinkSpec(support='interval', lower=0.0, upper=10.0)
    assert np.allclose(from_link(to_link(y, interval), interval), y)      # exact logit inverse
    assert np.allclose(from_link(to_link(y, REAL), REAL), y)
    # g^-1 maps ALL of R into the support (open up to float rounding at the bound): a synthetic
    # label can never land BEYOND a declared bound
    z = np.array([-50.0, -1.0, 0.0, 1.0, 50.0])
    assert np.all(from_link(z, lower) >= 0.0) and np.all(from_link(z[:4], lower) > 0.0)
    assert np.all(from_link(z, upper) <= 10.0) and np.all(from_link(z[1:], upper) < 10.0)
    out = from_link(z, interval)
    assert np.all((out >= 0.0) & (out <= 10.0))
    assert np.all((out[1:4] > 0.0) & (out[1:4] < 10.0))


def test_link_boundary_mass_projects_to_eps():
    lower = LinkSpec(support='lower', lower=0.0)
    z0 = to_link(np.array([0.0]), lower, eps=1e-3)                        # Pi to L+eps -> finite z
    assert np.isfinite(z0[0]) and np.isclose(z0[0], np.log(1e-3))
    assert project_support(np.array([-5.0]), lower, eps=1e-3)[0] == 1e-3
    interval = LinkSpec(support='interval', lower=0.0, upper=10.0)
    zi = to_link(np.array([0.0, 10.0]), interval)                         # definitional eps=1e-3*(U-L)
    assert np.all(np.isfinite(zi))
    back = from_link(zi, interval)
    assert np.isclose(back[0], 0.01) and np.isclose(back[1], 9.99)


def test_link_derivative_helpers():
    lower = LinkSpec(support='lower', lower=0.0)
    assert np.isclose(g_prime(2.0, lower), 0.5)
    assert np.isclose(g_double_prime(2.0, lower), -0.25)
    upper = LinkSpec(support='upper', upper=10.0)
    assert np.isclose(g_prime(8.0, upper), -0.5)
    assert np.isclose(g_double_prime(8.0, upper), -0.25)
    interval = LinkSpec(support='interval', lower=0.0, upper=10.0)
    assert np.isclose(g_prime(2.0, interval), 0.5 + 0.125)
    assert np.isclose(g_double_prime(2.0, interval), -0.25 + 1.0 / 64.0)
    assert np.isclose(g_prime(3.0, REAL), 1.0) and np.isclose(g_double_prime(3.0, REAL), 0.0)
    # analytic derivatives match finite differences of the exact links
    h = 1e-6
    for link, mu in ((lower, 2.0), (upper, 8.0), (interval, 2.0)):
        num = (to_link(mu + h, link, eps=1e-9) - to_link(mu - h, link, eps=1e-9)) / (2 * h)
        assert np.isclose(float(num), float(g_prime(mu, link)), rtol=1e-5)


def test_gam_label_identity_linear_is_additive():
    y = np.array([1.0, 2.0])
    out = gam_label(y, 2.0, SmoothSpec(1, 'steady'), beta1=0.5, beta2=0.0, link=REAL)
    assert np.allclose(out, y + 1.0)                                      # y + beta1*d


def test_gam_label_turning_turns_past_dstar():
    spec = SmoothSpec(1, 'turning')
    d = np.array([0.5, 1.0, 2.0, 3.0])                                    # d* = -1/(2*-0.5) = 1.0
    out = gam_label(np.zeros(4), d, spec, beta1=1.0, beta2=-0.5, link=REAL)
    assert out[1] == max(out)                                             # peak at d* = 1
    assert out[3] < out[0]                                                # falls past the turn


# --------------------------------------------------------------------------------------------------
# Raw-y Fan--Gijbels operator + chain rule + per-class link-scale gating (fit_smooth)
# --------------------------------------------------------------------------------------------------

def test_fan_gijbels_recovers_coefficients():
    """One raw-scale operator, polynomial degree = derivative order, full coef vector."""
    tau, q_border = 0.0, -1.0
    x = np.linspace(-2.0, -0.02, 60)                     # all strictly below the ood threshold
    u = x - tau
    d1 = _fan_gijbels_fit(x, 3.0 + 2.0 * u, q_border, tau, 1.0, 1, 'global')
    assert d1.available and np.isclose(d1.coef[0], 3.0) and np.isclose(d1.coef[1], 2.0)
    quad = 3.0 + 2.0 * u - 1.5 * u ** 2                  # c0=3, c1=2, D2=2*c2=-3
    d2 = _fan_gijbels_fit(x, quad, q_border, tau, 1.0, 2, 'global')
    assert d2.available and np.isclose(2.0 * d2.coef[2], -3.0) and np.isclose(d2.coef[1], 2.0)
    d2t = _fan_gijbels_fit(x, quad, q_border, tau, 1.0, 2, 'threshold')  # border-ood window
    assert d2t.available and np.isclose(2.0 * d2t.coef[2], -3.0)


def test_fan_gijbels_bad_args_raise():
    with pytest.raises(ValueError):
        _fan_gijbels_fit([0.0], [0.0], -1.0, 0.0, 1.0, 3, 'global')
    with pytest.raises(ValueError):
        _fan_gijbels_fit([0.0], [0.0], -1.0, 0.0, 1.0, 1, 'bulk')


def test_chain_rule_link_scale_derivative():
    """Raw-y fit + chain rule at the projected intercept equals the analytic d/du g(E[y|u])."""
    tau, q_border = 0.0, -1.0
    x = np.linspace(-2.0, -0.02, 200)
    u = x - tau
    y = 3.0 + 2.0 * u                                    # E[y|u] linear, positive on the range
    lower = LinkSpec(support='lower', lower=0.0)
    fit1 = _fan_gijbels_fit(x, y, q_border, tau, 1.0, 1, 'global')
    assert np.isclose(_link_scale_derivative(fit1, 1, lower, 1e-6), 2.0 / 3.0)   # g'(3)*c1
    fit2 = _fan_gijbels_fit(x, y, q_border, tau, 1.0, 2, 'global')
    # D2 = g''(3)*c1^2 + g'(3)*2c2 = -4/9 + 0
    assert np.isclose(_link_scale_derivative(fit2, 2, lower, 1e-6), -4.0 / 9.0, atol=1e-6)


def test_chain_rule_projects_intercept_at_boundary_mass():
    """The intercept is projected onto S_eps so g' stays FINITE at boundary mass (c0 outside the
    support); the inflated-but-finite read is then handled by the downstream directional-min veto,
    not a separate boundary rule."""
    lower = LinkSpec(support='lower', lower=0.0)
    fit = LocalPolyFit(coef=(-0.5, 2.0), available=True)   # intercept below L
    assert _link_scale_derivative(fit, 1, lower, 1e-3) == 2.0 / 1e-3     # g'(L+eps) = 1/eps, finite
    ok = LocalPolyFit(coef=(0.5, 2.0), available=True)     # interior intercept
    assert np.isclose(_link_scale_derivative(ok, 1, lower, 1e-3), 4.0)   # g'(0.5)*2 = 4


def test_fit_smooth_returns_tuple():
    fold = _fold(_LINEAR)
    out = fit_smooth(fold, 'x0', SmoothSpec(1, 'steady'), REAL)
    assert isinstance(out, tuple) and len(out) == 2


def test_fit_smooth_steady_gate_and_sign():
    fold = _fold(_LINEAR)
    b1, b2 = fit_smooth(fold, 'x0', SmoothSpec(1, 'steady'), REAL)
    assert b1 > 0 and b2 == 0.0                                           # confirmed sign, no beta2
    b1_wrong, _ = fit_smooth(fold, 'x0', SmoothSpec(-1, 'steady'), REAL)
    assert b1_wrong == 0.0                                                # data never reverses the sign


def test_fit_smooth_turning_is_atomic():
    fold = _fold(_LINEAR)
    b1, b2 = fit_smooth(fold, 'x0', SmoothSpec(1, 'turning'), REAL)
    assert (b1 == 0.0) == (b2 == 0.0)
    if b1 != 0.0:
        assert b1 > 0 and b2 < 0                                          # only the claimed shape


def test_fit_smooth_turning_peak_ahead_passes():
    fold = _fold(_HUMP_AHEAD)                                             # peak at 9.5, threshold ~9
    b1, b2 = fit_smooth(fold, 'x0', SmoothSpec(1, 'turning'), REAL)
    assert b1 > 0 and b2 < 0                                              # rising and cresting


def test_fit_smooth_turning_peak_behind_abstains():
    """Peak already inside the range (boundary slope reversed) => the beyond-range 'rise then fall'
    claim does not describe this tail => the order-1 directional min vetoes and both betas zero."""
    fold = _fold(_HUMP_BEHIND)                                           # peak at 8.5, threshold ~9
    b1, b2 = fit_smooth(fold, 'x0', SmoothSpec(1, 'turning'), REAL)
    assert b1 == 0.0 and b2 == 0.0


def test_fit_smooth_accelerating_confirms_or_degrades():
    fold = _fold(_ACCEL, noise=0.0)
    b1, b2 = fit_smooth(fold, 'x0', SmoothSpec(1, 'accelerating'), REAL)
    assert b1 > 0 and b2 > 0                                              # confirmed acceleration
    b1l, b2l = fit_smooth(_fold(_LINEAR), 'x0', SmoothSpec(1, 'accelerating'), REAL)
    assert b1l > 0 and b2l >= 0.0                                         # linear fallback: keep beta1


def test_fit_smooth_accelerating_vetoed_slope_abstains_fully():
    """Slope vetoed (LLM direction contradicts the trend) => the accelerating smooth abstains
    entirely: a curvature-only parabola would re-inject the very direction the data just vetoed."""
    spec = SmoothSpec(-1, 'accelerating', confidence=1.0)
    fold = _fold(_LINEAR)
    assert fit_smooth(fold, 'x0', spec, REAL) == (0.0, 0.0)
    Z_syn, y_syn, w_syn = generate_synthetic_ood(fold, {'x0': spec}, REAL, _base(fold))
    assert len(Z_syn) == 0 and len(y_syn) == 0 and len(w_syn) == 0        # no injection at all


def test_fit_smooth_upper_support_orientation():
    """Upper-bounded target rising in x0 (saturates toward U=10). On the mirrored link the fitted
    slope is negative; the orientation flip keeps a correct +1 prior instead of gating it to 0."""
    fold = _fold(lambda x0: 10.0 * (1.0 - np.exp(-x0 / 3.0)), noise=0.05)
    upper = LinkSpec(support='upper', upper=10.0)
    b1, _ = fit_smooth(fold, 'x0', SmoothSpec(1, 'steady'), upper)
    assert b1 < 0.0                                                       # link-scale slope for a rising y
    y_up = gam_label(np.array([5.0]), 1.0, SmoothSpec(1, 'steady'), b1, 0.0, upper)
    assert y_up[0] > 5.0                                                  # tail moves y UP, matching +1
    b1_wrong, _ = fit_smooth(fold, 'x0', SmoothSpec(-1, 'steady'), upper)
    assert b1_wrong == 0.0                                                # opposing y-space sign gated to 0


# --------------------------------------------------------------------------------------------------
# Conditional transport + routing-only generator: placement, anchor, labels, weights, abstention
# --------------------------------------------------------------------------------------------------

def _corr_fold(seed=0, n=1400):
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0.0, 10.0, n)
    c = 2.0 * x0 + rng.normal(0.0, 0.5, n)               # strongly correlated with the route
    ind = rng.normal(0.0, 1.0, n)                        # independent nuisance
    X = pd.DataFrame({'x0': x0, 'c': c, 'ind': ind})
    y = pd.Series(x0 + rng.normal(0.0, 0.3, n))
    tr, va = next(iter(kfold_indices(X, 5, 42)))
    return prepare_fold(X, y, tr, va, K_DEFAULT, Q_BORDER, Q_OOD, force_feats=['x0'])


def test_conditional_transport_moves_correlated_not_independent():
    fold = _corr_fold()
    slopes = _conditional_slopes(fold, 'x0')
    assert slopes['x0'] == 1.0                                            # route moves one-for-one
    assert abs(slopes['c']) > 0.5                                         # correlated feature co-moves
    assert abs(slopes['ind']) < 0.3                                       # independent noise ~ still


def test_generate_placement_and_weights():
    fold = _fold(_LINEAR)
    spec = SmoothSpec(1, 'steady', confidence=0.8)
    Z_syn, y_syn, w_syn = generate_synthetic_ood(fold, {'x0': spec}, REAL, _base(fold))
    assert len(Z_syn) > 0 and len(y_syn) == len(Z_syn) == len(w_syn)
    assert list(Z_syn.columns) == list(fold.Z_tr.columns)
    assert np.all(Z_syn['x0'].to_numpy() > fold.thr['x0'][1])            # all rows beyond the threshold
    assert np.allclose(w_syn, GAM_W0 * 0.8)                              # w = GAM_W0 * route confidence
    # an upward steady prior carries labels ABOVE the retained y-range: no envelope caps them
    assert y_syn.max() > float(fold.y_tr.max())


def test_generate_grid_is_seed_proportional_depths():
    """Route sites sit at tau_ood + lam * h_s per seed (h_s = the seed's own frontier distance)."""
    fold = _fold(_LINEAR)
    Z_syn, _, _ = generate_synthetic_ood(
        fold, {'x0': SmoothSpec(1, 'steady', confidence=1.0)}, REAL, _base(fold))
    seeds = fold.Z_tr[fold.border_bands['x0']]
    tau_ood = fold.thr['x0'][1]
    h = tau_ood - seeds['x0'].to_numpy(dtype=float)
    assert np.all(h > 0)
    n_seed = len(seeds)
    for j, lam in enumerate(sorted(GAM_DEPTH_MULTIPLIERS)):
        blk = Z_syn['x0'].to_numpy()[j * n_seed:(j + 1) * n_seed]
        assert np.allclose(blk, tau_ood + lam * h)


def test_generate_routing_only_ignores_non_route_rules():
    """Routing-only realization: an additional ACTIVE non-route rule changes NOTHING —
    not the sites, not the labels, not the weights."""
    fold = _fold(_LINEAR)
    base = _base(fold)
    one = generate_synthetic_ood(fold, {'x0': SmoothSpec(1, 'steady', confidence=1.0)}, REAL, base)
    two = generate_synthetic_ood(
        fold, {'x0': SmoothSpec(1, 'steady', confidence=1.0),
               'n0': SmoothSpec(1, 'steady', confidence=1.0)}, REAL, base)
    assert len(one[0]) == len(two[0]) > 0
    pd.testing.assert_frame_equal(one[0], two[0])
    assert np.allclose(one[1].to_numpy(), two[1].to_numpy())
    assert np.allclose(one[2], two[2])


def test_generate_route_abstention_ignores_active_non_route():
    """The route rule abstains (direction 0) => exact empty injection, even when another feature's
    rule is active — every non-route rule stays dormant."""
    fold = _fold(_LINEAR)
    Z_syn, y_syn, w_syn = generate_synthetic_ood(
        fold, {'x0': SmoothSpec(0, 'steady'),
               'n0': SmoothSpec(1, 'steady', confidence=1.0)}, REAL, _base(fold))
    assert len(Z_syn) == 0 and len(y_syn) == 0 and len(w_syn) == 0


def test_labels_compose_from_depth0_anchor():
    """y_syn(block m) = f_LGB(anchor at depth 0) + f_route(m) exactly (identity link): one shared
    depth-0 anchor block, each depth block stepping from it by beta1*lam*h_s with no envelope."""
    fold = _fold(_LINEAR)
    spec = SmoothSpec(1, 'steady', confidence=1.0)
    base = _base(fold)
    b1, b2 = fit_smooth(fold, 'x0', spec, REAL)
    assert b1 > 0 and b2 == 0.0
    Z_syn, y_syn, _ = generate_synthetic_ood(fold, {'x0': spec}, REAL, base)
    depths = list(GAM_DEPTH_MULTIPLIERS)
    n_seeds = len(Z_syn) // len(depths)
    blocks = np.asarray(y_syn, dtype=float).reshape(len(depths), n_seeds)
    # reconstruct the depth-0 anchor exactly as the generator defines it
    seeds = fold.Z_tr[fold.strata_tr.to_numpy() == 'border']
    slopes = _conditional_slopes(fold, 'x0')
    anchor_block = _transport(seeds, 'x0', fold.thr['x0'][1], 1.0, slopes, 0.0)
    assert np.allclose(anchor_block['x0'].to_numpy(), fold.thr['x0'][1])  # route exactly at tau_ood
    anchor = np.asarray(predict_lgbm(base, anchor_block), dtype=float)
    # every depth block = the shared depth-0 anchor stepped by f_route(lam*h_s) = beta1*lam*h_s
    # (per-seed proportional depths), with no envelope anywhere
    h = fold.thr['x0'][1] - seeds['x0'].to_numpy(dtype=float)
    for m, lam in enumerate(depths):
        assert np.allclose(blocks[m], anchor + b1 * lam * h, atol=1e-9)


def test_synthetic_labels_respect_lower_support():
    """Exact links: a strong negative tail on a lower-bounded target can never produce labels
    below the bound."""
    fold = _fold(_FALLING, noise=0.05)
    lower = LinkSpec(support='lower', lower=0.0)
    Z_syn, y_syn, _ = generate_synthetic_ood(
        fold, {'x0': SmoothSpec(-1, 'steady', confidence=1.0)}, lower, _base(fold))
    assert len(Z_syn) > 0                                    # the falling trend confirms the sign
    assert np.all(np.asarray(y_syn, dtype=float) > 0.0)


def test_boundary_mass_at_bound_abstains():
    """y-mass exactly at the lower bound beyond the threshold: the border-ood band is flat at the
    floor (c1 -> 0), so the directional-min read is <= 0 and the smooth abstains — the natural,
    in-spec veto handles boundary mass without a separate boundary rule."""
    rng = np.random.default_rng(0)
    x0 = rng.uniform(0.0, 10.0, 1200)
    X = pd.DataFrame({'x0': x0, 'n0': rng.normal(0.0, 1.0, 1200)})
    y = pd.Series(np.maximum(0.0, 8.0 - x0))                 # exactly 0 beyond x0 = 8
    tr, va = next(iter(kfold_indices(X, 5, 42)))
    fold = prepare_fold(X, y, tr, va, K_DEFAULT, Q_BORDER, Q_OOD, force_feats=['x0'])
    lower = LinkSpec(support='lower', lower=0.0)
    Z_syn, _, _ = generate_synthetic_ood(
        fold, {'x0': SmoothSpec(-1, 'steady', confidence=1.0)}, lower, _base(fold))
    assert len(Z_syn) == 0


def test_generate_empty_on_abstention_and_wrong_sign():
    fold = _fold(_LINEAR)
    base = _base(fold)
    for spec in (SmoothSpec(0, 'steady'),                                # direction 0 = abstention
                 SmoothSpec(-1, 'steady', confidence=1.0),               # opposes the data -> gated 0
                 SmoothSpec(1, 'steady', confidence=0.0)):               # zero confidence -> no injection
        Z_syn, y_syn, w_syn = generate_synthetic_ood(fold, {'x0': spec}, REAL, base)
        assert len(Z_syn) == 0 and len(y_syn) == 0 and len(w_syn) == 0
    # a prior with no rule for the route at all
    Z_syn, y_syn, w_syn = generate_synthetic_ood(
        fold, {'n0': SmoothSpec(1, 'steady', confidence=1.0)}, REAL, base)
    assert len(Z_syn) == 0 and len(y_syn) == 0 and len(w_syn) == 0


def _two_route_dgp(n=1600, seed=0):
    """Two genuinely y-relevant routing axes (x0, x1) + one nuisance column."""
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0.0, 10.0, n)
    x1 = rng.uniform(0.0, 10.0, n)                                        # second monotone signal
    X = pd.DataFrame({'x0': x0, 'x1': x1, 'n0': rng.normal(0.0, 1.0, n)})
    y = pd.Series(x0 + x1 + rng.normal(0.0, 0.3, n))                      # both axes rise
    return X, y


def _two_route_fold(n=1600, seed=0):
    X, y = _two_route_dgp(n, seed)
    tr, va = next(iter(kfold_indices(X, 5, 42)))
    fold = prepare_fold(X, y, tr, va, K_DEFAULT, Q_BORDER, Q_OOD, force_feats=['x0', 'x1'])
    return fold, fit_base_lgbm(fold.Z_tr, fold.y_tr)


def test_generate_union_decomposes_per_routing_feature():
    """k>1: the routing-only realization is applied once per routing feature, so the union
    decomposes exactly — generate({x0, x1}) == concat(generate({x0}), generate({x1})) in blocks,
    labels AND weights. Distinct confidences discriminate the per-feature weights, so a loop bug
    labeling x1's blocks with x0's spec fails here."""
    fold, base = _two_route_fold()
    spec0 = SmoothSpec(1, 'steady', confidence=1.0)
    spec1 = SmoothSpec(1, 'steady', confidence=0.5)
    only0 = generate_synthetic_ood(fold, {'x0': spec0}, REAL, base)
    only1 = generate_synthetic_ood(fold, {'x1': spec1}, REAL, base)
    both = generate_synthetic_ood(fold, {'x0': spec0, 'x1': spec1}, REAL, base)
    assert len(only0[0]) > 0 and len(only1[0]) > 0
    pd.testing.assert_frame_equal(both[0], pd.concat([only0[0], only1[0]], ignore_index=True))
    np.testing.assert_allclose(
        both[1].to_numpy(), np.concatenate([only0[1].to_numpy(), only1[1].to_numpy()]))
    np.testing.assert_allclose(both[2], np.concatenate([only0[2], only1[2]]))
    assert np.any(only1[0]['x1'].to_numpy() > fold.thr['x1'][1])          # x1's blocks cross ITS tau_ood


def test_generate_per_feature_abstention_isolation():
    """k>1 abstention is per-smooth: a direction-0 rule on one routing axis leaves the other
    axis's blocks byte-identical, and every axis abstaining => empty (=> exact plain LGBM)."""
    fold, base = _two_route_fold()
    spec0 = SmoothSpec(1, 'steady', confidence=1.0)
    only0 = generate_synthetic_ood(fold, {'x0': spec0}, REAL, base)
    mixed = generate_synthetic_ood(
        fold, {'x0': spec0, 'x1': SmoothSpec(0, 'steady')}, REAL, base)
    pd.testing.assert_frame_equal(mixed[0], only0[0])
    np.testing.assert_allclose(mixed[1].to_numpy(), only0[1].to_numpy())
    np.testing.assert_allclose(mixed[2], only0[2])
    none = generate_synthetic_ood(
        fold, {'x0': SmoothSpec(0, 'steady'), 'x1': SmoothSpec(0, 'steady')}, REAL, base)
    assert len(none[0]) == 0 and len(none[1]) == 0 and len(none[2]) == 0


def test_border_band_seeds_match_raw_border_stratum_at_k1():
    """k=1 invariance of the raw seed basis: the per-feature band IS the border stratum."""
    fold = _fold(_LINEAR)
    seeds = _feature_border_seeds(fold, 'x0')
    expected = fold.Z_tr[(fold.strata_tr == 'border').to_numpy()]
    pd.testing.assert_frame_equal(seeds, expected)
    assert len(seeds) > 0


def test_raw_nan_route_rows_never_seed():
    """A raw-NaN routing value never seeds (the strata rule, frozen on the RAW retained frame in
    prepare_fold) even though the preprocessed Z_tr imputes it — no fabricated frontier anchors."""
    X, y = _dgp(_LINEAR)
    X = X.copy()
    X.loc[X.index[::7], 'x0'] = np.nan
    tr_idx, val_idx = next(iter(kfold_indices(X, 5, 42)))
    fold = prepare_fold(X, y, tr_idx, val_idx, K_DEFAULT, Q_BORDER, Q_OOD, force_feats=['x0'])
    raw_nan = X.loc[fold.Z_tr.index, 'x0'].isna().to_numpy()
    assert np.any(raw_nan)                                                # NaNs survive into retained rows
    assert not np.any(fold.border_bands['x0'] & raw_nan)
    assert len(_feature_border_seeds(fold, 'x0')) > 0


def test_generate_constant_route_abstains():
    """A route that becomes constant after the OOD drop (a binary border=0/ood=1 indicator) cannot
    be extrapolated to 1.5/2/3 sigma; the generator abstains uniformly."""
    rng = np.random.default_rng(0)
    n = 800
    x0 = (rng.uniform(0.0, 1.0, n) > 0.85).astype(float)                 # mostly 0, a few 1
    X = pd.DataFrame({'x0': x0, 'n0': rng.normal(0.0, 1.0, n)})
    y = pd.Series(x0 + rng.normal(0.0, 0.3, n))
    tr, va = next(iter(kfold_indices(X, 5, 42)))
    fold = prepare_fold(X, y, tr, va, K_DEFAULT, Q_BORDER, Q_OOD, force_feats=['x0'])
    Z_syn, _, _ = generate_synthetic_ood(
        fold, {'x0': SmoothSpec(1, 'steady', confidence=1.0)}, REAL, _base(fold))
    assert len(Z_syn) == 0


def test_fit_base_lgbm_sample_weight_none_and_uniform_are_noop():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=['a', 'b', 'c'])
    y = pd.Series(rng.normal(size=200))
    p_default = predict_lgbm(fit_base_lgbm(X, y), X)
    assert np.allclose(p_default, predict_lgbm(fit_base_lgbm(X, y, sample_weight=None), X))
    assert np.allclose(p_default, predict_lgbm(fit_base_lgbm(X, y, sample_weight=np.ones(len(y))), X))


# --------------------------------------------------------------------------------------------------
# predict_gam / run_xy controls
# --------------------------------------------------------------------------------------------------

def test_predict_gam_abstention_equals_lgbm_exactly():
    fold = _fold(_LINEAR)
    base = _base(fold)
    f_lgb = predict_lgbm(base, fold.Z_val)
    pred = predict_gam(fold, {}, REAL, f_lgb, base)                       # no rules at all
    assert pred.name == 'gam'
    assert np.allclose(pred.to_numpy(), np.asarray(f_lgb, dtype=float))


def test_predict_gam_trains_on_raw_y():
    """The augmented refit happens on the RAW y scale: predict_gam must equal a manual raw-y
    weighted refit + augmented-range clip + ood-only mixture, non-identity link included."""
    fold = _fold(_FALLING, noise=0.05)
    lower = LinkSpec(support='lower', lower=0.0)
    smooths = {'x0': SmoothSpec(-1, 'steady', confidence=1.0)}
    base = _base(fold)
    f_lgb = predict_lgbm(base, fold.Z_val)
    Z_syn, y_syn, w_syn = generate_synthetic_ood(fold, smooths, lower, base)
    assert 0 < len(Z_syn) <= 30000                                        # deterministic, no subsample
    X_aug = pd.concat([fold.Z_tr, Z_syn], ignore_index=True)
    y_aug = np.concatenate([np.asarray(fold.y_tr, dtype=float), np.asarray(y_syn, dtype=float)])
    w_aug = np.concatenate([np.ones(len(fold.Z_tr)), np.asarray(w_syn, dtype=float)])
    manual = fit_base_lgbm(X_aug, pd.Series(y_aug), sample_weight=w_aug).predict(
        lgbm_safe_columns(fold.Z_val))
    expected = np.asarray(f_lgb, dtype=float).copy()
    ood = fold.strata_val.to_numpy() == 'ood'
    expected[ood] = manual[ood]                          # ood-only deployment, no clip envelope
    out = predict_gam(fold, smooths, lower, f_lgb, base)
    assert np.allclose(out.to_numpy(), expected, atol=1e-9)


def test_gam_steady_correct_sign_beats_lgbm():          # positive control: a true continuation helps
    a = _gam_run(_LINEAR, SmoothSpec(1, 'steady', confidence=1.0))
    assert a['gam']['ratio_ood'] < 1.0


def test_gam_decelerating_on_saturating_no_overshoot():  # decelerating family on a flattening tail
    a = _gam_run(_SATURATING, SmoothSpec(1, 'decelerating', confidence=1.0))
    assert a['gam']['ratio_ood'] <= 1.10


def test_gam_wrong_sign_is_exact_lgbm():                # gated to 0 -> exact plain LGBM everywhere
    a = _gam_run(_LINEAR, SmoothSpec(-1, 'steady', confidence=1.0))
    assert np.isclose(a['gam']['rmse_ood'], a['lgbm']['rmse_ood'], atol=1e-9)


def test_gam_zero_confidence_is_exact_lgbm():           # no injection -> no refit -> exact LGBM
    a = _gam_run(_SATURATING, SmoothSpec(1, 'decelerating', confidence=0.0),
                 link=LinkSpec('lower', lower=0.0))
    assert np.isclose(a['gam']['rmse_ood'], a['lgbm']['rmse_ood'], atol=1e-9)


def test_gam_turning_peak_behind_is_downside_bounded():
    """The per-fold gate (unit-tested in test_fit_smooth_turning_peak_behind_abstains) governs each
    fold; at the run level the peak-behind claim stays downside-bounded (shrinkage reverts to LGBM
    when the tail contradicts it) rather than dragging the ood ratio up."""
    a = _gam_run(_HUMP_BEHIND, SmoothSpec(1, 'turning', confidence=1.0))
    assert a['gam']['ratio_ood'] <= 1.10


def test_gam_ood_only_keeps_core_and_border():          # deployment mask: core AND border == LGBM
    a = _gam_run(_LINEAR, SmoothSpec(1, 'steady', confidence=1.0))
    assert np.isclose(a['gam']['rmse_core'], a['lgbm']['rmse_core'], atol=1e-12)
    assert np.isclose(a['gam']['rmse_border'], a['lgbm']['rmse_border'], atol=1e-12)


def test_gam_prior_missing_route_rule_warns():
    X, y = _dgp(_LINEAR)
    prior = GAMPrior(dataset_key='dgp', dataset_label='DGP', link=REAL,
                     smooths={'not_a_column': SmoothSpec(1, 'steady', confidence=1.0)}, meta={})
    with pytest.warns(UserWarning, match='no rule for routing feature'):
        t = run_xy(X, y, dataset_key='dgp', dataset_label='DGP', route_feature='x0',
                   gam_prior=prior, gam_only=True).set_index('model')
    assert np.isclose(float(t.loc['gam', 'RMSE_ood']), float(t.loc['lgbm', 'RMSE_ood']), atol=1e-12)


def test_gam_prior_missing_rule_warns_per_routing_feature():
    """k=2: the missing-rule diagnostic covers EVERY routing axis — a rule present for the top-1
    feature does not silence the warning for a missing second-axis rule."""
    X, y = _two_route_dgp()
    prior = GAMPrior(dataset_key='dgp', dataset_label='DGP', link=REAL,
                     smooths={'x0': SmoothSpec(1, 'steady', confidence=1.0)}, meta={})
    with pytest.warns(UserWarning, match="no rule for routing feature 'x1'"):
        run_xy(X, y, dataset_key='dgp', dataset_label='DGP', k=2, gam_prior=prior, gam_only=True)


def test_prepare_fold_missing_forced_feature_raises():
    X, y = _dgp(_LINEAR)
    tr_idx, val_idx = next(iter(kfold_indices(X, 5, 42)))
    with pytest.raises(ValueError, match='force_feats'):
        prepare_fold(X, y, tr_idx, val_idx, K_DEFAULT, Q_BORDER, Q_OOD, force_feats=['nope'])


def test_gam_only_matches_full_run():                   # --gam-only splice premise: identical rows
    X, y = _dgp(_LINEAR)
    prior = GAMPrior(dataset_key='dgp', dataset_label='DGP', link=REAL,
                     smooths={'x0': SmoothSpec(1, 'steady', confidence=1.0)}, meta={})
    kw = dict(dataset_key='dgp', dataset_label='DGP', route_feature='x0', gam_prior=prior)
    full = run_xy(X, y, **kw).set_index('model')
    only = run_xy(X, y, **kw, gam_only=True).set_index('model')
    assert list(only.index) == ['lgbm', 'gam']
    for m in ('lgbm', 'gam'):
        for c in ('RMSE_core', 'RMSE_border', 'RMSE_ood', 'RMSE_overall'):
            assert np.isclose(float(only.loc[m, c]), float(full.loc[m, c]), rtol=1e-12)


def test_model_names_excludes_gam_by_default():
    assert 'gam' not in model_names() and len(model_names()) == 11
    assert 'gam' in model_names(include_gam=True) and len(model_names(include_gam=True)) == 12


# --------------------------------------------------------------------------------------------------
# Paper-ablation hooks (TAILOR_ABLATION): gate-aligned flat + the transport decomposition
# --------------------------------------------------------------------------------------------------

from experiments.method import gam_generator as _gg


def test_flat_ablation_abstains_exactly_where_canonical_does(monkeypatch):
    """Gate-aligned flat: a slope-vetoed route abstains under flat too (same injection sites)."""
    spec_wrong = SmoothSpec(1, 'steady', confidence=1.0)     # +1 prior on a falling DGP => veto
    fold = _fold(_FALLING)
    base = _base(fold)
    Z_can, _, _ = generate_synthetic_ood(fold, {'x0': spec_wrong}, REAL, base)
    assert len(Z_can) == 0                                   # canonical abstains (gate veto)
    monkeypatch.setattr(_gg, '_ABLATION', 'flat')
    Z_flat, _, _ = generate_synthetic_ood(fold, {'x0': spec_wrong}, REAL, base)
    assert len(Z_flat) == 0                                  # flat must not inject there


def test_flat_ablation_zero_increment_at_canonical_sites(monkeypatch):
    """Where the gate passes, flat injects at the canonical sites with labels pinned to the
    depth-0 anchor (zero increment, identity link)."""
    spec = SmoothSpec(1, 'steady', confidence=1.0)
    fold = _fold(_LINEAR)
    base = _base(fold)
    Z_can, y_can, w_can = generate_synthetic_ood(fold, {'x0': spec}, REAL, base)
    monkeypatch.setattr(_gg, '_ABLATION', 'flat')
    Z_flat, y_flat, w_flat = generate_synthetic_ood(fold, {'x0': spec}, REAL, base)
    pd.testing.assert_frame_equal(Z_flat, Z_can)             # identical synthetic sites
    assert np.allclose(w_flat, w_can)
    n_seed = len(Z_can) // len(GAM_DEPTH_MULTIPLIERS)
    anchor_labels = y_flat.to_numpy()[:n_seed]
    for j in range(1, len(GAM_DEPTH_MULTIPLIERS)):           # every depth repeats the anchor label
        assert np.allclose(y_flat.to_numpy()[j * n_seed:(j + 1) * n_seed], anchor_labels)
    assert not np.allclose(y_can.to_numpy(), y_flat.to_numpy())   # canonical adds beta1*m


def test_no_tail_transport_freezes_aux_at_canonical_anchor(monkeypatch):
    """no_tail_transport keeps the canonical depth-0 anchor (labels identical to canonical) and
    freezes aux coordinates there for every d > 0, while the route still advances."""
    spec = SmoothSpec(1, 'steady', confidence=1.0)
    fold = _corr_fold()
    base = _base(fold)
    Z_can, y_can, _ = generate_synthetic_ood(fold, {'x0': spec}, REAL, base)
    monkeypatch.setattr(_gg, '_ABLATION', 'no_tail_transport')
    Z_nt, y_nt, _ = generate_synthetic_ood(fold, {'x0': spec}, REAL, base)
    n_seed = len(Z_nt) // len(GAM_DEPTH_MULTIPLIERS)
    tau_ood = fold.thr['x0'][1]
    # route advances on the per-seed proportional grid in both runs
    seeds_nt = fold.Z_tr[fold.border_bands['x0']]
    h_nt = tau_ood - seeds_nt['x0'].to_numpy(dtype=float)
    for j, lam in enumerate(sorted(GAM_DEPTH_MULTIPLIERS)):
        assert np.allclose(Z_nt['x0'].to_numpy()[j * n_seed:(j + 1) * n_seed], tau_ood + lam * h_nt)
    # aux frozen at the depth-0 (anchor) positions for every depth
    anchor_c = Z_nt['c'].to_numpy()[:n_seed]
    for j in range(1, len(GAM_DEPTH_MULTIPLIERS)):
        assert np.allclose(Z_nt['c'].to_numpy()[j * n_seed:(j + 1) * n_seed], anchor_c)
    # canonical moves the correlated aux with depth; the frozen positions are exactly the
    # canonical depth-0 anchor, recovered by linearity from the first two canonical blocks
    # (blocks sit at depths 0.5 and 1, so anchor = block(0.5) - 0.5 * per-seed slope)
    d0, d1 = sorted(GAM_DEPTH_MULTIPLIERS)[:2]
    c_b0 = Z_can['c'].to_numpy()[:n_seed]
    c_b1 = Z_can['c'].to_numpy()[n_seed:2 * n_seed]
    slope_vec = (c_b1 - c_b0) / (d1 - d0)
    assert not np.allclose(slope_vec, 0.0)                   # correlated aux really co-moves
    assert np.allclose(c_b0 - d0 * slope_vec, anchor_c)
    # same anchor + same betas => labels identical to canonical
    assert np.allclose(y_nt.to_numpy(), y_can.to_numpy())


def test_no_transport_freezes_aux_at_seed(monkeypatch):
    """no_transport (combined arm) zeroes the conditional slopes entirely: aux coordinates equal
    the raw seed values at every depth, including the depth-0 anchor."""
    spec = SmoothSpec(1, 'steady', confidence=1.0)
    fold = _corr_fold()
    base = _base(fold)
    monkeypatch.setattr(_gg, '_ABLATION', 'no_transport')
    Z_nt, _, _ = generate_synthetic_ood(fold, {'x0': spec}, REAL, base)
    n_seed = len(Z_nt) // len(GAM_DEPTH_MULTIPLIERS)
    seeds = fold.Z_tr[fold.border_bands['x0']]
    seed_c = seeds['c'].to_numpy()
    for j in range(len(GAM_DEPTH_MULTIPLIERS)):
        assert np.allclose(Z_nt['c'].to_numpy()[j * n_seed:(j + 1) * n_seed], seed_c)


# --------------------------------------------------------------------------------------------------
# Seed-proportional OOD placement (the canonical generator)
# --------------------------------------------------------------------------------------------------

def test_proportional_depths_scale_with_seed_distance():
    """Route coordinate per block = tau_ood + lam * (tau_ood - z_seed) per seed; aux coordinates
    ride the transported path at the per-seed depth."""
    spec = SmoothSpec(1, 'steady', confidence=1.0)
    fold = _corr_fold()
    base = _base(fold)
    Z_syn, _, _ = generate_synthetic_ood(fold, {'x0': spec}, REAL, base)
    seeds = fold.Z_tr[fold.border_bands['x0']]
    tau_ood = fold.thr['x0'][1]
    h = tau_ood - seeds['x0'].to_numpy(dtype=float)
    assert np.all(h > 0)
    n_seed = len(seeds)
    slopes = _conditional_slopes(fold, 'x0')
    for j, lam in enumerate(sorted(GAM_DEPTH_MULTIPLIERS)):
        blk = Z_syn.iloc[j * n_seed:(j + 1) * n_seed]
        assert np.allclose(blk['x0'].to_numpy(), tau_ood + lam * h)      # per-seed placement
        # aux transported to the per-seed depth: step = lam*h + (tau_ood - z_seed) = (1+lam)*h
        assert np.allclose(blk['c'].to_numpy(),
                           seeds['c'].to_numpy(dtype=float) + slopes['c'] * (1 + lam) * h)


def test_proportional_labels_use_per_seed_depths():
    """Identity link + steady: y_syn - anchor_label = beta1 * lam * h_s / scale per seed."""
    spec = SmoothSpec(1, 'steady', confidence=1.0)
    fold = _fold(_LINEAR)
    base = _base(fold)
    Z_syn, y_syn, _ = generate_synthetic_ood(fold, {'x0': spec}, REAL, base)
    beta1, beta2 = fit_smooth(fold, 'x0', spec, REAL)
    assert beta1 > 0 and beta2 == 0.0
    seeds = fold.Z_tr[fold.border_bands['x0']]
    _, tau_ood, scale = _threshold_geometry(fold, 'x0')
    h = tau_ood - seeds['x0'].to_numpy(dtype=float)
    slopes = _conditional_slopes(fold, 'x0')
    anchor = _transport(seeds, 'x0', tau_ood, scale, slopes, 0.0)
    anchor_raw = np.asarray(predict_lgbm(base, anchor), dtype=float)
    n_seed = len(seeds)
    for j, lam in enumerate(sorted(GAM_DEPTH_MULTIPLIERS)):
        got = y_syn.to_numpy()[j * n_seed:(j + 1) * n_seed]
        assert np.allclose(got, anchor_raw + beta1 * lam * h / scale)


# --------------------------------------------------------------------------------------------------
# Two-scope-gated conditional transport (the canonical estimator)
# --------------------------------------------------------------------------------------------------

def _transport_fold(seed=0, n=1400):
    """x0 route; c = persistent linear coupling; dec = coupling that decays before the frontier;
    ind = independent noise."""
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0.0, 10.0, n)
    c = 2.0 * x0 + rng.normal(0.0, 0.5, n)
    dec = np.where(x0 < 6.0, 1.5 * x0, 9.0) + rng.normal(0.0, 0.3, n)   # flattens well below q80
    ind = rng.normal(0.0, 1.0, n)
    X = pd.DataFrame({'x0': x0, 'c': c, 'dec': dec, 'ind': ind})
    y = pd.Series(x0 + rng.normal(0.0, 0.3, n))
    tr, va = next(iter(kfold_indices(X, 5, 42)))
    return prepare_fold(X, y, tr, va, K_DEFAULT, Q_BORDER, Q_OOD, force_feats=['x0'])


def test_two_scope_transport_directional_min():
    fold = _transport_fold()
    slopes = _conditional_slopes(fold, 'x0')
    assert slopes['x0'] == 1.0
    assert abs(slopes['c']) > 0.5             # persistent coupling transported near full strength
    assert abs(slopes['dec']) < 0.3           # decayed coupling damped to the frontier magnitude
    assert abs(slopes['ind']) < 0.3           # noise damped or sign-vetoed
    # every kept slope is the conservative directional min of the two scopes
    tb, to, sc = _threshold_geometry(fold, 'x0')
    r = fold.Z_tr['x0'].to_numpy(dtype=float)
    for feat in ('c', 'dec', 'ind'):
        aux = fold.Z_tr[feat].to_numpy(dtype=float)
        g = _fan_gijbels_fit(r, aux, tb, to, sc, 1, 'global').coef[1]
        b = _fan_gijbels_fit(r, aux, tb, to, sc, 1, 'threshold').coef[1]
        want = min(g, b, key=abs) if g * b > 0 else 0.0
        assert np.isclose(slopes[feat], want)
