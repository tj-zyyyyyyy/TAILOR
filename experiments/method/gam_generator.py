"""Conditional GAM tail generation over the routing features.

A single Fan--Gijbels local-polynomial operator estimates response derivatives on the raw y
scale (local-linear for D1, local-quadratic for D2), then the chain rule maps them to the link
scale at the Pi_{S_eps}-projected intercept:
``D1 = g'(c~0) c1``; ``D2 = g''(c~0) c1^2 + g'(c~0) 2 c2``. The operator runs on a global
retained scope and on the border--ood threshold scope; each derivative is gated by the
directional minimum of the two (clipped at 0), so the data can dampen or veto the elicited shape
but never reverse or amplify it. A floored tail (c1 -> 0 at the support bound) abstains through
this same veto, so no separate boundary rule is needed.

Each routing feature in ``fold.feats`` is realized independently: its frozen raw border-band
seeds (``fold.border_bands[feat]``) are transported jointly along that feature's retained-data
two-scope-gated best-linear conditional path (a coordinate moves only where the frontier window
confirms the global slope's direction, at the directional-min magnitude; otherwise it keeps its
observed seed value), one block per depth multiplier lambda with each seed at its own proportional
depth ``lambda * h_s`` (``h_s`` = the seed's frontier distance).

Every label is referenced to the depth-0 anchor, the same seeds transported to the frontier
(``route == tau_ood``). The base LightGBM is evaluated THERE, never beyond its own training range,
and the smooth ``f(depth)`` supplies the entire beyond-threshold remainder:
``y_syn = g^-1(g(Pi(f_LGB(x_anchor))) + f(depth))``. The anchor is the label's reference level, not
an injected training row; adding it as a row would only restate what the base model already
predicts. Labels are not clipped: ``g^-1`` maps into the open support, which is the only bound the
declared support licenses. Abstention is per-smooth; if every routing feature abstains the output
is empty (plain LGBM).

Leak-safety: each smooth reads only the frozen ``fold.thr[feat]`` thresholds, the frozen raw
``fold.border_bands[feat]`` seed mask, and the retained ``fold.Z_tr`` rows -- never the dropped
routing-OOD rows, which are absent from ``FoldData``.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from experiments.lib.base_lgbm import predict_lgbm
from experiments.method.config import (
    GAM_DEPTH_MULTIPLIERS,
    GAM_RHO,
    GAM_W0,
    MIN_SCOPE_FIT,
)
from experiments.method.gam_rules import (
    LinkSpec,
    SmoothSpec,
    g_double_prime,
    g_prime,
    gam_label,
    project_support,
    support_margin,
)

# --- paper-ablation hooks ----------------------------------------------------
# Env-guarded switches for --gam-only splice ablations; every default (env
# unset) is byte-identical to the canonical pipeline. Never set these for
# canonical runs.
#   TAILOR_ABLATION in {flat, no_veto, global_only, border_only, no_transport,
#     no_tail_transport}
#   TAILOR_INSTRUMENT = JSONL path: per-(dataset, fold, route) abstention
#     causes and injection counts for the anatomy table.
import json as _json
import os as _os

_ABLATION = _os.environ.get('TAILOR_ABLATION', '')
_INSTR_PATH = _os.environ.get('TAILOR_INSTRUMENT')
_INSTR_CTX = {'dataset': None, 'fold': None}


def set_instrument_context(dataset, fold):
    _INSTR_CTX['dataset'], _INSTR_CTX['fold'] = dataset, fold


def _emit(route, cause, n_injected=0):
    if not _INSTR_PATH:
        return
    with open(_INSTR_PATH, 'a') as fh:
        fh.write(_json.dumps({'dataset': _INSTR_CTX['dataset'], 'fold': _INSTR_CTX['fold'],
                              'route': route, 'cause': cause,
                              'n_injected': int(n_injected)}) + '\n')
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LocalPolyFit:
    """One raw-scale local-polynomial fit: full coefficient vector + explicit availability."""

    coef: tuple = ()
    available: bool = False


def _empty(fold):
    return (pd.DataFrame(columns=list(fold.Z_tr.columns)), pd.Series(dtype=float),
            np.array([], dtype=float))


def _threshold_geometry(fold, feat):
    if feat not in fold.thr:
        return None
    tau_border, tau_ood = fold.thr[feat]                 # threshold VALUES in z-units (not levels)
    if not np.isfinite(tau_border) or not np.isfinite(tau_ood):
        return None
    # Z is standardized on retained rows. One unit is the honest retained SD; StandardScaler also
    # uses scale=1 for a route that becomes constant only after the OOD rows are removed.
    return float(tau_border), float(tau_ood), 1.0


def _support_eps(fold, link: LinkSpec):
    """Per-fold Pi_{S_eps} margin: the RETAINED train y-range fed to ``gam_rules.support_margin``
    (leak-free; the one shared margin for the anchor projection AND the chain-rule intercepts).
    None for real/interval, whose margin is definitional and resolved inside gam_rules."""
    if link.support not in ('lower', 'upper'):
        return None
    y_range = float(np.max(fold.y_tr)) - float(np.min(fold.y_tr))
    return support_margin(link, y_range)


def _fan_gijbels_fit(x, response, tau_border, tau_ood, scale, order, scope):
    """Raw-scale local-polynomial fit at the OOD threshold; returns the FULL coefficient vector.

    Let ``u=(x-tau_ood)/scale``. The global scope uses every honest row below the OOD threshold;
    the threshold scope uses the frozen one-sided border--ood window. A rectangular kernel keeps
    that localization and introduces no bandwidth parameter. Polynomial degree equals ``order``.
    """
    if order not in (1, 2):
        raise ValueError(f'order must be 1 or 2, got {order}')
    if scope not in ('global', 'threshold'):
        raise ValueError(f'scope must be global or threshold, got {scope!r}')
    x = np.asarray(x, dtype=float)
    response = np.asarray(response, dtype=float)
    finite = np.isfinite(x) & np.isfinite(response)
    u = (x - float(tau_ood)) / float(scale)
    mask = finite & (x < float(tau_ood))
    if scope == 'threshold':
        mask &= (x >= float(tau_border))
    u, response = u[mask], response[mask]
    need = max(MIN_SCOPE_FIT, order + 1)
    if len(u) < need or np.unique(u).size < order + 1:
        return LocalPolyFit()
    design = np.column_stack([u ** k for k in range(order + 1)])
    coef, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
    if rank < order + 1 or not np.all(np.isfinite(coef)):
        return LocalPolyFit()
    return LocalPolyFit(coef=tuple(float(c) for c in coef), available=True)


def _link_scale_derivative(fit: LocalPolyFit, order, link: LinkSpec, eps):
    """Chain-rule link-scale derivative from one raw-y fit.

    ``c~0 = Pi_{S_eps}(c0)``; D1 = g'(c~0) c1; D2 = g''(c~0) c1^2 + g'(c~0) 2 c2 -- each fit uses
    its OWN intercept and (for order 2) its own c1. The intercept is projected onto S_eps so g'
    stays finite at boundary mass; the directional-min gate downstream absorbs the read.
    """
    c0_tilde = float(project_support(fit.coef[0], link, eps))
    gp = float(g_prime(c0_tilde, link, eps))
    if order == 1:
        return gp * fit.coef[1]
    gpp = float(g_double_prime(c0_tilde, link, eps))
    return gpp * fit.coef[1] ** 2 + gp * 2.0 * fit.coef[2]


def _two_scope_magnitude(fold, feat, y_raw, link: LinkSpec, eps, sign, order):
    """Directional min of the global and threshold-scope link-scale derivatives, or None if vetoed.

    The raw-y Fan--Gijbels read is chain-ruled to the link scale PER SCOPE (each scope's own
    intercept), then the directional min lets the data confirm and dampen the elicited shape,
    never reverse or amplify it (min <= 0 => the data reverses the elicited sign => veto). At the
    support bound a floored tail has c1 -> 0, so this same directional/magnitude veto already
    abstains -- no separate boundary rule needed (the intercept projection keeps g' finite there).
    """
    threshold = _threshold_geometry(fold, feat)
    if threshold is None:
        return None
    tau_border, tau_ood, scale = threshold
    x = fold.Z_tr[feat].to_numpy(dtype=float)
    # Paper ablations: no_veto/global_only read the global scope only; border_only reads the
    # threshold scope only. Canonical (env unset) keeps both scopes and the directional min.
    scopes = {'no_veto': ('global',), 'global_only': ('global',),
              'border_only': ('threshold',)}.get(_ABLATION, ('global', 'threshold'))
    directed = []
    for scope in scopes:
        fit = _fan_gijbels_fit(x, y_raw, tau_border, tau_ood, scale, order, scope)
        if not fit.available:
            return None
        directed.append(sign * _link_scale_derivative(fit, order, link, eps))
    magnitude = min(directed)
    if _ABLATION == 'no_veto':                              # ungated: no clip at 0, raw data sign
        return float(magnitude) if np.isfinite(magnitude) else None
    if not np.isfinite(magnitude) or magnitude <= 0.0:      # data reverses the elicited sign -> veto
        return None
    return float(magnitude)


def fit_smooth(fold, feat, spec: SmoothSpec, link: LinkSpec):
    """(beta1, beta2) for one smooth on the LINK scale -- one two-scope gate at every order.

    The LLM elicits coefficient signs in y-space; the chain-ruled derivatives live on the link
    scale, so the elicited signs are re-oriented by ``link.orientation`` before gating (else an
    upper-support prior gates backwards). The family/order are fixed by the elicited regime, never
    chosen from data -- the data only gates magnitude (dampen/veto via the two-scope directional
    min). Steady/decelerating have one free coefficient. Accelerating keeps beta1 and confirms
    curvature only if the second-order gate passes (linear fallback otherwise). Turning is atomic
    -- either order failing zeroes both. Returns ``(0.0, 0.0)`` for any abstention. ``confidence``
    does not enter the shape fit -- it scales the injected weight and gates realization in
    ``generate_synthetic_ood``.
    """
    if not spec.active:
        return 0.0, 0.0
    if feat not in fold.Z_tr.columns:
        return 0.0, 0.0
    y_raw = np.asarray(fold.y_tr, dtype=float)
    eps = _support_eps(fold, link)
    o = link.orientation
    s1, s2 = spec.sign_beta1 * o, spec.sign_beta2 * o
    m1 = _two_scope_magnitude(fold, feat, y_raw, link, eps, s1, 1)
    if m1 is None:                                          # direction vetoed => whole smooth abstains
        _emit(feat, 'slope_veto')
        return 0.0, 0.0
    beta1 = GAM_RHO * s1 * m1
    if spec.regime not in ('accelerating', 'turning'):      # steady / decelerating: one free derivative
        return beta1, 0.0
    m2 = _two_scope_magnitude(fold, feat, y_raw, link, eps, s2, 2)
    if spec.regime == 'accelerating':                       # curvature optional: degrade to linear
        beta2 = GAM_RHO * s2 * m2 / 2.0 if m2 is not None else 0.0
        return beta1, beta2
    if m2 is None:                                          # turning: atomic -- whole hump or nothing
        _emit(feat, 'turning_atomic_veto')
        return 0.0, 0.0
    return beta1, GAM_RHO * s2 * m2 / 2.0


def _conditional_slopes(fold, route_feat):
    """Best linear conditional transport dE[Z_j]/d(route-depth), fitted on honest rows only.

    The predictor is the route feature in retained-standard-deviation units. This is the same
    global local-linear Fan--Gijbels operator used for the response D1, on the RAW feature scale
    (no link -- the response is another feature). Residual-preserving transport then keeps each
    seed's deviation from the conditional mean.
    """
    threshold = _threshold_geometry(fold, route_feat)
    if threshold is None:
        return None
    tau_border, tau_ood, scale = threshold
    route = fold.Z_tr[route_feat].to_numpy(dtype=float)
    slopes = {}
    # Categorical one-hot indicators and non-Continuous numeric covariates stay fixed at each
    # seed's observed value. Only Continuous coordinates define meaningful beyond-range transport.
    for feat in fold.geometry_columns:
        if feat == route_feat:
            slopes[feat] = scale           # route moves one-for-one (set exactly in _transport)
            continue
        if _ABLATION == 'no_transport':                     # paper ablation: aux coordinates frozen
            slopes[feat] = 0.0
            continue
        aux = fold.Z_tr[feat].to_numpy(dtype=float)
        # Two-scope directional min -- the same gate the response derivatives pass: the global
        # slope must be confirmed in sign by the frontier window, and the kept slope is the
        # conservative directional min of the two fits. A coupling the frontier window reverses
        # is not extrapolated; that coordinate keeps each seed's own observed value instead.
        fit_g = _fan_gijbels_fit(route, aux, tau_border, tau_ood, scale, 1, 'global')
        fit_b = _fan_gijbels_fit(route, aux, tau_border, tau_ood, scale, 1, 'threshold')
        ag = fit_g.coef[1] if fit_g.available else 0.0
        ab = fit_b.coef[1] if fit_b.available else 0.0
        slopes[feat] = min(ag, ab, key=abs) if ag * ab > 0.0 else 0.0
    return slopes


def _transport(seeds, route_feat, tau_ood, scale, slopes, target_depth):
    # target_depth is a scalar (the anchor at depth 0) or a per-seed vector (the proportional
    # depth blocks); both broadcast against the per-seed seed_depth.
    target_depth = np.asarray(target_depth, dtype=float)
    seed_depth = (seeds[route_feat].to_numpy(dtype=float) - tau_ood) / scale
    step = target_depth - seed_depth
    out = seeds.copy()
    for feat, slope in slopes.items():
        out[feat] = seeds[feat].to_numpy(dtype=float) + slope * step
    out[route_feat] = tau_ood + scale * target_depth         # exact by construction
    return out


def _feature_border_seeds(fold, feat):
    """Retained rows in ``feat``'s own raw border band ``[tau_border, tau_ood)`` -- the honest
    frontier anchors for that feature's marginal tail. The mask is frozen in ``prepare_fold`` on
    the RAW retained frame (one home with the router's strata; a NaN routing value never seeds --
    the imputed ``Z_tr`` could not distinguish it). With k=1 this is exactly the
    ``strata_tr == 'border'`` stratum, so the single-route path is unchanged.
    """
    return fold.Z_tr[fold.border_bands[feat]]


def _feature_blocks(fold, route_feat, spec, link: LinkSpec, base_model, eps):
    """The (blocks, labels, weights) realizing ONE routing feature's smooth, or None if it abstains
    (missing/degenerate route, too few own-border seeds, no/zero/dormant rule, or gate veto).

    Reads only ``fold.thr[route_feat]`` (frozen), ``fold.border_bands[route_feat]`` (frozen, raw)
    and ``fold.Z_tr`` (retained) -> leak-safe.
    """
    threshold = _threshold_geometry(fold, route_feat)
    if threshold is None:
        return None
    _, tau_ood, scale = threshold
    # A numeric route can become constant after its upper level is removed (most commonly a binary
    # indicator with border=0, ood=1). Extrapolating it to 1.5, 2, ... is not a continuous tail and
    # the retained data cannot estimate conditional transport. Abstain instead of inventing a unit
    # scale merely because StandardScaler represents a constant column with scale=1.
    route_values = fold.Z_tr[route_feat].to_numpy(dtype=float)
    if np.unique(route_values[np.isfinite(route_values)]).size < 2:
        _emit(route_feat, 'constant_route')
        return None
    seeds = _feature_border_seeds(fold, route_feat)
    if len(seeds) < MIN_SCOPE_FIT:
        _emit(route_feat, 'too_few_seeds')
        return None
    if spec is None or not spec.active or spec.confidence <= 0.0:
        _emit(route_feat, 'missing_rule' if spec is None
              else ('direction_0' if not spec.active else 'zero_confidence'))
        return None
    beta1, beta2 = fit_smooth(fold, route_feat, spec, link)
    if beta1 == 0.0 and beta2 == 0.0:                       # gate vetoed => this feature abstains
        return None
    if _ABLATION == 'flat':                                 # paper ablation: anchored mass, zero
        beta1, beta2 = 0.0, 0.0                             # increment, canonical injection sites
    slopes = _conditional_slopes(fold, route_feat)
    if slopes is None:
        return None

    # Anchor block = the SAME seeds transported to depth 0 (route exactly at tau_ood, aux
    # coordinates at x_seed_j - s_j u_seed). It is the label's reference level, not a synthetic
    # training row: the base model is read only here, inside its own range, and f_route(m) supplies
    # the entire beyond-threshold remainder.
    anchor_block = _transport(seeds, route_feat, tau_ood, scale, slopes, 0.0)
    anchor_raw = np.asarray(predict_lgbm(base_model, anchor_block), dtype=float)

    blocks, labels = [], []
    h = tau_ood - seeds[route_feat].to_numpy(dtype=float)   # each seed's distance to the frontier
    for lam in GAM_DEPTH_MULTIPLIERS:
        depth = lam * h / scale                # seed-scaled placement (SD units): the synthetic
                                               # cloud mirrors the border band's density decay
        if _ABLATION == 'no_tail_transport':   # paper ablation: canonical depth-0 anchor kept,
            block = anchor_block.copy()        # aux coordinates frozen there for every d > 0
            block[route_feat] = tau_ood + scale * np.asarray(depth, dtype=float)
            blocks.append(block)
        else:
            blocks.append(_transport(seeds, route_feat, tau_ood, scale, slopes, depth))
        # y_syn = g^-1(g(Pi(anchor)) + f_route(m)) via the shared composer. Unclipped: the inverse
        # link already confines the label to the open declared support, and any tighter envelope
        # would be an empirical bound on y that the tail prior does not license.
        labels.append(gam_label(anchor_raw, depth, spec, beta1, beta2, link, eps))

    weights = np.full(len(seeds) * len(GAM_DEPTH_MULTIPLIERS), GAM_W0 * spec.confidence)
    _emit(route_feat, 'inject', n_injected=len(seeds) * len(GAM_DEPTH_MULTIPLIERS))
    return blocks, labels, weights


def generate_synthetic_ood(fold, smooths, link: LinkSpec, base_model):
    """Generate the per-route GAM tail blocks over all routing features and their labels.

    ``smooths`` is the prior's full ``{feature: SmoothSpec}`` mapping; a smooth is realized once
    per feature in ``fold.feats`` (the top-k routing axes) and every non-routing feature's rule
    stays dormant. Returns ``(Z_syn, y_syn, w_syn)`` with raw-scale ``y_syn``, or empty arrays
    (plain LGBM) when every routing feature abstains.
    """
    eps = _support_eps(fold, link)

    all_blocks, all_labels, all_weights = [], [], []
    for route_feat in fold.feats:
        spec = smooths.get(route_feat) if smooths else None
        out = _feature_blocks(fold, route_feat, spec, link, base_model, eps)
        if out is None:
            continue
        blocks, labels, weights = out
        all_blocks.extend(blocks)
        all_labels.extend(labels)
        all_weights.append(weights)

    if not all_blocks:
        return _empty(fold)
    return (pd.concat(all_blocks, ignore_index=True),
            pd.Series(np.concatenate(all_labels)),
            np.concatenate(all_weights))
