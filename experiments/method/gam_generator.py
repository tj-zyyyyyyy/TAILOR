"""Conditional GAM tail generation over the routing (feature, side) pairs.

A single Fan--Gijbels local-polynomial operator estimates response derivatives on the raw y scale
(local-linear for D1, local-quadratic for D2), then the chain rule maps them to the link scale at
the Pi_{S_eps}-projected intercept: ``D1 = g'(c~0) c1``; ``D2 = g''(c~0) c1^2 + g'(c~0) 2 c2``. The
operator runs on a global retained scope and on the border--ood threshold scope, and each
derivative is gated by the directional minimum of the two (clipped at 0), so the data can dampen or
veto the elicited shape but never reverse or amplify it. A floored tail (c1 -> 0 at the support
bound) abstains through that same veto, so no separate boundary rule is needed.

Every quantity this module measures or places lives in the ORIENTED depth coordinate
``u = s (x - tau_ood^s)``, where ``s = SIDE_SIGN[side]`` and ``u >= 0`` points OUT of the retained
range on the side being served. Fits therefore return OUTWARD derivatives on both sides, which is
what lets one shape vocabulary carry the same meaning at either end of an axis
(``gam_rules.outward_direction`` is the one home of that convention). ``s`` enters at exactly four
kinds of site, marked ``s 1/4`` .. ``s 4/4`` below: the definition of ``u``, the two scope masks,
the route placement, and the seed's frontier distance ``h_s``. Nothing else re-applies it.

Each route in ``fold.routes`` is realized independently: its frozen raw border-band seeds
(``fold.border_bands[(feat, side)]``) are transported jointly along that route's retained-data
two-scope-gated best-linear conditional path, one block per depth multiplier lambda with each seed
at its own proportional depth ``lambda * h_s`` (``h_s`` = the seed's distance to its own frontier).

Every label is referenced to the depth-0 anchor, the same seeds transported to the frontier
(``route == tau_ood^s``). The base LightGBM is evaluated THERE, never beyond its own training range,
and the smooth supplies the entire beyond-threshold remainder:
``y_syn = g^-1(g(Pi(f_LGB(x_anchor))) + f(depth))``. The anchor is the label's reference level, not
an injected training row. Labels are not clipped, since ``g^-1`` already maps into the open
declared support. Abstention is per-route; if every route abstains the output is empty (plain LGBM).

Leak-safety: each smooth reads only the frozen ``fold.thr[(feat, side)]`` thresholds, the frozen raw
``fold.border_bands[(feat, side)]`` seed mask, and the retained ``fold.Z_tr`` rows -- never the
dropped routing-OOD rows, which are absent from ``FoldData``.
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
    SIDE_SIGN,
)
from experiments.method.gam_rules import (
    LinkSpec,
    SmoothSpec,
    g_double_prime,
    g_prime,
    gam_label,
    outward_direction,
    project_support,
    support_margin,
)

# --- paper-ablation hooks ----------------------------------------------------
# Env-guarded switches for --gam-only splice ablations; with the env unset every default is the
# canonical pipeline. Never set these for canonical runs.
#   TAILOR_ABLATION in {flat, no_veto, global_only, border_only, no_transport, no_tail_transport}
#   TAILOR_INSTRUMENT = JSONL path for per-(dataset, fold, route) abstention causes and injection
#     counts, used by the anatomy table.
import json as _json
import os as _os

_ABLATION = _os.environ.get('TAILOR_ABLATION', '')
_INSTR_PATH = _os.environ.get('TAILOR_INSTRUMENT')
_INSTR_CTX = {'dataset': None, 'fold': None}


def set_instrument_context(dataset, fold):
    _INSTR_CTX['dataset'], _INSTR_CTX['fold'] = dataset, fold


def _emit(route_feat, side, cause, n_injected=0):
    if not _INSTR_PATH:
        return
    # ``route`` stays the FEATURE name with ``side`` as a field beside it, so the anatomy table can
    # be grouped by feature, by side, or by the route without parsing a composite string.
    with open(_INSTR_PATH, 'a') as fh:
        fh.write(_json.dumps({'dataset': _INSTR_CTX['dataset'], 'fold': _INSTR_CTX['fold'],
                              'route': route_feat, 'side': side, 'cause': cause,
                              'n_injected': int(n_injected)}) + '\n')
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LocalPolyFit:
    """One raw-scale local-polynomial fit: the full coefficient vector, empty when unavailable."""

    coef: tuple = ()

    @property
    def available(self) -> bool:
        return bool(self.coef)


def _empty(fold):
    return (pd.DataFrame(columns=list(fold.Z_tr.columns)), pd.Series(dtype=float),
            np.array([], dtype=float))


# The two scope masks (s 2/4). The band is outward-OPEN at tau_ood and inward-CLOSED at tau_border,
# mirroring ``minmax_router.beyond``, because the frozen seed mask ``fold.border_bands`` comes from
# that predicate: a row that seeds must also be a row that informs the band fit. NaN compares False
# in every branch, so a missing routing value neither seeds nor is fitted -- which is why
# ``_inward`` is NOT ``~beyond(...)``, whose complement would admit NaN back into the global scope.

def _inward(x, tau_ood, side_sign):
    """Rows on the retained side of this route's OOD threshold."""
    return x < tau_ood if side_sign > 0 else x > tau_ood


def _in_band(x, tau_border, side_sign):
    """Rows at or outward of this route's border threshold."""
    return x >= tau_border if side_sign > 0 else x <= tau_border


def _threshold_geometry(fold, feat, side):
    route = (feat, side)
    if route not in fold.thr:
        # A route the fold never froze is a CALLER error, not an abstention: a None return would
        # read as "this smooth abstains" and silently degrade the gam row to plain LightGBM.
        raise KeyError(f'fold has no route {route!r}; it was prepared with sides={fold.sides!r} '
                       f'over feats={fold.feats!r}')
    tau_border, tau_ood = fold.thr[route]       # threshold VALUES in z-units (not levels), this side's
    if not np.isfinite(tau_border) or not np.isfinite(tau_ood):
        # The one meaning of a None return: this route's geometry is unusable, so abstain.
        return None
    # Z is standardized on retained rows, so one unit of the depth coordinate is one retained SD.
    # The scaler is per COLUMN, so the two sides of a feature share it and only ``side_sign``
    # distinguishes them.
    return float(tau_border), float(tau_ood), SIDE_SIGN[side]


def _support_eps(fold, link: LinkSpec):
    """Per-fold Pi_{S_eps} margin: the RETAINED train y-range fed to ``gam_rules.support_margin``.

    One shared margin for the anchor projection and the chain-rule intercepts. None for
    real/interval, whose margin is definitional and resolved inside gam_rules."""
    if link.support not in ('lower', 'upper'):
        return None
    y_range = float(np.max(fold.y_tr)) - float(np.min(fold.y_tr))
    return support_margin(link, y_range)


def _fan_gijbels_fit(x, response, tau_border, tau_ood, order, scope, side_sign):
    """Raw-scale local-polynomial fit at the OOD threshold; returns the FULL coefficient vector.

    Let ``u = side_sign * (x - tau_ood)``, the depth measured OUTWARD along this route's side. The
    global scope uses every honest row inward of the OOD threshold, the threshold scope the frozen
    border--ood window on that same side. The rectangular kernel introduces no bandwidth parameter.
    Polynomial degree equals ``order``, so ``coef[l]`` is the l-th Taylor coefficient in the
    OUTWARD coordinate and the fit needs no further reorientation.
    """
    if order not in (1, 2):
        raise ValueError(f'order must be 1 or 2, got {order}')
    if scope not in ('global', 'threshold'):
        raise ValueError(f'scope must be global or threshold, got {scope!r}')
    x = np.asarray(x, dtype=float)
    response = np.asarray(response, dtype=float)
    finite = np.isfinite(x) & np.isfinite(response)
    u = side_sign * (x - float(tau_ood))                            # s 1/4: the oriented coordinate
    mask = finite & _inward(x, float(tau_ood), side_sign)
    if scope == 'threshold':
        mask &= _in_band(x, float(tau_border), side_sign)
    u, response = u[mask], response[mask]
    need = max(MIN_SCOPE_FIT, order + 1)
    if len(u) < need or np.unique(u).size < order + 1:
        return LocalPolyFit()
    design = np.column_stack([u ** k for k in range(order + 1)])
    coef, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
    if rank < order + 1 or not np.all(np.isfinite(coef)):
        return LocalPolyFit()
    return LocalPolyFit(coef=tuple(float(c) for c in coef))


def _link_scale_derivative(fit: LocalPolyFit, order, link: LinkSpec, eps):
    """Chain-rule link-scale derivative from one raw-y fit.

    ``c~0 = Pi_{S_eps}(c0)``; D1 = g'(c~0) c1; D2 = g''(c~0) c1^2 + g'(c~0) 2 c2 -- each fit uses
    its OWN intercept and (for order 2) its own c1. The intercept is projected onto S_eps so g'
    stays finite at boundary mass.

    Side-free by construction, so it takes no side argument: the reparameterization
    ``x = tau_ood^s + s u`` is affine, so ``s`` lives inside ``c1`` and cancels in ``c1^2``, and
    ``c2 = (1/2) s^2 mu''(x)`` carries no orientation at all. Both returns are therefore already
    the OUTWARD link-scale derivatives on either side.
    """
    c0_tilde = float(project_support(fit.coef[0], link, eps))
    gp = float(g_prime(c0_tilde, link, eps))
    if order == 1:
        return gp * fit.coef[1]
    gpp = float(g_double_prime(c0_tilde, link, eps))
    return gpp * fit.coef[1] ** 2 + gp * 2.0 * fit.coef[2]


def _two_scope_magnitude(fold, feat, side, y_raw, link: LinkSpec, eps, sign, order):
    """Directional min of the global and threshold-scope link-scale derivatives, or None if vetoed.

    The raw-y Fan--Gijbels read is chain-ruled to the link scale PER SCOPE (each scope's own
    intercept), then the directional min lets the data confirm and dampen the elicited shape but
    never reverse or amplify it (min <= 0 means the data reverses the elicited sign, so veto). A
    tail floored at the support bound has c1 -> 0 and abstains through that same veto. Both scopes
    are oriented, so ``sign`` is compared against outward derivatives on either side.
    """
    threshold = _threshold_geometry(fold, feat, side)
    if threshold is None:
        return None
    tau_border, tau_ood, side_sign = threshold
    x = fold.Z_tr[feat].to_numpy(dtype=float)
    # Paper ablations: no_veto/global_only read the global scope only, border_only the threshold
    # scope only. Canonical keeps both scopes and the directional min.
    scopes = {'no_veto': ('global',), 'global_only': ('global',),
              'border_only': ('threshold',)}.get(_ABLATION, ('global', 'threshold'))
    directed = []
    for scope in scopes:
        fit = _fan_gijbels_fit(x, y_raw, tau_border, tau_ood, order, scope, side_sign)
        if not fit.available:
            return None
        directed.append(sign * _link_scale_derivative(fit, order, link, eps))
    magnitude = min(directed)
    if _ABLATION == 'no_veto':                              # ungated: no clip at 0, raw data sign
        return float(magnitude) if np.isfinite(magnitude) else None
    if not np.isfinite(magnitude) or magnitude <= 0.0:      # data reverses the elicited sign -> veto
        return None
    return float(magnitude)


def fit_smooth(fold, feat, side, spec: SmoothSpec, link: LinkSpec):
    """(beta1, beta2) for one route's smooth on the LINK scale -- one two-scope gate at every order.

    The LLM elicits coefficient signs in y-space while the chain-ruled derivatives live on the link
    scale, so the elicited signs are re-oriented by ``link.orientation`` before gating. Family and
    order are fixed by the elicited regime, never chosen from data; the data gates magnitude only.
    Steady/decelerating have one free coefficient. Accelerating keeps beta1 and confirms curvature
    only if the second-order gate passes, falling back to linear. Turning is atomic: either order
    failing zeroes both, and ``s2 = -s1`` with positive magnitudes gives ``beta1 beta2 < 0``, so
    the turn sits at a positive OUTWARD depth on both sides. Returns ``(0.0, 0.0)`` to abstain.
    ``confidence`` scales the injected weight in ``generate_synthetic_ood``, not the shape fit.
    """
    if not spec.active:
        return 0.0, 0.0
    if feat not in fold.Z_tr.columns:
        return 0.0, 0.0
    y_raw = np.asarray(fold.y_tr, dtype=float)
    eps = _support_eps(fold, link)
    o = link.orientation
    # Reading the order-1 sign through ``outward_direction`` keeps the outward convention in one
    # home and rejects an unknown side. The order-2 sign is side-free for the same reason the
    # regime words are, so s2 comes straight off the spec.
    s1, s2 = outward_direction(spec, side) * o, spec.sign_beta2 * o
    m1 = _two_scope_magnitude(fold, feat, side, y_raw, link, eps, s1, 1)
    if m1 is None:                                          # direction vetoed => whole smooth abstains
        _emit(feat, side, 'slope_veto')
        return 0.0, 0.0
    beta1 = GAM_RHO * s1 * m1
    if spec.regime not in ('accelerating', 'turning'):      # steady / decelerating: one free derivative
        return beta1, 0.0
    m2 = _two_scope_magnitude(fold, feat, side, y_raw, link, eps, s2, 2)
    if spec.regime == 'accelerating':                       # curvature optional: degrade to linear
        beta2 = GAM_RHO * s2 * m2 / 2.0 if m2 is not None else 0.0
        return beta1, beta2
    if m2 is None:                                          # turning: atomic -- whole hump or nothing
        _emit(feat, side, 'turning_atomic_veto')
        return 0.0, 0.0
    return beta1, GAM_RHO * s2 * m2 / 2.0


def _conditional_slopes(fold, route_feat, side):
    """Best linear conditional transport dE[Z_j]/du, fitted on honest rows only.

    The predictor is the route feature's OUTWARD depth in retained-SD units, using the same global
    local-linear Fan--Gijbels operator as the response D1 but on the RAW feature scale (here the
    response is another feature). Because the predictor is ``u`` and not ``x``, the slopes already
    carry this side's orientation.

    Aux-lane coordinates (``fold.aux``) get slope 0: a one-hot indicator or integer count has no
    continuum to transport along, so a fitted slope would move it off its own support.
    """
    threshold = _threshold_geometry(fold, route_feat, side)
    if threshold is None:
        return None
    tau_border, tau_ood, side_sign = threshold
    route = fold.Z_tr[route_feat].to_numpy(dtype=float)
    slopes = {}
    for feat in fold.Z_tr.columns:
        if feat == route_feat:
            # Placeholder in ORIENTED units: the route advances one-for-one with u. It never
            # multiplies a step, because _transport sets the route coordinate exactly.
            slopes[feat] = 1.0
            continue
        if feat in fold.aux:
            # Non-continuous coordinate (Integer, Binary, one-hot categorical). A conditional
            # slope would move it off its own support, so it holds each seed's observed value.
            slopes[feat] = 0.0
            continue
        if _ABLATION == 'no_transport':                 # paper ablation: non-route coords frozen
            slopes[feat] = 0.0
            continue
        companion = fold.Z_tr[feat].to_numpy(dtype=float)
        # Two-scope directional min, the same gate the response derivatives pass: the frontier
        # window must confirm the global slope's sign, otherwise the coordinate keeps its own
        # observed value rather than being extrapolated.
        fit_g = _fan_gijbels_fit(route, companion, tau_border, tau_ood, 1, 'global',
                                 side_sign)
        fit_b = _fan_gijbels_fit(route, companion, tau_border, tau_ood, 1, 'threshold',
                                 side_sign)
        ag = fit_g.coef[1] if fit_g.available else 0.0
        ab = fit_b.coef[1] if fit_b.available else 0.0
        slopes[feat] = min(ag, ab, key=abs) if ag * ab > 0.0 else 0.0
    return slopes


def _transport(seeds, route_feat, tau_ood, slopes, target_depth, side_sign):
    # target_depth is a scalar (the anchor at depth 0) or a per-seed vector (the proportional
    # depth blocks); both broadcast against the per-seed seed_depth. Depths are OUTWARD, so
    # target_depth >= 0 and every seed (inward of its frontier) has seed_depth < 0 on either side.
    target_depth = np.asarray(target_depth, dtype=float)
    # s 1/4 again: the same oriented coordinate, now read at the seeds themselves.
    seed_depth = side_sign * (seeds[route_feat].to_numpy(dtype=float) - tau_ood)
    step = target_depth - seed_depth
    out = seeds.astype(float)
    for feat, slope in slopes.items():
        if slope == 0.0 or feat == route_feat:
            continue          # aux coordinates hold their observed value; the route is set below
        # No side_sign here: ``slope`` is dE[X_j]/du from a fit against the same oriented u and
        # ``step`` is in u units, so the orientation is already inside both.
        out[feat] = seeds[feat].to_numpy(dtype=float) + slope * step
    # s 3/4: the route placement, the single spot where an oriented depth returns to the x scale.
    out[route_feat] = tau_ood + side_sign * target_depth                 # exact by construction
    return out


def _feature_border_seeds(fold, feat, side):
    """Retained rows in this route's own raw border band: ``[tau_border^+, tau_ood^+)`` upward,
    ``(tau_ood^-, tau_border^-]`` downward.

    The mask is frozen in ``prepare_fold`` on the RAW retained frame, sharing one home with the
    router's strata, so a NaN routing value never seeds (the imputed ``Z_tr`` could not distinguish
    it). With both sides active, a row near the middle of a narrow retained marginal may seed both
    directions, which independent marginal bands permit.
    """
    return fold.Z_tr[fold.border_bands[(feat, side)]]


def _feature_blocks(fold, route_feat, side, spec, link: LinkSpec, base_model, eps):
    """The (blocks, labels, weights) realizing ONE route's smooth, or None if it abstains
    (missing/degenerate route, too few own-border seeds, no/zero/dormant rule, or gate veto).

    Reads only ``fold.thr[(route_feat, side)]`` (frozen), ``fold.border_bands[(route_feat, side)]``
    (frozen, raw) and ``fold.Z_tr`` (retained) -> leak-safe.
    """
    threshold = _threshold_geometry(fold, route_feat, side)
    if threshold is None:
        return None
    _, tau_ood, side_sign = threshold
    # A numeric route can become constant once its outer level is removed (typically a binary
    # indicator with border=0, ood=1). Extrapolating it to 1.5, 2, ... is not a continuous tail, so
    # abstain.
    route_values = fold.Z_tr[route_feat].to_numpy(dtype=float)
    if np.unique(route_values[np.isfinite(route_values)]).size < 2:
        _emit(route_feat, side, 'constant_route')
        return None
    seeds = _feature_border_seeds(fold, route_feat, side)
    if len(seeds) < MIN_SCOPE_FIT:
        _emit(route_feat, side, 'too_few_seeds')
        return None
    if spec is None or not spec.active or spec.confidence <= 0.0:
        _emit(route_feat, side, 'missing_rule' if spec is None
              else ('direction_0' if not spec.active else 'zero_confidence'))
        return None
    beta1, beta2 = fit_smooth(fold, route_feat, side, spec, link)
    if beta1 == 0.0 and beta2 == 0.0:                       # gate vetoed => this route abstains
        return None
    if _ABLATION == 'flat':                                 # paper ablation: anchored mass, zero
        beta1, beta2 = 0.0, 0.0                             # increment, canonical injection sites
    slopes = _conditional_slopes(fold, route_feat, side)
    if slopes is None:
        return None

    # Anchor block = the SAME seeds transported to depth 0, route exactly at tau_ood^s. It is the
    # label's reference level, not a synthetic training row: the base model is read only here,
    # inside its own range, and the smooth supplies the beyond-threshold remainder.
    anchor_block = _transport(seeds, route_feat, tau_ood, slopes, 0.0, side_sign)
    anchor_raw = np.asarray(predict_lgbm(base_model, anchor_block), dtype=float)

    blocks, labels = [], []
    # s 4/4: each seed's OUTWARD distance to its own frontier, positive on either side because the
    # band lies inward of tau_ood^s. It is the only per-seed scale in the depth grid, so the
    # synthetic cloud reaches as far out below the range as it does above it.
    h = side_sign * (tau_ood - seeds[route_feat].to_numpy(dtype=float))
    for lam in GAM_DEPTH_MULTIPLIERS:
        depth = lam * h                        # seed-scaled placement in SD units
        if _ABLATION == 'no_tail_transport':   # paper ablation: canonical depth-0 anchor kept,
            block = anchor_block.copy()        # aux coordinates frozen there for every d > 0
            # s 3/4 again: this arm places the route itself, so it needs _transport's orientation.
            block[route_feat] = tau_ood + side_sign * np.asarray(depth, dtype=float)
            blocks.append(block)
        else:
            blocks.append(_transport(seeds, route_feat, tau_ood, slopes, depth, side_sign))
        # y_syn = g^-1(g(Pi(anchor)) + f_route(depth)). Unclipped: the inverse link already
        # confines the label to the open declared support, the only bound the prior licenses.
        labels.append(gam_label(anchor_raw, depth, spec, beta1, beta2, link, eps))

    weights = np.full(len(seeds) * len(GAM_DEPTH_MULTIPLIERS), GAM_W0 * spec.confidence)
    _emit(route_feat, side, 'inject', n_injected=len(seeds) * len(GAM_DEPTH_MULTIPLIERS))
    return blocks, labels, weights


def generate_synthetic_ood(fold, smooths, link: LinkSpec, base_model):
    """Generate the per-route GAM tail blocks over all routes and their labels.

    ``smooths`` is the prior's full ``{(feature, side): SmoothSpec}`` mapping. A smooth is realized
    once per ROUTE in ``fold.routes`` (the top-k axes crossed with the active sides); every other
    rule stays dormant, including the unrouted side of a routing feature, so a one-sided fold reads
    only the matching half of a two-sided prior. Returns ``(Z_syn, y_syn, w_syn)`` with raw-scale
    ``y_syn``, or empty arrays (plain LGBM) when every route abstains.

    Block order is ``fold.routes``, which the router fixes as feature-major, side-minor.
    """
    eps = _support_eps(fold, link)

    all_blocks, all_labels, all_weights = [], [], []
    for route_feat, side in fold.routes:
        spec = smooths.get((route_feat, side)) if smooths else None
        out = _feature_blocks(fold, route_feat, side, spec, link, base_model, eps)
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
