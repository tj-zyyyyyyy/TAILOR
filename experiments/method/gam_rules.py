"""The LLM-elicited GAM prior: schema, link transforms, smooth families, JSON I/O.

Pure module (no LightGBM, no boto3, no network), imported by the offline elicitation step
(``elicit_rules.py``) and the per-fold corrector (``gam_corrector.py``). The prior is a GAM
``g(E[Y | X_route]) = beta0 + f_route(X_route)``: the link ``g`` is DERIVED from the
target's support (``LinkSpec``); a smooth rule is elicited from the LLM for EVERY feature in SHAPE
language (direction x regime, ``SmoothSpec``) and compiled deterministically to a family +
coefficient signs (derived properties), but each fold REALIZES only its routing feature's rule;
the coefficient magnitudes are fitted from the retained train fold (``gam_generator.fit_smooth``).
``gam_label`` composes them into a pseudo-label: ``y_syn = g^-1(g(Pi(y_seed)) + f(d))``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.special import expit

REGIMES = ('steady', 'decelerating', 'accelerating', 'turning')
SUPPORTS = ('real', 'lower', 'upper', 'interval')
# Relative Pi_{S_eps} margin factor. Interval supports have a definitional scale, so their
# absolute margin is _EPS * (U - L) and needs no caller input. One-sided supports have no
# definitional scale: production callers pass an explicit per-fold eps = _EPS * (retained
# train y-range), computed leak-free in gam_generator.
_EPS = 1e-3


@dataclass(frozen=True)
class SmoothSpec:
    """The LLM's SHAPE label for one feature's smooth f: the tail's initial direction and how the
    movement evolves (its regime) — phenomenon language, never a coefficient or a magnitude.
    ``direction = 0`` = abstention. The family and coefficient signs are DERIVED (the compile
    bijection lives here): (±, steady) -> linear; (±, decelerating) -> log; (±, accelerating) ->
    poly2 with equal signs; (±, turning) -> poly2 with opposite signs (+1 = peak, -1 = valley)."""
    direction: int = 0              # -1 | 0 | +1 — initial movement (turning: the pre-turn direction)
    regime: str = 'steady'          # one of REGIMES
    confidence: float = 0.0         # [0, 1]
    rationale: str = ''

    @property
    def active(self) -> bool:
        return self.direction != 0

    @property
    def family(self) -> str:
        return {'steady': 'linear', 'decelerating': 'log',
                'accelerating': 'poly2', 'turning': 'poly2'}[self.regime]

    @property
    def sign_beta1(self) -> int:
        return self.direction

    @property
    def sign_beta2(self) -> int:
        if self.regime == 'accelerating':
            return self.direction
        if self.regime == 'turning':
            return -self.direction
        return 0


@dataclass(frozen=True)
class LinkSpec:
    """The target's support, from the definition of Y (metadata, never data). The link ``g`` is
    derived, not elicited: interval -> logit, one-sided -> log (mirrored for upper), real -> identity."""
    support: str = 'real'           # one of SUPPORTS
    lower: Optional[float] = None   # L (supports 'lower' / 'interval')
    upper: Optional[float] = None   # U (supports 'upper' / 'interval')
    rationale: str = ''

    @property
    def g(self) -> str:
        # 'upper' is a MIRRORED log (log1p(U - y)): decreasing in y. Naming it distinctly from the
        # plain 'lower' log keeps the label honest and flags the sign flip that ``orientation`` applies.
        return {'real': 'identity', 'lower': 'log', 'upper': 'log_mirror', 'interval': 'logit'}[self.support]

    @property
    def orientation(self) -> int:
        """Sign of dg/dy: +1 where the link increases in y (real / lower / interval), -1 for the
        mirrored 'upper' link (decreasing in y). The LLM elicits coefficient signs in y-space; the
        fit reads slopes on the link scale z=g(y), so the fitter multiplies the elicited signs by
        this to gate on the correct z-scale direction (else an upper-support prior gates backwards)."""
        return -1 if self.support == 'upper' else 1


@dataclass(frozen=True)
class GAMPrior:
    dataset_key: str
    dataset_label: str
    link: LinkSpec
    smooths: dict                   # {feature_name: SmoothSpec}
    meta: dict = field(default_factory=dict)

    def smooth_for(self, feat: str) -> Optional[SmoothSpec]:
        return self.smooths.get(feat)


# --------------------------------------------------------------------------------------------------
# Link transforms z = g(y) — the exact links: lower z=log(y-L), upper (mirrored)
# z=log(U-y), interval z=logit((y-L)/(U-L)), real identity. Each g is a strictly monotone bijection
# from the INTERIOR of the support onto R, so from_link output always lies in the open support and
# a synthetic label can never violate the declared bounds. Inputs to g are first projected onto the
# eps-shrunk support S_eps (Pi_{S_eps}, `project_support`) — the projection only fires on boundary
# or out-of-support values. The mirrored 'upper' case flips monotonicity (larger z => smaller y);
# the LLM's y-space signs are re-oriented by LinkSpec.orientation before gating
# (gam_generator.fit_smooth).
# --------------------------------------------------------------------------------------------------

def resolve_eps(link: LinkSpec, eps=None) -> float:
    """The absolute Pi_{S_eps} margin: caller-supplied when given; else the definitional
    _EPS*(U-L) for interval supports; else 0 (one-sided boundary projection only — production
    callers always pass the per-fold eps, see gam_generator)."""
    if eps is not None:
        return float(eps)
    if link.support == 'interval':
        return _EPS * (link.upper - link.lower)
    return 0.0


def support_margin(link: LinkSpec, y_range: float):
    """The one-sided Pi_{S_eps} margin from a data range = _EPS * y_range (floored at the float
    tiny). None for real/interval, whose margin is definitional (0 / _EPS*(U-L)) and needs no data
    range. Callers with fold data pass the retained train y-range; keeping the _EPS factor and the
    per-support policy here means the margin policy lives in one module (gam_generator supplies only
    the raw range, never the formula)."""
    if link.support in ('lower', 'upper'):
        return max(_EPS * y_range, np.finfo(float).tiny)
    return None


def project_support(y, link: LinkSpec, eps=None) -> np.ndarray:
    """Pi_{S_eps}(y): nearest point of the eps-shrunk support."""
    y = np.asarray(y, dtype=float)
    if link.support == 'real':
        return y.copy()
    e = resolve_eps(link, eps)
    if link.support == 'lower':
        return np.maximum(y, link.lower + e)
    if link.support == 'upper':
        return np.minimum(y, link.upper - e)
    return np.clip(y, link.lower + e, link.upper - e)


def to_link(y, link: LinkSpec, eps=None) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if link.support == 'real':
        return y.copy()
    y = project_support(y, link, eps)
    if link.support == 'lower':
        return np.log(y - link.lower)
    if link.support == 'upper':
        return np.log(link.upper - y)
    u = (y - link.lower) / (link.upper - link.lower)
    return np.log(u / (1.0 - u))


def from_link(z, link: LinkSpec) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    if link.support == 'real':
        return z.copy()
    if link.support == 'lower':
        return link.lower + np.exp(z)
    if link.support == 'upper':
        return link.upper - np.exp(z)
    return link.lower + (link.upper - link.lower) * expit(z)


def g_prime(mu, link: LinkSpec, eps=None) -> np.ndarray:
    """dg/dmu at Pi_{S_eps}(mu) — the chain-rule factor for raw-y derivatives."""
    mu = np.asarray(mu, dtype=float)
    if link.support == 'real':
        return np.ones_like(mu)
    mu = project_support(mu, link, eps)
    if link.support == 'lower':
        return 1.0 / (mu - link.lower)
    if link.support == 'upper':
        return -1.0 / (link.upper - mu)
    return 1.0 / (mu - link.lower) + 1.0 / (link.upper - mu)


def g_double_prime(mu, link: LinkSpec, eps=None) -> np.ndarray:
    """d^2g/dmu^2 at Pi_{S_eps}(mu)."""
    mu = np.asarray(mu, dtype=float)
    if link.support == 'real':
        return np.zeros_like(mu)
    mu = project_support(mu, link, eps)
    if link.support == 'lower':
        return -1.0 / (mu - link.lower) ** 2
    if link.support == 'upper':
        return -1.0 / (link.upper - mu) ** 2
    return -1.0 / (mu - link.lower) ** 2 + 1.0 / (link.upper - mu) ** 2


# --------------------------------------------------------------------------------------------------
# Smooth families f(d) on the link scale, d >= 0 the displacement beyond the ood frontier
# --------------------------------------------------------------------------------------------------

def gam_smooth(d, family: str, beta1: float, beta2: float) -> np.ndarray:
    d = np.asarray(d, dtype=float)
    if family == 'linear':
        return beta1 * d
    if family == 'log':
        return beta1 * np.log1p(d)
    return beta2 * d ** 2 + beta1 * d                                     # poly2


def gam_label(y_seed, d, spec: SmoothSpec, beta1: float, beta2: float, link: LinkSpec,
              eps=None) -> np.ndarray:
    """Pseudo-label y_syn = g^-1(g(Pi(y_seed)) + f(d)) for seeds displaced by d beyond the frontier."""
    return from_link(to_link(y_seed, link, eps) + gam_smooth(d, spec.family, beta1, beta2), link)


# --------------------------------------------------------------------------------------------------
# JSON I/O + validation (on-disk keys: target / feature_rules / meta)
# --------------------------------------------------------------------------------------------------

def from_dict(d: dict) -> GAMPrior:
    t = d.get('target', {}) or {}
    support = t.get('support', 'real')
    if support not in SUPPORTS:
        raise ValueError(f"target support {support!r} not in {SUPPORTS}")
    lower = t.get('lower')
    upper = t.get('upper')
    if support in ('lower', 'interval') and lower is None:
        raise ValueError(f"support {support!r} requires a finite lower bound")
    if support in ('upper', 'interval') and upper is None:
        raise ValueError(f"support {support!r} requires a finite upper bound")
    if support == 'interval' and float(lower) >= float(upper):
        raise ValueError(f"interval support requires lower < upper, got [{lower}, {upper}]")
    link = LinkSpec(
        support=support,
        lower=None if lower is None else float(lower),
        upper=None if upper is None else float(upper),
        rationale=t.get('rationale', ''),
    )
    smooths = {}
    for name, fr in (d.get('feature_rules', {}) or {}).items():
        regime = fr.get('regime')
        if regime not in REGIMES:
            raise ValueError(f"feature {name!r}: regime {regime!r} not in {REGIMES}")
        # An explicit JSON null means the same as a missing key (dict.get's default only covers
        # missing keys): null direction = abstention, null confidence = 0.
        raw_dir = fr.get('direction')
        direction = 0 if raw_dir is None else int(raw_dir)
        if direction not in (-1, 0, 1):
            raise ValueError(f"feature {name!r}: direction {direction} not in {{-1, 0, 1}}")
        raw_conf = fr.get('confidence')
        smooths[name] = SmoothSpec(
            direction=direction, regime=regime,
            confidence=0.0 if raw_conf is None else float(raw_conf),
            rationale=fr.get('rationale', '') or '',
        )
    return GAMPrior(
        dataset_key=d['dataset_key'], dataset_label=d.get('dataset_label', d['dataset_key']),
        link=link, smooths=smooths, meta=dict(d.get('meta', {}) or {}),
    )


def to_json(prior: GAMPrior, path: str) -> None:
    d = {
        'dataset_key': prior.dataset_key, 'dataset_label': prior.dataset_label,
        'target': asdict(prior.link),
        'feature_rules': {name: asdict(s) for name, s in prior.smooths.items()},
        'meta': prior.meta,
    }
    with open(path, 'w') as fh:
        json.dump(d, fh, indent=2, sort_keys=True)


def from_json(path: str) -> GAMPrior:
    with open(path) as fh:
        return from_dict(json.load(fh))


def load_rules_dir(dirpath: str) -> dict:
    """{dataset_key: GAMPrior} for every ``*.json`` in ``dirpath`` (used by run_benchmark).

    Fails fast with the offending FILENAME on a malformed prior (better than an anonymous
    validation error surfacing mid-batch)."""
    out = {}
    for p in sorted(Path(dirpath).glob('*.json')):
        try:
            prior = from_json(str(p))
        except Exception as exc:
            raise ValueError(f'{p.name}: {exc}') from exc
        out[prior.dataset_key] = prior
    return out
