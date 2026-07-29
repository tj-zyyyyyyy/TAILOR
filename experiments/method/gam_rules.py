"""The LLM-elicited GAM prior: schema, link transforms, smooth families, JSON I/O.

Pure module (no LightGBM, no boto3, no network), imported by the offline elicitation step
(``elicit_rules.py``) and the per-fold corrector (``gam_corrector.py``). The prior is a GAM
``g(E[Y | X_route]) = beta0 + f_route(X_route)``. The link ``g`` is DERIVED from the target's
support (``LinkSpec``). A smooth rule is elicited per (feature, side) in shape language
(direction x regime, ``SmoothSpec``) and compiled deterministically to a family plus coefficient
signs; each fold realizes only its own routing pairs, and the magnitudes are fitted from the
retained train fold (``gam_generator.fit_smooth``). ``gam_label`` composes the pseudo-label
``y_syn = g^-1(g(Pi(y_seed)) + f(d))``.

Everything below ``SmoothSpec`` is SIDE-FREE, because ``d >= 0`` is the OUTWARD depth on whichever
side is served (``gam_generator`` builds it as ``u = s * (x - tau^s)``), so family, coefficient
signs and label composition read identically on both sides. ``outward_direction`` is the one place
that convention is written down.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.special import expit

from experiments.lib.config import SIDE_SIGN, SIDES_ALL as SIDES  # noqa: F401  (re-exported)

REGIMES = ('steady', 'decelerating', 'accelerating', 'turning')
SUPPORTS = ('real', 'lower', 'upper', 'interval')
# SUPPORTS and SIDES share the strings 'lower' and 'upper' but mean unrelated things: a SUPPORT is
# a class of bound on the TARGET Y, a SIDE is an end of a FEATURE's observed range (s = -1 below
# the minimum, s = +1 above the maximum). Every signature that could take both names its parameters
# distinctly, ``support=`` and ``side=``.

# Relative Pi_{S_eps} margin factor: the absolute margin is _EPS * (U - L) for interval supports,
# while one-sided supports have no definitional scale and callers pass a per-fold
# eps = _EPS * (retained train y-range), computed leak-free in gam_generator.
_EPS = 1e-3


@dataclass(frozen=True)
class SmoothSpec:
    """The LLM's SHAPE label for one (feature, side)'s smooth f: the tail's initial direction and
    how the movement evolves (its regime). ``direction = 0`` is abstention.

    The family and coefficient signs are derived here: (±, steady) -> linear; (±, decelerating) ->
    log; (±, accelerating) -> poly2 with equal signs; (±, turning) -> poly2 with opposite signs
    (+1 = peak, -1 = valley). Both fields are read in OUTWARD terms (``outward_direction``), so
    nothing here takes a ``side``."""
    direction: int = 0              # -1 | 0 | +1 — initial OUTWARD movement (turning: pre-turn)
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


def outward_direction(spec: SmoothSpec, side: str) -> int:
    """Sign of dE[Y]/du for this (feature, side), where u >= 0 is the OUTWARD depth on that side.

    The elicited ``direction`` is already the outward direction, so this is side-independent. It is
    a named function so the convention has one home for every consumer: the elicitation prompt, the
    gate in ``gam_generator.fit_smooth`` and the pipeline's route bookkeeping.

    Outward rather than dY/dX because the smooth is fitted in the oriented coordinate
    ``u = s * (x - tau^s)`` and the gate sign carries no factor of s, so the elicited sign must be
    outward too. The elicitation prompt asks the outward question on each side explicitly."""
    if side not in SIDE_SIGN:
        raise ValueError(f'unknown feature side {side!r}, expected one of {SIDES}')
    return spec.direction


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
        # 'upper' is a MIRRORED log, log(U - y), decreasing in y; ``orientation`` carries the flip.
        return {'real': 'identity', 'lower': 'log', 'upper': 'log_mirror', 'interval': 'logit'}[self.support]

    @property
    def orientation(self) -> int:
        """Sign of dg/dy: +1 for real / lower / interval, -1 for the mirrored 'upper' link.

        The LLM elicits signs in y-space but the fit reads slopes on the link scale z = g(y), so
        the fitter multiplies the elicited signs by this."""
        return -1 if self.support == 'upper' else 1


@dataclass(frozen=True)
class GAMPrior:
    dataset_key: str
    dataset_label: str
    link: LinkSpec
    smooths: dict                   # {(feature_name, side): SmoothSpec}, side in SIDES

    def smooth_for(self, feat: str, side: str) -> Optional[SmoothSpec]:
        """The rule for one (feature, side), or None when the prior carries no rule for that pair.

        A missing pair is not an error: the generator abstains on it. An unknown side IS an error,
        since a typo would otherwise read as abstention and silently disable the method."""
        if side not in SIDE_SIGN:
            raise ValueError(f'unknown feature side {side!r}, expected one of {SIDES}')
        return self.smooths.get((feat, side))

    def has_feature(self, feat: str) -> bool:
        """True when ANY side carries a rule for this feature name.

        This, not ``smooth_for``, is the prior-vs-data NAME mismatch test: a missing side is
        ordinary, but a missing name means the elicited keys and the loaded columns disagree."""
        return any(name == feat for name, _ in self.smooths)


# --------------------------------------------------------------------------------------------------
# Link transforms z = g(y): lower z = log(y-L), upper (mirrored) z = log(U-y),
# interval z = logit((y-L)/(U-L)), real identity. Each g is a strictly monotone bijection from the
# INTERIOR of the support onto R, so from_link output always lies in the open support and a
# synthetic label can never violate the declared bounds. Inputs are first projected onto the
# eps-shrunk support S_eps (Pi_{S_eps}, `project_support`).
# --------------------------------------------------------------------------------------------------

def resolve_eps(link: LinkSpec, eps=None) -> float:
    """The absolute Pi_{S_eps} margin: caller-supplied when given, else _EPS*(U-L) for interval
    supports, else 0. Production callers always pass the per-fold eps (see gam_generator)."""
    if eps is not None:
        return float(eps)
    if link.support == 'interval':
        return _EPS * (link.upper - link.lower)
    return 0.0


def support_margin(link: LinkSpec, y_range: float):
    """The one-sided Pi_{S_eps} margin = _EPS * y_range, floored at the float tiny.

    None for real/interval, whose margin is definitional. Callers pass the retained train y-range;
    the _EPS factor and the per-support policy stay here so the margin policy has one home."""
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
# JSON I/O + validation (on-disk keys: dataset_key / dataset_label / target / feature_rules)
#
# ``feature_rules`` nests one rule per side: {"<feat>": {"lower": {...}, "upper": {...}}}.
# --------------------------------------------------------------------------------------------------

def _split_sides(name: str, fr: dict) -> dict:
    """{side: rule_dict} from one ``feature_rules`` value, in canonical side order."""
    sided = {s: fr[s] for s in SIDES if isinstance(fr.get(s), dict)}
    leftover = sorted(set(fr) - set(SIDES))
    if not sided or leftover:
        raise ValueError(f'feature {name!r}: expected per-side rule(s) keyed by {list(SIDES)}, '
                         f'got {sorted(fr)}')
    return sided


def iter_rule_dicts(doc: dict):
    """Yield ``(feat, side, rule_dict)`` over a RAW prior document.

    For callers working on the parsed JSON rather than the dataclasses. The yielded dict is the
    document's own object, so an in-place edit lands in ``doc``.
    """
    for name, fr in (doc.get('feature_rules', {}) or {}).items():
        for side, rule in _split_sides(name, fr).items():
            yield name, side, rule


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
    for name, side, rule in iter_rule_dicts(d):
        regime = rule.get('regime')
        if regime not in REGIMES:
            raise ValueError(f"feature {name!r} side {side!r}: regime {regime!r} not in {REGIMES}")
        # An explicit JSON null means the same as a missing key (dict.get's default only covers
        # missing keys): null direction = abstention, null confidence = 0.
        raw_dir = rule.get('direction')
        direction = 0 if raw_dir is None else int(raw_dir)
        if direction not in (-1, 0, 1):
            raise ValueError(f"feature {name!r} side {side!r}: direction {direction} "
                             "not in {-1, 0, 1}")
        raw_conf = rule.get('confidence')
        smooths[(name, side)] = SmoothSpec(
            direction=direction, regime=regime,
            confidence=0.0 if raw_conf is None else float(raw_conf),
            rationale=rule.get('rationale', '') or '',
        )
    return GAMPrior(
        dataset_key=d['dataset_key'], dataset_label=d.get('dataset_label', d['dataset_key']),
        link=link, smooths=smooths,
    )


def _rules_doc(smooths: dict) -> dict:
    """{(feat, side): SmoothSpec} -> the on-disk ``feature_rules`` mapping, inverse of
    ``_split_sides``. Emitted key order is irrelevant because ``to_json`` sorts."""
    by_feature = {}
    for (name, side), spec in smooths.items():
        by_feature.setdefault(name, {})[side] = asdict(spec)
    return by_feature


def to_json(prior: GAMPrior, path: str) -> None:
    d = {
        'dataset_key': prior.dataset_key, 'dataset_label': prior.dataset_label,
        'target': asdict(prior.link),
        'feature_rules': _rules_doc(prior.smooths),
    }
    with open(path, 'w') as fh:
        json.dump(d, fh, indent=2, sort_keys=True)


def from_json(path: str) -> GAMPrior:
    with open(path) as fh:
        return from_dict(json.load(fh))


def iter_rule_docs(dirpath):
    """Yield the RAW prior documents in ``dirpath``, filename-sorted."""
    for path in sorted(Path(dirpath).glob('*.json')):
        yield json.loads(path.read_text())


def load_rules_dir(dirpath: str) -> dict:
    """{dataset_key: GAMPrior} for every ``*.json`` in ``dirpath`` (used by run_benchmark).

    Re-raises with the offending FILENAME attached, so a malformed prior is identifiable."""
    out = {}
    for p in sorted(Path(dirpath).glob('*.json')):
        try:
            prior = from_json(str(p))
        except Exception as exc:
            raise ValueError(f'{p.name}: {exc}') from exc
        out[prior.dataset_key] = prior
    return out
