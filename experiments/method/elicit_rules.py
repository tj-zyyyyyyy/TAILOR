"""Offline GAM-prior elicitation (dataset card -> Claude -> prior JSON).

This is METHOD-side elicitation, the shape/support prior consumed by the ``gam`` row. The
PREPROCESSING-side LLM step, Kaggle column-type calibration, lives in ``experiments.lib.col_types``
and must run first for Kaggle keys.

Two card sources feed the same prompt, built by each catalog backend's ``card_meta``: UCI keys get
schema + prose (column names + raw UCI variable descriptions + abstract), Kaggle keys
(--catalog kaggle) get column names + target + title. Neither carries any data value. One prior is
reused on every fold, so any per-feature summary statistic would be computed over rows that some
fold holds out; the prior rests on metadata alone, and the tail shape it states is about the
phenomenon rather than about the observed range.

One rule is asked per (feature, SIDE): a feature's range has a low end and a high end, and the tail
beyond one says nothing about the tail beyond the other. Both are asked in the OUTWARD sense, as the
feature travels away from the range on the side in question, which is the convention the whole
method is written in (``gam_rules.outward_direction``).

Run ONCE per dataset, before any pipeline run; the saved JSON is then consumed by
run_benchmark/run_xy with NO LLM call inside the CV loop, so the prior is reproducible, fold-blind
and leak-safe. The LLM sees schema + prose only, never a data value, the target's values, the OOD
split, or feature importance. The model is Claude on AWS Bedrock (``lib.llm.bedrock_chat``);
credentials + model id come from the repo-root ``.env`` (AWS_REGION / AWS_ACCESS_KEY_ID /
AWS_SECRET_ACCESS_KEY / MODEL_ID), and ``boto3`` is imported lazily so importing this module (e.g.
for ``build_prompt``) never requires it.

    python -m experiments.method.elicit_rules --datasets concrete,abalone   # GAM rules (UCI)
    python -m experiments.method.elicit_rules --catalog kaggle              # GAM rules (Kaggle)
"""

from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path

from experiments.lib.data import CATALOGS, card_meta
from experiments.lib.llm import bedrock_chat, load_dotenv, parse_json
from experiments.method.config import GAM_MODEL, RULES_DIRS
from experiments.method.gam_rules import from_dict, to_json

DEFAULT_OUT = RULES_DIRS


def build_prompt(card: dict) -> tuple[str, str]:
    system = (
        "You are a domain expert in tabular regression. You will receive a dataset's description, its "
        "regression target, and its feature columns (with any available descriptions and units). Using "
        "general domain knowledge only, judge (1) the target's support from its DEFINITION, and (2) for "
        "EACH feature, and separately for EACH of the two ends of that feature's range, how the target "
        "is expected to move as the feature travels BEYOND that end (extrapolation). You have seen NO "
        "data: no rows, no summary statistics, no target values, no train/test split, no feature "
        "importances. Reason from what the quantities mean. Respond with STRICT JSON only — no prose, "
        "no code fences."
    )
    feat_lines = "\n".join(
        "  - " + f['name']
        + (f" [{f['raw_description']}]" if f.get('raw_description') else "")
        + (f" (units: {f['units']})" if f.get('units') else "")
        for f in card['features']
    )
    t = card['target']
    user = (
        f"Dataset: {card['label']}\n"
        f"Abstract: {card.get('abstract', '')[:1500]}\n"
        f"Target: {t['name']}" + (f" — {t['description']}" if t.get('description') else "")
        + (f" (units: {t['units']})" if t.get('units') else "") + "\n"
        f"Features:\n{feat_lines}\n\n"
        "Return JSON with this exact shape:\n"
        '{\n'
        '  "target": {"support": "real|lower|upper|interval", "lower": <number|null>, '
        '"upper": <number|null>, "rationale": "<short>"},\n'
        '  "feature_rules": {\n'
        '    "<feature_name>": {\n'
        '      "lower": {"direction": -1|0|1, '
        '"regime": "steady|decelerating|accelerating|turning", '
        '"confidence": <0..1>, "rationale": "<short>"},\n'
        '      "upper": {"direction": -1|0|1, '
        '"regime": "steady|decelerating|accelerating|turning", '
        '"confidence": <0..1>, "rationale": "<short>"}\n'
        '    }\n'
        '  }\n'
        '}\n'
        "Note that \"lower\" and \"upper\" appear twice with UNRELATED meanings: inside \"target\" they "
        "name a numeric BOUND on the target, while inside a feature's rules they name an END of that "
        "FEATURE's range.\n"
        "TARGET SUPPORT: declare a bound ONLY if it is (a) fixed exactly by the definition of the target "
        "(a count >= 0, a probability/share in [0,1], a percentage, a physically non-negative amount, a "
        "bounded rating scale) AND (b) an operative limit of the measured scale — an end the phenomenon "
        "can actually attain or approach in its own regime. Do NOT declare bounds from typical/practical "
        "ranges (a sample statistic is not a support) or from remote physical constants: temperature has "
        "absolute zero by definition, but it is not an operative end of any weather/process scale, so "
        "temperature is 'real'. support: 'interval' needs both bounds; 'lower'/'upper' one bound; 'real' none.\n"
        "FEATURE RULES: every feature's range has TWO ends and you answer for both, independently. "
        "\"upper\" is the HIGH end: describe the SHAPE of the target's tail as that feature grows past "
        "the largest value a training sample would cover. \"lower\" is the LOW end: describe the tail as "
        "that feature falls below the smallest such value. BOTH answers are stated in the same OUTWARD "
        "sense, that is, as the feature moves FURTHER AWAY from the observed range on the side being "
        "asked about. So direction=+1 means the target RISES as the feature increases past the high end "
        "(under \"upper\") and RISES as the feature decreases past the low end (under \"lower\"); "
        "direction=-1 means it falls in that same outward sense. For a turning tail, direction is the "
        "pre-turn movement. direction=0 is an explicit abstention for that ONE side (no prior injected "
        "there), and leaves the other side untouched. regime is how the movement evolves as the feature "
        "keeps travelling outward: 'steady' = keeps changing at a roughly steady rate; 'decelerating' = "
        "keeps moving the same way but ever more slowly, levelling off; 'accelerating' = keeps moving "
        "the same way, ever faster; 'turning' = moves then reverses further out — rise-then-fall "
        "(direction +1) or fall-then-rise (direction -1). Never state a magnitude. Give BOTH sides for "
        "EVERY feature listed above. The two sides are separate judgements: they need not "
        "agree in direction, in regime, or in confidence, and one side may abstain while the other does "
        "not. Be conservative; on each side independently, prefer abstention over guessing.\n"
        "KEYS: each feature_rules key MUST be the exact feature name as written after '- ' and BEFORE any "
        "'[description]' or '(units: ...)' — never fold a description or units into the key. The only "
        "keys nested under a feature name are \"lower\" and \"upper\"."
    )
    return system, user


def _match_rule_keys(rules: dict, feature_names) -> dict:
    """Snap each elicited feature_rules key onto the exact feature name (units/stats can leak in).

    The prompt renders '- <name> (units: X) | <stats>', and the model sometimes copies the annotated
    string as the key. Longest-name-first prefix matching restores the real column name so the routing
    lookup (``smooth_for``) finds the rule instead of silently abstaining.

    Only the TOP-LEVEL feature keys are snapped. The per-side keys sit one level down, inside each
    value, and this function never inspects them, so they pass through untouched."""
    names = sorted(feature_names, key=len, reverse=True)
    fixed = {}
    for k, v in rules.items():
        if k in feature_names:
            fixed[k] = v
            continue
        match = next((n for n in names if k == n or k.startswith(n + ' ')), None)
        if match is None:
            warnings.warn(f'elicited feature_rules key {k!r} matches no feature name — '
                          'the rule will never be looked up (check the card/prompt)')
        fixed[match or k] = v
    return fixed


_ABSTAIN = 'no clear direction'
_MOVEMENT = {'rises': 1, 'falls': -1, _ABSTAIN: 0}
# The outward travel each side's mandated sentence has to describe. The sentence and the movement
# ending are two independent expressions of one sign, so a reply whose prose and ending disagree is
# rejected below. Abstention is one of the three endings rather than an option beside them, since a
# template spelling out only the two directions pulls the answer towards naming one.
_OUTWARD_PHRASE = {'lower': 'decreases below', 'upper': 'increases beyond'}


def _sided_rule_to_direction(name: str, side: str, rule: dict) -> dict:
    """One worded per-side reply -> the stored rule schema, rejecting a self-inconsistent one.

    The model answers a verb ('rises' / 'falls') plus the outward sentence it belongs to, never a
    signed integer: on the lower side outward travel is the feature DECREASING, so a bare sign there
    is ambiguous. The sentence is prepended to the rationale, so the stored rule carries the claim
    itself rather than only its sign.
    """
    movement = str(rule.get('movement') or '').strip().lower().replace('_', ' ')
    if movement not in _MOVEMENT:
        raise ValueError(f'feature {name!r} side {side!r}: movement {rule.get("movement")!r} not in '
                         f'{sorted(_MOVEMENT)}')
    stmt = str(rule.get('outward_statement') or '').strip()
    out = {'regime': rule.get('regime'), 'confidence': rule.get('confidence'),
           'direction': _MOVEMENT[movement]}
    low = stmt.lower()
    if _OUTWARD_PHRASE[side] not in low:
        raise ValueError(f'feature {name!r} side {side!r}: outward_statement does not describe the '
                         f'{side} side ({_OUTWARD_PHRASE[side]!r} missing): {stmt[:120]!r}')
    endings = [w for w in ('rises', 'falls', _ABSTAIN) if w in low]
    # Exactly one ending: a rationale-style sentence carrying two ("rises then falls") is not the
    # template, so it is rejected rather than read as its first or last verb.
    if len(endings) != 1:
        raise ValueError(f'feature {name!r} side {side!r}: outward_statement must end in exactly one of '
                         f'{sorted(_MOVEMENT)}, found {endings}: {stmt[:120]!r}')
    if endings[0] != movement:
        raise ValueError(f'feature {name!r} side {side!r}: movement {movement!r} contradicts its own '
                         f'outward_statement ({endings[0]!r}): {stmt[:160]!r}')
    rationale = (rule.get('rationale') or '').strip()
    out['rationale'] = f'{stmt} {rationale}'.strip() if rationale else stmt
    return out


def worded_rules_to_stored_schema(rules: dict) -> dict:
    """The worded ``feature_rules`` reply -> the stored per-side schema (direction/regime/etc)."""
    out = {}
    for name, per_side in rules.items():
        if not isinstance(per_side, dict):
            raise ValueError(f'feature {name!r}: expected per-side rules, got {type(per_side).__name__}')
        out[name] = {side: _sided_rule_to_direction(name, side, rule)
                     for side, rule in per_side.items() if isinstance(rule, dict)}
    return out


def elicit(card: dict, model: str = None):
    """Call Claude on AWS Bedrock once and return a validated GAMPrior.

    Loads the repo-root .env for AWS creds + MODEL_ID, then makes one `converse` call (boto3 lazy-
    imported, so importing this module never requires it). ``model`` overrides MODEL_ID when given;
    temperature 0 for reproducible elicitation.
    """
    load_dotenv()
    if model:
        os.environ['MODEL_ID'] = model
    system, user = build_prompt(card)
    _, text = bedrock_chat(system, user, default_model=GAM_MODEL, temperature=0.0)
    data = parse_json(text)
    data['feature_rules'] = _match_rule_keys(data.get('feature_rules', {}),
                                             [f['name'] for f in card['features']])
    data['dataset_key'] = card['dataset_key']
    data['dataset_label'] = card['label']
    return from_dict(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', type=str, default=None, help='comma-separated keys (default: all)')
    ap.add_argument('--catalog', choices=('uci', 'kaggle'), default='uci',
                    help='dataset suite; kaggle = names-only cards -> results/kaggle_rules')
    ap.add_argument('--out', type=Path, default=None,
                    help='output dir (default: results/[uci|kaggle]_rules per --catalog)')
    ap.add_argument('--model', type=str, default=None, help='override MODEL_ID from .env (Bedrock model id)')
    args = ap.parse_args()
    if args.out is None:
        args.out = DEFAULT_OUT[args.catalog]
    keys = args.datasets.split(',') if args.datasets else list(CATALOGS[args.catalog])

    args.out.mkdir(parents=True, exist_ok=True)
    for key in keys:
        try:
            card = card_meta(key)
            prior = elicit(card, args.model)
            to_json(prior, str(args.out / f'{key}.json'))
            n_rules = len(prior.smooths)
            n_feats = len({name for name, _ in prior.smooths})
            print(f'  ok   {key}: {n_rules} rules over {n_feats} features '
                  f'-> {args.out / f"{key}.json"}', flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f'  skip {key}: {type(exc).__name__}: {exc}', flush=True)


if __name__ == '__main__':
    main()
