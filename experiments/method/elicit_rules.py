"""Offline GAM-prior elicitation (dataset card -> Claude -> prior JSON).

This is METHOD-side elicitation — the shape/support prior consumed by the ``gam`` row. (The
PREPROCESSING-side LLM step, Kaggle column-type calibration, lives in
``experiments.lib.col_types`` and must run first for Kaggle keys.)

Two card sources (same prompt, built by each catalog backend's ``card_meta``): UCI keys get
schema + prose (column names + raw UCI variable descriptions + abstract); Kaggle keys
(--catalog kaggle) get column names + target + title. Neither carries any data value. One prior is
reused on every fold, so a per-feature summary statistic would necessarily be computed over rows
that are held out on some fold; the prior therefore rests on metadata alone and the tail shape is a
statement about the phenomenon, not about the observed range.

Run ONCE per dataset, before any pipeline run; the saved JSON is then consumed by run_benchmark/run_xy
with NO LLM call inside the CV loop (reproducible, fold-blind, leak-safe). The LLM sees schema +
prose only — never any data value, the target's values, the OOD split, or feature importance.
The model is **Claude on AWS Bedrock** (``lib.llm.bedrock_chat``):
credentials + model id come from the repo-root ``.env`` (AWS_REGION / AWS_ACCESS_KEY_ID /
AWS_SECRET_ACCESS_KEY / MODEL_ID); ``boto3`` is imported lazily so importing this module (e.g. for
``build_prompt``) never requires it.

    python -m experiments.method.elicit_rules --datasets concrete,abalone   # GAM rules (UCI)
    python -m experiments.method.elicit_rules --catalog kaggle              # GAM rules (Kaggle)
"""

from __future__ import annotations

import argparse
import datetime
import os
import warnings
from pathlib import Path

from experiments.lib.data import CATALOGS, card_meta
from experiments.lib.llm import bedrock_chat, load_dotenv, parse_json
from experiments.method.config import GAM_MODEL, GAM_PROMPT_VERSION, RULES_DIRS
from experiments.method.gam_rules import from_dict, to_json

DEFAULT_OUT = RULES_DIRS


def build_prompt(card: dict) -> tuple[str, str]:
    system = (
        "You are a domain expert in tabular regression. You will receive a dataset's description, its "
        "regression target, and its feature columns (with any available descriptions and units). Using "
        "general domain knowledge only, judge (1) the target's support from its DEFINITION, and (2) for "
        "EACH feature, how the target is expected to move as that feature increases BEYOND the range a "
        "sample would typically cover (extrapolation). You have seen NO data: no rows, no summary "
        "statistics, no target values, no train/test split, no feature importances. Reason from what the "
        "quantities mean. Respond with STRICT JSON only — no prose, no code fences."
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
        '    "<feature_name>": {"direction": -1|0|1, '
        '"regime": "steady|decelerating|accelerating|turning", '
        '"confidence": <0..1>, "rationale": "<short>"}\n'
        '  }\n'
        '}\n'
        "TARGET SUPPORT: declare a bound ONLY if it is (a) fixed exactly by the definition of the target "
        "(a count >= 0, a probability/share in [0,1], a percentage, a physically non-negative amount, a "
        "bounded rating scale) AND (b) an operative limit of the measured scale — an end the phenomenon "
        "can actually attain or approach in its own regime. Do NOT declare bounds from typical/practical "
        "ranges (a sample statistic is not a support) or from remote physical constants: temperature has "
        "absolute zero by definition, but it is not an operative end of any weather/process scale, so "
        "temperature is 'real'. support: 'interval' needs both bounds; 'lower'/'upper' one bound; 'real' none.\n"
        "FEATURE RULES: describe the SHAPE of the target's tail as the feature grows past the range a "
        "training sample would cover. direction is the tail's initial movement (+1 up, -1 down; for a turning tail, the "
        "pre-turn movement); direction=0 is an explicit abstention (no prior injected). regime is how "
        "that movement evolves: 'steady' = keeps changing at a roughly steady rate; 'decelerating' = "
        "keeps moving the same way but ever more slowly, levelling off; 'accelerating' = keeps moving "
        "the same way, ever faster; 'turning' = moves then reverses BEYOND the range — rise-then-fall "
        "(direction +1) or fall-then-rise (direction -1). Never state a magnitude. Give a rule for EVERY "
        "feature listed above. Be conservative; prefer abstention over guessing.\n"
        "KEYS: each feature_rules key MUST be the exact feature name as written after '- ' and BEFORE any "
        "'[description]' or '(units: ...)' — never fold a description or units into the key."
    )
    return system, user


def _match_rule_keys(rules: dict, feature_names) -> dict:
    """Snap each elicited feature_rules key onto the exact feature name (units/stats can leak in).

    The prompt renders '- <name> (units: X) | <stats>', and the model sometimes copies the annotated
    string as the key. Longest-name-first prefix matching restores the real column name so the routing
    lookup (``smooth_for``) finds the rule instead of silently abstaining."""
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


def elicit(card: dict, model: str = None, prompt_version: str = GAM_PROMPT_VERSION):
    """Call Claude on AWS Bedrock once and return a validated GAMPrior.

    Loads the repo-root .env for AWS creds + MODEL_ID, then makes one `converse` call (boto3 lazy-
    imported, so importing this module never requires it). ``model`` overrides MODEL_ID when given;
    temperature 0 for reproducible elicitation.
    """
    load_dotenv()
    if model:
        os.environ['MODEL_ID'] = model
    system, user = build_prompt(card)
    model_id, text = bedrock_chat(system, user, default_model=GAM_MODEL, temperature=0.0)
    data = parse_json(text)
    data['feature_rules'] = _match_rule_keys(data.get('feature_rules', {}),
                                             [f['name'] for f in card['features']])
    data['dataset_key'] = card['dataset_key']
    data['dataset_label'] = card['label']
    data.setdefault('meta', {})
    data['meta'].update({
        'model': model_id, 'provider': 'aws_bedrock', 'prompt_version': prompt_version,
        'elicited_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        'saw_target_values': False, 'blind_to_split': True,
        'source': card.get('source', 'uci_metadata'),
    })
    return from_dict(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', type=str, default=None, help='comma-separated keys (default: all)')
    ap.add_argument('--catalog', choices=('uci', 'kaggle'), default='uci',
                    help='dataset suite; kaggle = names-only cards -> results/kaggle_rules')
    ap.add_argument('--out', type=Path, default=None,
                    help='output dir (default: results/[uci|kaggle]_rules per --catalog)')
    ap.add_argument('--model', type=str, default=None, help='override MODEL_ID from .env (Bedrock model id)')
    ap.add_argument('--prompt-version', type=str, default=None,
                    help=f'default: {GAM_PROMPT_VERSION} (uci) / {GAM_PROMPT_VERSION}-names-only (kaggle)')
    args = ap.parse_args()
    if args.out is None:
        args.out = DEFAULT_OUT[args.catalog]
    if args.prompt_version is None:
        args.prompt_version = GAM_PROMPT_VERSION if args.catalog == 'uci' \
            else f'{GAM_PROMPT_VERSION}-names-only'
    keys = args.datasets.split(',') if args.datasets else list(CATALOGS[args.catalog])

    args.out.mkdir(parents=True, exist_ok=True)
    for key in keys:
        try:
            card = card_meta(key)
            prior = elicit(card, args.model, args.prompt_version)
            to_json(prior, str(args.out / f'{key}.json'))
            n = len(prior.smooths)
            print(f'  ok   {key}: {n} feature rules -> {args.out / f"{key}.json"}', flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f'  skip {key}: {type(exc).__name__}: {exc}', flush=True)


if __name__ == '__main__':
    main()
