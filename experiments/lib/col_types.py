"""PREPROCESSING: offline LLM column-type calibration for the Kaggle suite.

The LLM classifies each numeric Kaggle column into UCI's taxonomy (Continuous/Integer/Categorical/
Binary) from its name + describe-stats, saved to ``results/kaggle_col_types/{key}.json``. This is
the Kaggle analogue of UCI's provider ``variables[type]``. Every legitimate type enters model
fitting, while only Continuous fields are eligible for routing and extrapolation geometry. It is
data preprocessing, not part of the GAM-prior method.

Run once per dataset before a Kaggle pipeline run. UCI keys are never calibrated here because
their types come from the provider.

    python -m experiments.lib.col_types                        # all 34 Kaggle keys
    python -m experiments.lib.col_types --datasets kc_house
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path

from experiments.lib.config import LLM_MODEL
from experiments.lib.data import (
    COL_TYPES_DIR,
    KAGGLE_DATASETS,
    feature_roles,
    load_kaggle_dataset,
)
from experiments.lib.data.common import feature_stats
from experiments.lib.llm import bedrock_chat, fmt_stats, load_dotenv, parse_json

TYPE_LABELS = ('Continuous', 'Integer', 'Categorical', 'Binary')
TYPE_PROMPT_VERSION = 'v3-types'    # version-pinned prompt (the '-types' twin of GAM_PROMPT_VERSION v3)


def fetch_type_card(key: str) -> dict:
    """Unfiltered numeric Kaggle columns + stats for LLM classification (Kaggle only).

    UCI keys already carry provider ``variables[type]``, so they are never calibrated here. The card
    uses the unfiltered loader, then omits EDA-owned categorical/boolean fields. Names are the
    sanitized names the loader returns."""
    if key not in KAGGLE_DATASETS:
        raise ValueError(f'type calibration is Kaggle-only; {key!r} is not a Kaggle key')
    X, _ = load_kaggle_dataset(key, apply_type_filter=False)
    # Deliberately FULL-range stats (no below_quantile): type semantics need the whole value range
    # (a binary column truncated below its q90 collapses to a constant). Preprocessing-side, x-only,
    # uniform across all models — unlike the METHOD-side elicitation cards, which truncate to the
    # retained range (common.feature_stats(below_quantile=Q_OOD)).
    stats = feature_stats(X)
    roles = feature_roles(X)
    numeric_columns = [column for column in X.columns if roles[column] != 'categorical']
    ds = KAGGLE_DATASETS[key]
    return {'dataset_key': key, 'label': ds['label'],
            'target': {'name': ds['target_name']},
            'features': [
                {'name': column, 'stats': stats[column]}
                for column in numeric_columns
            ]}


def build_type_prompt(card: dict) -> tuple[str, str]:
    system = (
        "You are a data-typing expert. For each feature column you receive its name and summary "
        "statistics; classify its measurement type using EXACTLY one of these labels: 'Continuous' "
        "(a real-valued measured quantity — amounts, prices, areas, rates, distances, temperatures — "
        "even when values happen to be whole numbers), 'Integer' (a genuine count of discrete units, "
        "e.g. number of rooms), 'Categorical' (unordered or coded categories represented numerically, "
        "including IDs, codes, zip codes), or 'Binary' (exactly two levels). Judge from the column's "
        "MEANING together with its statistics: fractional values or high cardinality point to "
        "Continuous; integer-valued with few unique values points to count / category / binary. "
        "Respond with STRICT JSON only — no prose, no code fences."
    )
    feat_lines = "\n".join("  - " + f['name'] + fmt_stats(f.get('stats')) for f in card['features'])
    user = (
        f"Dataset: {card['label']}\n"
        f"Target (do NOT classify): {card['target']['name']}\n"
        f"Feature columns:\n{feat_lines}\n\n"
        '{"types": {"<feature_name>": "Continuous|Integer|Categorical|Binary"}}\n'
        "Return JSON in exactly that shape, with a type for EVERY feature listed above."
    )
    return system, user


def calibrate_types(card: dict, model: str = None, prompt_version: str = None) -> dict:
    """One Bedrock call classifying each Kaggle column -> a col-types schema dict (ready to save).

    Only the four known labels are kept. The loader fails closed if a numeric field is omitted."""
    load_dotenv()
    if model:
        os.environ['MODEL_ID'] = model
    system, user = build_type_prompt(card)
    model_id, text = bedrock_chat(system, user, default_model=LLM_MODEL, temperature=0.0)
    data = parse_json(text)
    raw = data.get('types', data)                        # tolerate a bare {col: type} mapping
    types = {k: v for k, v in raw.items() if v in TYPE_LABELS}
    expected = {feature['name'] for feature in card['features']}
    if set(types) != expected:
        raise ValueError(
            'type calibration did not return exactly the requested numeric columns; '
            f'missing={sorted(expected - set(types))}, '
            f'unexpected={sorted(set(types) - expected)}'
        )
    return {
        'dataset_key': card['dataset_key'], 'dataset_label': card['label'], 'types': types,
        'meta': {
            'model': model_id, 'provider': 'aws_bedrock',
            'prompt_version': prompt_version or TYPE_PROMPT_VERSION,
            'elicited_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
            'saw_data_values': 'feature_summary_stats', 'saw_target_values': False,
            'n_continuous': sum(1 for v in types.values() if v == 'Continuous'), 'n_columns': len(types),
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', type=str, default=None,
                    help='comma-separated Kaggle keys (default: all)')
    ap.add_argument('--out', type=Path, default=None,
                    help=f'output dir (default: {COL_TYPES_DIR})')
    ap.add_argument('--model', type=str, default=None,
                    help='override MODEL_ID from .env (Bedrock model id)')
    ap.add_argument('--prompt-version', type=str, default=None,
                    help=f'default: {TYPE_PROMPT_VERSION}')
    args = ap.parse_args()
    out = args.out or COL_TYPES_DIR
    keys = args.datasets.split(',') if args.datasets else list(KAGGLE_DATASETS)
    out.mkdir(parents=True, exist_ok=True)
    for key in keys:
        try:
            card = fetch_type_card(key)
            schema = calibrate_types(card, args.model, args.prompt_version)
            (out / f'{key}.json').write_text(json.dumps(schema, indent=2))
            m = schema['meta']
            print(f'  ok   {key}: {m["n_continuous"]}/{m["n_columns"]} Continuous '
                  f'-> {out / f"{key}.json"}', flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f'  skip {key}: {type(exc).__name__}: {exc}', flush=True)


if __name__ == '__main__':
    main()
