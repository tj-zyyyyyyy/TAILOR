"""Shared LLM plumbing for the two offline elicitation steps (col-type calibration + GAM priors).

One Claude-on-Bedrock ``converse`` call plus the env/JSON helpers around it. Credentials + model id
come from the repo-root ``.env`` (AWS_REGION / AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY /
MODEL_ID); ``boto3`` is imported lazily so importing this module never requires it. No caller runs
inside the CV loop — elicitation is strictly offline.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_dotenv():
    """Populate os.environ from the repo-root .env (AWS creds + MODEL_ID). Existing env wins.

    Degrades gracefully: no .env -> no-op (creds may already be exported); python-dotenv absent ->
    a tiny inline parser, so a missing optional dependency never hard-fails the elicitation CLI.
    """
    env_path = REPO_ROOT / '.env'
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv as _load
        _load(env_path)
    except ImportError:                                  # tiny fallback parser if python-dotenv absent
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                k, v = line.split('=', 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def parse_json(text: str) -> dict:
    s = text.strip()
    if s.startswith('```'):                              # strip ```json ... ``` fences if present
        s = s.split('```', 2)[1]
        s = s[4:].strip() if s.lower().startswith('json') else s.strip()
    lo, hi = s.find('{'), s.rfind('}')
    if lo == -1 or hi == -1:
        raise ValueError(f'no JSON object found in model output: {text[:200]!r}')
    return json.loads(s[lo:hi + 1])


def bedrock_chat(system: str, user: str, *, default_model: str, temperature: float = 0.0,
                 max_tokens: int = 8192):
    """One Claude-on-Bedrock turn via the `converse` API → (model_id, text). boto3 is imported lazily
    so importing this module never requires it; creds + model id come from the (already-loaded) env,
    falling back to ``default_model`` when MODEL_ID is unset."""
    try:
        import boto3
        from botocore.config import Config
    except ImportError as exc:  # pragma: no cover - offline-only path
        raise RuntimeError('pip install boto3 to elicit rules via AWS Bedrock (offline step only)') from exc
    model_id = os.environ.get('MODEL_ID') or default_model
    client = boto3.client(
        'bedrock-runtime',
        region_name=os.environ.get('AWS_REGION', 'ap-southeast-1'),
        aws_access_key_id=os.environ.get('AWS_ACCESS_KEY_ID'),
        aws_secret_access_key=os.environ.get('AWS_SECRET_ACCESS_KEY'),
        config=Config(read_timeout=600),                 # wide-schema datasets (100+ rules) exceed the 60s default
    )
    resp = client.converse(
        modelId=model_id,
        system=[{'text': system}],
        messages=[{'role': 'user', 'content': [{'text': user}]}],
        inferenceConfig={'temperature': temperature, 'maxTokens': max_tokens},
    )
    return model_id, resp['output']['message']['content'][0]['text']


def fmt_stats(s: dict | None) -> str:
    """Compact one-line rendering of a feature's summary stats for a prompt."""
    if not s:
        return ""
    def g(k):
        v = s.get(k)
        return f"{v:.4g}" if v is not None else "?"
    return (f" | obs range [{g('min')}, {g('max')}]"
            f", q25/med/q75 {g('25%')}/{g('50%')}/{g('75%')}, mean {g('mean')}, sd {g('std')}")
