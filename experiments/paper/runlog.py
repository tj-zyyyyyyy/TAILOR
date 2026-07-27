"""Incremental progress log for the paper-deliverables pipeline.

Every task appends one JSON line to results/paper/log.jsonl at start and at
finish, so progress and wall-clock are auditable and interrupted runs resume
from what is already on disk (writers must check their output before working).
"""

import datetime
import json
import time
from contextlib import contextmanager
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[2] / 'results' / 'paper'
LOG_PATH = PAPER_DIR / 'log.jsonl'


def _append(record: dict) -> None:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    record['utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    with LOG_PATH.open('a') as f:
        f.write(json.dumps(record, sort_keys=True) + '\n')


@contextmanager
def task(name: str, **meta):
    """Log start/end/duration (and failure) around a unit of work."""
    _append({'task': name, 'event': 'start', **meta})
    t0 = time.monotonic()
    try:
        yield
    except BaseException as exc:
        _append({'task': name, 'event': 'error', 'seconds': round(time.monotonic() - t0, 1),
                 'error': f'{type(exc).__name__}: {exc}', **meta})
        raise
    _append({'task': name, 'event': 'done', 'seconds': round(time.monotonic() - t0, 1), **meta})


def note(name: str, **meta) -> None:
    _append({'task': name, 'event': 'note', **meta})
