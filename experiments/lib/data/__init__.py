"""Unified dataset access over the two catalog backends (UCI + Kaggle, disjoint key sets).

``load_raw_numeric(key)`` is THE loading choke point: every model path and the
elicitation cards go through it, so the feature matrix is identical everywhere. Each backend module
follows the same convention — a catalog dict, ``load(key) -> (X, y)`` finalized by
``common.finalize`` (continuous-only filter, unusable-target row drop, numeric coercion with NaN
cells preserved, clean RangeIndex), and ``card_meta(key)`` for the offline GAM-prior elicitation.
"""

from experiments.lib.data import kaggle, uci
from experiments.lib.data.kaggle import (  # noqa: F401  (re-exported for callers/tests)
    COL_TYPES_DIR,
    KAGGLE_DATASETS,
    load_col_types,
    load_kaggle_dataset,
    sanitize_columns,
    source_path,
)
from experiments.lib.data.uci import DATASETS

CATALOGS = {'uci': DATASETS, 'kaggle': KAGGLE_DATASETS}


def load_raw_numeric(key):
    """Load one dataset to (X, y) with NaN cells PRESERVED and a clean RangeIndex.

    Dispatches on key membership: UCI catalog (DATASETS) or the local Kaggle suite
    (KAGGLE_DATASETS) — the two key sets are disjoint.
    """
    return kaggle.load(key) if key in KAGGLE_DATASETS else uci.load(key)


def lookup_dataset(key):
    """Catalog entry (label, target_name, ...) for a UCI or Kaggle key (disjoint key sets)."""
    return DATASETS[key] if key in DATASETS else KAGGLE_DATASETS[key]


def card_meta(key):
    """Elicitation-card metadata for a UCI or Kaggle key (same dispatch as load_raw_numeric)."""
    return kaggle.card_meta(key) if key in KAGGLE_DATASETS else uci.card_meta(key)
