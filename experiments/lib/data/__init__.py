"""Unified dataset access over the two catalog backends (UCI and Kaggle, disjoint key sets).

``load_raw_numeric(key)`` is the single loading choke point: every model path and every elicitation
card goes through it, so the feature matrix is identical everywhere. Each backend module offers a
catalog dict, ``load(key) -> (X, y, continuous)`` finalized by ``common.finalize``, and
``card_meta(key)`` for the offline GAM-prior elicitation.

``continuous`` is the extrapolation lane. Callers hand it to ``prepare_fold`` so routing-feature
selection, the min-max thresholds and the conditional generator stay on it; the aux columns are
model inputs only.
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
    """Load one dataset to (X, y, continuous) with NaN cells PRESERVED and a clean RangeIndex.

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
