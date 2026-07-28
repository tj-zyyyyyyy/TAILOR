"""Unified mixed-feature access over the UCI and Kaggle catalog backends.

``load_raw_features(key)`` is the single loading choke point.  Its frame retains categorical and
integer predictors for model fitting and carries explicit feature roles; downstream routing and
extrapolation geometry use only columns marked Continuous.
"""

from experiments.lib.data import kaggle, uci
from experiments.lib.data.common import feature_roles, geometry_columns  # noqa: F401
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


def load_raw_features(key):
    """Load one dataset to mixed-feature ``(X, y)`` with a clean RangeIndex.

    Dispatches on key membership: UCI catalog (DATASETS) or the local Kaggle suite
    (KAGGLE_DATASETS) — the two key sets are disjoint.
    """
    return kaggle.load(key) if key in KAGGLE_DATASETS else uci.load(key)


def load_raw_numeric(key):
    """Backward-compatible alias for :func:`load_raw_features`."""
    return load_raw_features(key)


def lookup_dataset(key):
    """Catalog entry (label, target_name, ...) for a UCI or Kaggle key (disjoint key sets)."""
    return DATASETS[key] if key in DATASETS else KAGGLE_DATASETS[key]


def card_meta(key):
    """Elicitation metadata for a UCI or Kaggle key (Continuous features only)."""
    return kaggle.card_meta(key) if key in KAGGLE_DATASETS else uci.card_meta(key)
