"""Base LightGBM model f_LGB (constant-leaf, seeded with the frozen LGBM_PARAMS)."""

import re

import pandas as pd
from lightgbm import LGBMRegressor

from experiments.lib.config import LGBM_PARAMS


def lgbm_safe_columns(X):
    """Rename DataFrame columns to LightGBM-safe ASCII, since LightGBM rejects JSON special
    characters in feature names.

    The map is a pure function of the column name (``[^0-9A-Za-z_]`` -> ``_``), so applying it in
    both fit and predict aligns names by value regardless of column order, and it is a no-op when
    the names are already safe. Importance and selection are unaffected: callers read
    ``feature_importance`` by position and map back through the original ``X.columns``.
    """
    if not isinstance(X, pd.DataFrame):
        return X
    mapping = {c: re.sub(r'[^0-9A-Za-z_]', '_', str(c)) for c in X.columns}
    if len(set(mapping.values())) != len(mapping):                 # collision -> positional fallback
        mapping = {c: f'f{i}' for i, c in enumerate(X.columns)}
    if all(k == v for k, v in mapping.items()):                    # already safe -> no copy/rename
        return X
    return X.rename(columns=mapping)


def fit_base_lgbm(X_train, y_train, sample_weight=None):
    """Fit f_LGB with the frozen LGBM_PARAMS. Optional ``sample_weight`` for synthetic-row weighting."""
    model = LGBMRegressor(**LGBM_PARAMS)
    model.fit(lgbm_safe_columns(X_train), y_train, sample_weight=sample_weight)
    return model


def predict_lgbm(model, X_eval):
    return pd.Series(model.predict(lgbm_safe_columns(X_eval)), index=X_eval.index, name='lgbm')
