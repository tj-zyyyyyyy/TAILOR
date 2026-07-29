"""Catalog-independent dataset postprocessing: the shared (X, y, continuous) contract.

Every catalog backend ends its loader with ``finalize``, which splits the columns into two lanes:

- the CONTINUOUS lane (provider ``variables[type]`` on UCI, the LLM ``col_types`` schema on
  Kaggle) is the extrapolation lane. It is the only lane the router selects from, the elicitation
  card describes, and the conditional generator transports. NaN cells are preserved so the
  downstream fold-safe imputer stays the single imputer.
- the AUX lane is every other column (Integer, Binary, Categorical, Date), for which
  "beyond-range" is ill-defined. It gets ordinary supervised preprocessing in ``encode_aux`` and
  is concatenated after the continuous lane, visible to the fitted models only.

A dataset with no continuous column is rejected, since there is no axis to route on.
"""

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

# One-hot ceiling for string-valued aux columns; above it the column is dropped. Such columns are
# identifiers, free text or raw dates, whose one-hot indicators are too near-unique to generalize.
AUX_MAX_LEVELS = 20


def coerce_numeric(X):
    """Numeric coercion only: to_numeric, map +/-inf -> NaN, drop all-NaN columns.

    NaN cells are PRESERVED so fold-aware callers can impute per fold on train medians.
    """
    X_num = X.apply(pd.to_numeric, errors='coerce')
    X_num = X_num.replace([np.inf, -np.inf], np.nan)
    keep_cols = X_num.columns[~X_num.isna().all()].tolist()
    X_num = X_num[keep_cols]
    if X_num.shape[1] == 0:
        raise ValueError('No usable numeric feature columns after preprocessing.')
    return X_num


def split_columns(X, types, *, empty_error):
    """Partition columns into (continuous, aux) per a {column: type_label} schema.

    A 'Continuous' label is decisive, including for columns stored as objects because of a string
    missing-marker, which ``coerce_numeric`` then handles. Every unlabelled column is aux.

    With no schema (``types is None``) the numeric columns form the continuous lane and string
    columns are aux. ``empty_error`` is raised if no continuous column remains, so the run loop
    skips the dataset.
    """
    if types is None:
        continuous = [c for c in X.columns if is_numeric_dtype(X[c]) or is_bool_dtype(X[c])]
    else:
        continuous = [c for c in X.columns if types.get(c) == 'Continuous']
    if not continuous:
        raise ValueError(empty_error)
    aux = [c for c in X.columns if c not in set(continuous)]
    return continuous, aux


def encode_aux(X_aux):
    """Ordinary supervised-learning preprocessing for the non-extrapolatable lane.

    Numeric and boolean columns pass through as floats. String columns with 2..``AUX_MAX_LEVELS``
    levels are one-hot encoded, so one feature matrix serves the linear and the tree models alike;
    a missing indicator is added only for columns that have missing cells, and levels are sorted so
    the column order is deterministic.

    Returns ``(frame, dropped)``, the encoded lane and the names skipped by the level ceiling.
    """
    pieces, dropped = [], []
    for col in X_aux.columns:
        s = X_aux[col]
        if is_numeric_dtype(s) or is_bool_dtype(s):
            pieces.append(s.astype(float).rename(col))
            continue
        levels = pd.unique(s.dropna())
        if not 2 <= len(levels) <= AUX_MAX_LEVELS:
            dropped.append(col)
            continue
        dummies = pd.get_dummies(s.astype('string'), prefix=str(col), prefix_sep='=',
                                 dummy_na=bool(s.isna().any()), dtype=float)
        pieces.append(dummies[sorted(dummies.columns)])
    if not pieces:
        return pd.DataFrame(index=X_aux.index), dropped
    frame = pd.concat(pieces, axis=1)
    frame = frame.replace([np.inf, -np.inf], np.nan)
    keep = frame.columns[~frame.isna().all()].tolist()
    return frame[keep], dropped


def finalize(X, y, target_name, types=None, *,
             empty_error='no Continuous feature columns', empty_rows_error=None):
    """Shared loader tail: lane split -> drop unusable-target rows -> encode both lanes.

    Returns ``(X, y, continuous)`` where ``X`` is the continuous lane in its original order followed
    by the encoded aux lane, and ``continuous`` names the surviving continuous columns. Callers pass
    that list to the router so selection, thresholds, elicitation and transport stay on the
    extrapolation lane.

    Only rows with an unusable response are dropped; feature NaNs survive for the per-fold,
    retained-only median imputation, since complete-case deletion here would use full-data feature
    information. The all-NaN column drop inside ``coerce_numeric`` therefore runs after the row
    drop. ``empty_rows_error``, when given, is raised if no row has a usable target.
    """
    continuous, aux = split_columns(X, types, empty_error=empty_error)
    y = pd.to_numeric(y, errors='coerce')
    valid_rows = y.notna()
    if empty_rows_error is not None and not valid_rows.any():
        raise ValueError(empty_rows_error)
    X = X.loc[valid_rows].reset_index(drop=True)
    y = y.loc[valid_rows].reset_index(drop=True).astype(float)
    y.name = target_name
    X_cont = coerce_numeric(X[continuous])
    X_aux, dropped = encode_aux(X[aux])
    overlap = [c for c in X_aux.columns if c in set(X_cont.columns)]
    if overlap:
        raise ValueError(f'aux encoding collides with continuous column names: {overlap}')
    out = pd.concat([X_cont, X_aux], axis=1)
    # Source-level inventory of the aux lane, for the dataset tables: the returned columns are
    # post-encoding, so a categorical source column is no longer recoverable from them by name.
    out.attrs['aux_columns'] = [c for c in aux if c not in set(dropped)]
    out.attrs['aux_dropped'] = list(dropped)
    return out, y, list(X_cont.columns)


def feature_stats(X) -> dict:
    """{col: pd.describe() summary} per feature: count/mean/std/min/quartiles/max, never y.

    An all-NaN column yields None.
    """
    out = {}
    for col in X.columns:
        desc = X[col].describe()                          # count/mean/std/min/25%/50%/75%/max
        if float(desc.get('count', 0)) == 0:
            out[col] = None
            continue
        out[col] = {k: (None if desc[k] != desc[k] else float(desc[k])) for k in desc.index}
    return out
