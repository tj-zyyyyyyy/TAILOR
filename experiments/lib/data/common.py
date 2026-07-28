"""Catalog-independent postprocessing for the shared mixed-feature contract.

Every catalog backend ends its loader with :func:`finalize`.  The returned frame keeps all useful
Continuous, Integer, Categorical, and Binary predictors.  A small role map in ``X.attrs`` records
which raw columns are Continuous and therefore eligible for extrapolation geometry.  Model fitting
uses every retained predictor; routing, derivatives, and synthetic transport use Continuous
predictors only.
"""

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

FEATURE_ROLES_ATTR = 'feature_roles'
CONTINUOUS = 'continuous'
NUMERIC = 'numeric'
CATEGORICAL = 'categorical'
_VALID_SOURCE_TYPES = frozenset({'Continuous', 'Integer', 'Categorical', 'Binary'})


def _role_from_source(label, series):
    """Map provider/elicited type labels to the three downstream preprocessing roles."""
    if label == 'Continuous':
        return CONTINUOUS
    if label == 'Integer':
        return NUMERIC
    if label in {'Categorical', 'Binary'}:
        return CATEGORICAL
    if label is not None:
        return None
    if is_bool_dtype(series.dtype):
        return CATEGORICAL
    if is_numeric_dtype(series.dtype):
        return CONTINUOUS
    return CATEGORICAL


def feature_roles(X) -> dict:
    """Return a validated ``{column: continuous|numeric|categorical}`` role map.

    Synthetic/in-memory callers need no metadata: numeric columns default to Continuous, booleans
    and nonnumeric columns to Categorical.  Dataset loaders attach an explicit map so integer
    counts can enter model fitting without becoming extrapolation axes.
    """
    has_stored_roles = FEATURE_ROLES_ATTR in X.attrs
    stored = dict(X.attrs.get(FEATURE_ROLES_ATTR, {}))
    if has_stored_roles and set(stored) != set(X.columns):
        missing = [column for column in X.columns if column not in stored]
        extra = [column for column in stored if column not in X.columns]
        raise ValueError(
            f'Feature-role metadata does not match the frame; missing={missing}, extra={extra}'
        )
    roles = {}
    for column in X.columns:
        role = stored.get(column)
        if has_stored_roles and role not in {CONTINUOUS, NUMERIC, CATEGORICAL}:
            raise ValueError(f'Invalid stored feature role for {column!r}: {role!r}')
        if not has_stored_roles:
            role = _role_from_source(None, X[column])
        roles[column] = role
    return roles


def geometry_columns(X) -> list:
    """Continuous columns eligible for routing and beyond-range geometry, in frame order."""
    roles = feature_roles(X)
    return [column for column in X.columns if roles[column] == CONTINUOUS]


def finalize(X, y, target_name, types=None, *,
             empty_error='no usable feature columns', empty_rows_error=None):
    """Shared loader tail: retain model features, drop unusable targets, preserve feature missingness.

    ``types`` is an optional ``{column: Continuous|Integer|Categorical|Binary}`` schema.  Columns
    with another provider type (for example Date or ID) are excluded.  Numeric infinities become
    NaN; categorical values remain unencoded until the outer training fold is known.  Only rows
    with an unusable response are dropped, preventing full-data feature missingness from choosing
    the evaluation population.
    """
    y = pd.to_numeric(y, errors='coerce')
    valid_rows = y.notna() & np.isfinite(y)
    if empty_rows_error is not None and not valid_rows.any():
        raise ValueError(empty_rows_error)
    X = X.loc[valid_rows].reset_index(drop=True)
    y = y.loc[valid_rows].reset_index(drop=True).astype(float)
    y.name = target_name

    roles = {}
    columns = []
    for column in X.columns:
        source_type = types.get(column) if types is not None else None
        if types is not None and source_type not in _VALID_SOURCE_TYPES:
            continue
        role = _role_from_source(source_type, X[column])
        if role is None:
            continue
        original = X[column].copy()
        series = original
        if role == CATEGORICAL:
            if is_numeric_dtype(series.dtype):
                series = series.mask(np.isinf(pd.to_numeric(series, errors='coerce')))
        else:
            series = pd.to_numeric(series, errors='coerce').replace([np.inf, -np.inf], np.nan)
            # A few UCI fields are provider-typed Integer but store word-valued levels such as
            # "two"/"four". Preserve those as categorical predictors instead of silently turning
            # the entire column into missing values.
            if source_type == 'Integer' and series.isna().all() and original.notna().any():
                role = CATEGORICAL
                series = original
            else:
                series = series.astype(float)
        if series.isna().all():
            continue
        X[column] = series
        roles[column] = role
        columns.append(column)

    if not columns:
        raise ValueError(empty_error)
    X = X.loc[:, columns]
    X.attrs[FEATURE_ROLES_ATTR] = roles
    return X, y


def feature_stats(X, below_quantile=None) -> dict:
    """{col: pd.describe() summary} per feature — the observed-range anchor for elicitation cards.

    Summaries only (count/mean/std/min/quartiles/max), features only (never y). With
    ``below_quantile=q`` each column's summary uses ONLY its values strictly below its own
    q-quantile (mirroring the router's ``>=`` train-ood drop): the retained-range analogue of the
    post-drop train fold, so the card's "observed max" sits at ≈ the ood frontier and no
    beyond-frontier coordinate is described. Elicitation cards pass ``Q_OOD``; the column-type
    calibration passes None (type semantics need the full value range; preprocessing-side, x-only).
    A column with no rows left (or all-NaN) yields None — never a silent full-range fallback.
    """
    out = {}
    roles = feature_roles(X)
    for col in X.columns:
        if roles[col] == CATEGORICAL:
            out[col] = None
            continue
        x = X[col]
        if below_quantile is not None:
            thr = x.quantile(below_quantile)
            x = x[x < thr] if thr == thr else x.iloc[0:0]     # NaN threshold (all-NaN col) -> empty
        desc = x.describe()                               # count/mean/std/min/25%/50%/75%/max
        if float(desc.get('count', 0)) == 0:
            out[col] = None
            continue
        out[col] = {k: (None if desc[k] != desc[k] else float(desc[k])) for k in desc.index}
    return out
