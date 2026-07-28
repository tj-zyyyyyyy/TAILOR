"""Fold-safe preprocessing for the shared mixed-feature model matrix.

Continuous and Integer fields use retained-training medians followed by a retained-training
``StandardScaler``. Categorical and Binary fields use dense one-hot encoding fitted on the same
rows. Levels occurring once in the retained training rows share one infrequent bucket; unseen
validation levels map to that bucket when it exists. This fixed, unsupervised rule avoids
thousands of non-estimable singleton indicators without dataset-specific choices. The encoded
matrix is shared by every model. Only source columns marked Continuous remain eligible for
extrapolation geometry.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler

from experiments.lib.data.common import (
    CATEGORICAL,
    CONTINUOUS,
    feature_roles,
)

CATEGORICAL_MIN_FREQUENCY = 2


def _categorical_tokens(X, columns):
    """String tokens with an explicit missing level and one stable dtype for sklearn."""
    out = pd.DataFrame(index=X.index)
    for column in columns:
        source = X[column]
        out[column] = source.map(
            lambda value: (
                '__MISSING__'
                if pd.isna(value)
                else f'{type(value).__name__}:{value!r}'
            )
        )
    return out

class FoldPreprocessor:
    """Train-fitted numeric scaler plus unknown-safe categorical one-hot encoder.

    Constant/all-missing columns are dropped on the retained training rows. ``columns_`` names the
    finalized numeric model matrix; ``geometry_columns_`` is its Continuous-only subset.
    """

    def __init__(
        self,
        *,
        numeric_columns_,
        categorical_columns_,
        medians_,
        scaler_,
        encoder_,
        categorical_output_columns_,
        geometry_columns_,
    ):
        self.numeric_columns_ = list(numeric_columns_)
        self.categorical_columns_ = list(categorical_columns_)
        self.medians_ = medians_
        self.scaler_ = scaler_
        self.encoder_ = encoder_
        self.categorical_output_columns_ = list(categorical_output_columns_)
        self.geometry_columns_ = list(geometry_columns_)
        self.columns_ = self.numeric_columns_ + self.categorical_output_columns_

    def transform(self, X):
        parts = []
        if self.numeric_columns_:
            numeric = X.reindex(columns=self.numeric_columns_).apply(
                pd.to_numeric, errors='coerce'
            )
            numeric = numeric.replace([np.inf, -np.inf], np.nan).fillna(self.medians_)
            if bool(numeric.isna().any().any()):
                raise ValueError('NaN remains after numeric fold imputation.')
            parts.append(pd.DataFrame(
                self.scaler_.transform(numeric.to_numpy(dtype=float)),
                index=X.index,
                columns=self.numeric_columns_,
            ))
        if self.categorical_columns_:
            categorical = _categorical_tokens(X, self.categorical_columns_)
            encoded = self.encoder_.transform(categorical)
            parts.append(pd.DataFrame(
                encoded,
                index=X.index,
                columns=self.categorical_output_columns_,
            ))
        if not parts:
            raise ValueError('Fold preprocessor has no fitted feature columns.')
        return pd.concat(parts, axis=1).loc[:, self.columns_]

    def diagnostics(self, X_eval):
        """Compact, non-sensitive shape/unknown-level provenance for one evaluation frame."""
        unknown = {}
        level_counts = {}
        if self.categorical_columns_:
            tokens = _categorical_tokens(X_eval, self.categorical_columns_)
            for column, categories in zip(
                self.categorical_columns_, self.encoder_.categories_
            ):
                level_counts[column] = int(len(categories))
                unknown[column] = int((~tokens[column].isin(categories)).sum())
        return {
            'numeric_source_columns': list(self.numeric_columns_),
            'categorical_source_columns': list(self.categorical_columns_),
            'continuous_geometry_columns': list(self.geometry_columns_),
            'categorical_fitted_level_counts': level_counts,
            'categorical_unknown_evaluation_rows': unknown,
            'categorical_min_frequency': CATEGORICAL_MIN_FREQUENCY,
            'encoded_model_features': int(len(self.columns_)),
        }


def fit_fold_preprocessor(X_train, *, preserve_columns=(), roles=None):
    """Fit the mixed-feature preprocessor on supplied retained-training rows only.

    ``preserve_columns`` keeps named, non-all-NaN columns even when they are constant on
    these rows. This is needed for a routing axis that becomes constant after its OOD rows are
    removed: ``StandardScaler`` uses scale 1, so frozen raw thresholds remain expressible.
    """
    roles = dict(feature_roles(X_train) if roles is None else roles)
    if set(roles) != set(X_train.columns):
        raise ValueError('Preprocessing roles must cover exactly the supplied source columns.')
    preserve = set(preserve_columns)

    numeric_candidates = [
        column for column in X_train.columns
        if roles.get(column) != CATEGORICAL and not X_train[column].isna().all()
    ]
    numeric_frame = X_train.reindex(columns=numeric_candidates).apply(
        pd.to_numeric, errors='coerce'
    ).replace([np.inf, -np.inf], np.nan)
    numeric_columns = [
        column for column in numeric_candidates
        if not numeric_frame[column].isna().all()
        and (
            numeric_frame[column].nunique(dropna=True) > 1
            or column in preserve
        )
    ]
    medians = numeric_frame[numeric_columns].median(axis=0)
    filled = numeric_frame[numeric_columns].fillna(medians)

    categorical_candidates = [
        column for column in X_train.columns
        if roles.get(column) == CATEGORICAL and not X_train[column].isna().all()
    ]
    tokens = _categorical_tokens(X_train, categorical_candidates)
    categorical_columns = [
        column for column in categorical_candidates
        if tokens[column].nunique(dropna=False) > 1
    ]

    if not numeric_columns and not categorical_columns:
        raise ValueError('No nonconstant usable feature columns on the train fold.')

    scaler = (
        StandardScaler().fit(filled.to_numpy(dtype=float))
        if numeric_columns else None
    )
    encoder = None
    categorical_output_columns = []
    if categorical_columns:
        encoder = OneHotEncoder(
            handle_unknown='infrequent_if_exist',
            min_frequency=CATEGORICAL_MIN_FREQUENCY,
            sparse_output=False,
            dtype=float,
        )
        encoder.fit(tokens[categorical_columns])
        categorical_output_columns = [
            f'cat__{index}'
            for index in range(len(encoder.get_feature_names_out()))
        ]
    if set(numeric_columns) & set(categorical_output_columns):
        raise RuntimeError('Generated categorical column collides with a numeric feature name.')

    return FoldPreprocessor(
        numeric_columns_=numeric_columns,
        categorical_columns_=categorical_columns,
        medians_=medians,
        scaler_=scaler,
        encoder_=encoder,
        categorical_output_columns_=categorical_output_columns,
        geometry_columns_=[
            column for column in numeric_columns
            if roles.get(column) == CONTINUOUS
        ],
    )
