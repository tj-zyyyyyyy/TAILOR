"""Fold-safe (drop-then-impute) preprocessing.

Consumes the numeric (X, y) frames produced by ``lib.data.load_raw_numeric`` (NaN cells
preserved) and imputes PER FOLD using TRAIN-fold medians, then applies a train-fitted
StandardScaler. Standardization happens ONLY here -- downstream models consume standardized
features and do not re-standardize.
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler


class FoldPreprocessor:
    """Train-fitted numeric preprocessor: impute (train medians) -> standardize.

    Drops, on the TRAIN fold, any column that is all-NaN or constant; applies the
    same surviving columns + train medians + train StandardScaler to val/holdout.
    """

    def __init__(self, columns_, medians_, scaler_):
        self.columns_ = list(columns_)
        self.medians_ = medians_
        self.scaler_ = scaler_

    def transform(self, X):
        Xt = X.reindex(columns=self.columns_)
        Xt = Xt.fillna(self.medians_)
        if bool(Xt.isna().any().any()):
            raise ValueError('NaN remains after fold imputation (unexpected).')
        Z = self.scaler_.transform(Xt.to_numpy())
        return pd.DataFrame(Z, index=Xt.index, columns=self.columns_)


def fit_fold_preprocessor(X_train, *, preserve_columns=()):
    """Fit an imputer/scaler on the supplied training rows only.

    ``preserve_columns`` keeps named, non-all-NaN columns even when they are constant on
    these rows.  This is needed for a routing axis that becomes constant after its OOD
    rows are removed: ``StandardScaler`` represents it with scale 1, so held-out values
    and the already-frozen raw routing thresholds remain expressible in the final frame.
    """
    not_all_nan = X_train.columns[~X_train.isna().all()].tolist()
    if not not_all_nan:
        raise ValueError('All feature columns are NaN on the train fold.')
    Xt = X_train[not_all_nan]
    medians = Xt.median(axis=0)
    filled = Xt.fillna(medians)
    preserve = set(preserve_columns)
    columns_ = [c for c in filled.columns
                if filled[c].nunique(dropna=False) > 1 or c in preserve]
    if not columns_:
        raise ValueError('All feature columns are constant on the train fold.')
    scaler_ = StandardScaler().fit(filled[columns_].to_numpy())
    return FoldPreprocessor(columns_=columns_, medians_=medians[columns_], scaler_=scaler_)
