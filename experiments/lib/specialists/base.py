"""Specialist interface: fit(X, y, sample_weight) / predict(X) -> y (indexed).

Concrete specialists share two mechanics: ``_record_train`` (store the fitted feature columns) in
``fit``, and ``_finalize`` (column-aligned, indexed Series) in ``predict``.

Predictions are never clipped. Projecting a specialist onto the train-fold y-range would bound its
beyond-range error while the pure-fit baseline rows extrapolate freely, so the comparison would run
under two different envelopes; every method here is therefore reported as it predicts.
"""

import numpy as np
import pandas as pd


class BaseSpecialist:
    name = 'base'

    def fit(self, X_train, y_train, sample_weight=None):
        raise NotImplementedError

    def predict(self, X_eval):
        raise NotImplementedError

    def _record_train(self, X_train, y_train):
        """Store the fitted feature columns (for column alignment at predict time)."""
        self.columns_ = list(X_train.columns)

    def _finalize(self, raw_pred, index):
        """Indexed, column-aligned prediction Series."""
        return pd.Series(np.asarray(raw_pred), index=index, name=self.name)
