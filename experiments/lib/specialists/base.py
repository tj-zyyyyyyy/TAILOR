"""Specialist interface: fit(X, y) / predict(X) -> y (indexed).

Concrete specialists share two mechanics: ``_record_train`` (store the fitted feature columns) in
``fit``, and ``_finalize`` (column-aligned, indexed Series) in ``predict``.

Predictions are never clipped, so every method in the table is reported under the same (empty)
prediction envelope.
"""

import numpy as np
import pandas as pd


class BaseSpecialist:
    name = 'base'

    def fit(self, X_train, y_train):
        raise NotImplementedError

    def predict(self, X_eval):
        raise NotImplementedError

    def _record_train(self, X_train, y_train):
        """Store the fitted feature columns (for column alignment at predict time)."""
        self.columns_ = list(X_train.columns)

    def _finalize(self, raw_pred, index):
        """Indexed, column-aligned prediction Series."""
        return pd.Series(np.asarray(raw_pred), index=index, name=self.name)
