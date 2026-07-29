"""Ridge extrapolation specialist. Predicts y, unclipped.

Fits a bare ``sklearn.linear_model.Ridge`` with no internal StandardScaler, since inputs arrive
standardized from ``FoldPreprocessor``.
"""

from sklearn.linear_model import Ridge

from experiments.lib.config import RIDGE_ALPHA
from experiments.lib.specialists.base import BaseSpecialist


class RidgeSpecialist(BaseSpecialist):
    name = 'ridge'

    def __init__(self, alpha=RIDGE_ALPHA):
        self.alpha = float(alpha)

    def fit(self, X_train, y_train):
        self.model_ = Ridge(alpha=self.alpha)
        self.model_.fit(X_train, y_train)
        self._record_train(X_train, y_train)
        return self

    def predict(self, X_eval):
        return self._finalize(self.model_.predict(X_eval[self.columns_]), X_eval.index)
