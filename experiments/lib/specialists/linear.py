"""Ridge extrapolation specialist. Predicts y, unclipped.

Fits a bare ``sklearn.linear_model.Ridge`` (no internal StandardScaler): inputs are already
standardized upstream by ``FoldPreprocessor`` (standardize once, in preprocessing). The linear
trend is reported as fitted, so its beyond-range behavior is observable rather than bounded.
"""

from sklearn.linear_model import Ridge

from experiments.lib.config import RIDGE_ALPHA
from experiments.lib.specialists.base import BaseSpecialist


class RidgeSpecialist(BaseSpecialist):
    name = 'ridge'

    def __init__(self, alpha=RIDGE_ALPHA):
        self.alpha = float(alpha)

    def fit(self, X_train, y_train, sample_weight=None):
        self.model_ = Ridge(alpha=self.alpha)
        self.model_.fit(X_train, y_train, sample_weight=sample_weight)
        self._record_train(X_train, y_train)
        return self

    def predict(self, X_eval):
        return self._finalize(self.model_.predict(X_eval[self.columns_]), X_eval.index)
