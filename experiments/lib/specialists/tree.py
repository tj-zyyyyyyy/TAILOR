"""LightGBM linear-tree extrapolation specialist.

LightGBM's linear-tree mode replaces constant leaves with per-leaf linear models, which gives local
piecewise-linear extrapolation. Shallow trees, a higher ``min_data_in_leaf`` and a strong
``linear_lambda`` come from ``config.LINEAR_TREE_PARAMS``; inputs arrive standardized. Predicts y,
unclipped.
"""

from lightgbm import LGBMRegressor

from experiments.lib.base_lgbm import lgbm_safe_columns
from experiments.lib.config import LINEAR_TREE_PARAMS
from experiments.lib.specialists.base import BaseSpecialist


class LinearTreeSpecialist(BaseSpecialist):
    name = 'lineartree'

    def __init__(self, params=None):
        self.params = dict(LINEAR_TREE_PARAMS if params is None else params)

    def fit(self, X_train, y_train):
        self.model_ = LGBMRegressor(**self.params)
        self.model_.fit(lgbm_safe_columns(X_train), y_train)
        self._record_train(X_train, y_train)
        return self

    def predict(self, X_eval):
        return self._finalize(self.model_.predict(lgbm_safe_columns(X_eval[self.columns_])), X_eval.index)
