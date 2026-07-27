"""LightGBM linear-tree extrapolation specialist.

LightGBM's linear-tree mode replaces constant leaves with per-leaf linear models, giving local
piecewise-linear extrapolation (unlike constant-leaf trees). Uses shallow trees, higher
``min_data_in_leaf``, and strong ``linear_lambda`` (set in ``config.LINEAR_TREE_PARAMS``), with
standardized inputs (handled upstream). Predicts y, unclipped, so the per-leaf linear
extrapolation is observable rather than bounded; non-core weighted via ``sample_weight``.
"""

from lightgbm import LGBMRegressor

from experiments.lib.base_lgbm import lgbm_safe_columns
from experiments.lib.config import LINEAR_TREE_PARAMS
from experiments.lib.specialists.base import BaseSpecialist


class LinearTreeSpecialist(BaseSpecialist):
    name = 'lineartree'

    def __init__(self, params=None):
        self.params = dict(LINEAR_TREE_PARAMS if params is None else params)

    def fit(self, X_train, y_train, sample_weight=None):
        self.model_ = LGBMRegressor(**self.params)
        self.model_.fit(lgbm_safe_columns(X_train), y_train, sample_weight=sample_weight)
        self._record_train(X_train, y_train)
        return self

    def predict(self, X_eval):
        return self._finalize(self.model_.predict(lgbm_safe_columns(X_eval[self.columns_])), X_eval.index)
