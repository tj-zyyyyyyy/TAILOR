"""Regression-Enhanced Random Forest (Zhang, Nettleton & Zhu, JSM 2017 / arXiv:1904.10416).

Two stages, in the paper's order: a penalized parametric model captures the global trend, then a
random forest is fitted on ITS residual, and the prediction is the sum (paper Steps 2, 3, 5). The
parametric term is what carries a trend beyond the training feature range; the forest term is
bounded by the range of in-sample residuals and goes flat there.

Two deliberate, documented departures from the paper:
  * Step 1 (expanding X to X* with higher-order/interaction terms) is skipped. The paper calls it
    optional and its one worked instance is chosen from domain knowledge, which is unavailable for
    51 datasets and would itself be a per-dataset choice.
  * Step 4 (cross-validating lambda, mtry and nodesize) is skipped under the protocol lock; see the
    RERF block in lib.config for why the fixed alpha lives on a standardized-y scale.
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso

from experiments.lib.config import (
    RANDOM_STATE,
    RERF_LASSO_ALPHA,
    RERF_LASSO_MAX_ITER,
    RERF_MIN_SAMPLES_LEAF,
    RERF_N_ESTIMATORS,
)
from experiments.lib.specialists.base import BaseSpecialist


class RERFSpecialist(BaseSpecialist):
    name = 'rerf'

    def __init__(self, alpha=RERF_LASSO_ALPHA, n_estimators=RERF_N_ESTIMATORS,
                 min_samples_leaf=RERF_MIN_SAMPLES_LEAF, random_state=RANDOM_STATE):
        self.alpha = float(alpha)
        self.n_estimators = int(n_estimators)
        self.min_samples_leaf = int(min_samples_leaf)
        self.random_state = int(random_state)

    def fit(self, X_train, y_train, sample_weight=None):
        A = X_train.to_numpy(dtype=float)
        yn = np.asarray(y_train, dtype=float)

        # y standardized in the FIT SCOPE only (leak-free, same argument as the mlp row): puts the
        # pinned Lasso alpha on glmnet's unit-variance-y scale so it means the same thing on every
        # dataset. The forest is affine-equivariant in y, so this changes only the penalty.
        self.y_mu_ = float(yn.mean())
        sd = float(yn.std())
        self.y_sd_ = sd if sd > 0.0 else 1.0          # constant-y fold: fall back to a shift only
        yz = (yn - self.y_mu_) / self.y_sd_

        self.lasso_ = Lasso(alpha=self.alpha, max_iter=RERF_LASSO_MAX_ITER)
        self.lasso_.fit(A, yz, sample_weight=sample_weight)
        resid = yz - self.lasso_.predict(A)

        self.rf_ = RandomForestRegressor(
            n_estimators=self.n_estimators, min_samples_leaf=self.min_samples_leaf,
            max_features=max(1, X_train.shape[1] // 3),     # the paper's mtry = max{1, floor(p/3)}
            random_state=self.random_state, n_jobs=1)
        self.rf_.fit(A, resid, sample_weight=sample_weight)

        self._record_train(X_train, y_train)
        return self

    def predict(self, X_eval):
        A = X_eval[self.columns_].to_numpy(dtype=float)
        z = self.lasso_.predict(A) + self.rf_.predict(A)
        return self._finalize(z * self.y_sd_ + self.y_mu_, X_eval.index)
