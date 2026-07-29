"""Regression-Enhanced Random Forest (Zhang, Nettleton & Zhu, JSM 2017 / arXiv:1904.10416).

Two stages, in the paper's order: a penalized parametric model captures the global trend, a random
forest is fitted on its residual, and the prediction is the sum (paper Steps 2, 3, 5). The
parametric term carries the trend beyond the training feature range, while the forest term is
bounded by the in-sample residual range and goes flat there.

Departures from the paper: Step 1 (expanding X with higher-order and interaction terms) is skipped,
which the paper allows and which would otherwise be a per-dataset choice; Step 4 (cross-validating
lambda, mtry and nodesize) is skipped under the protocol's no-tuning lock, so the fixed alpha in
lib.config lives on a standardized-y scale.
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

    def fit(self, X_train, y_train):
        A = X_train.to_numpy(dtype=float)
        yn = np.asarray(y_train, dtype=float)

        # y standardized in the fit scope only, which puts the pinned Lasso alpha on glmnet's
        # unit-variance-y scale so it means the same on every dataset. The forest is
        # affine-equivariant in y, so only the penalty is affected.
        self.y_mu_ = float(yn.mean())
        sd = float(yn.std())
        self.y_sd_ = sd if sd > 0.0 else 1.0          # constant-y fold: fall back to a shift only
        yz = (yn - self.y_mu_) / self.y_sd_

        self.lasso_ = Lasso(alpha=self.alpha, max_iter=RERF_LASSO_MAX_ITER)
        self.lasso_.fit(A, yz)
        resid = yz - self.lasso_.predict(A)

        self.rf_ = RandomForestRegressor(
            n_estimators=self.n_estimators, min_samples_leaf=self.min_samples_leaf,
            max_features=max(1, X_train.shape[1] // 3),     # the paper's mtry = max{1, floor(p/3)}
            random_state=self.random_state, n_jobs=1)
        self.rf_.fit(A, resid)

        self._record_train(X_train, y_train)
        return self

    def predict(self, X_eval):
        A = X_eval[self.columns_].to_numpy(dtype=float)
        z = self.lasso_.predict(A) + self.rf_.predict(A)
        return self._finalize(z * self.y_sd_ + self.y_mu_, X_eval.index)
