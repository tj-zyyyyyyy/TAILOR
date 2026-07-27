"""Pure-fit baseline registry: name -> zero-arg factory -> fit/predict specialist.

Each baseline is a "pure row" in the benchmark table: fit once on the retained train fold
(core+border, post-drop), predict every val row. No core-preservation, no correction, no
per-dataset tuning — every hyperparameter is a fixed constant in ``lib.config`` (the LGBM
reference is itself untuned, so tuning only the challengers would bias the ratio-to-LGBM).
Baseline predictions are UNCLIPPED, as are the corrector-internal specialists and the ``gam``
row, so every model in the table is compared under the same (empty) prediction envelope.

Adding a baseline = one ``BASELINE_REGISTRY`` entry (imports go INSIDE the factory so a
missing optional dep only fails that row, never this module). Future ablation rows (e.g. a
gam-variant) are just new keys wired through the same ``only``/``--add`` splice path.
``'gam'`` is reserved by the LLM-elicited synthetic-tail row and must never be a key here.

O(n^2)/O(n^3) methods carry a deterministic training-row cap (seeded subsample of the
retained train fold — leak-free).
"""

import math
import zlib

import numpy as np

from experiments.lib.config import (
    CATBOOST_PARAMS,
    ENET_PARAMS,
    GP_MAX_TRAIN_ROWS,
    GP_PARAMS,
    LASSO_PARAMS,
    MLP_PARAMS,
    POLY2_MAX_MATRIX_VALUES,
    POLY2_RIDGE_ALPHA,
    PYGAM_LAM,
    QRF_PARAMS,
    RANDOM_STATE,
    SVR_MAX_TRAIN_ROWS,
    SVR_RBF_PARAMS,
    XGB_PARAMS,
)
from experiments.lib.specialists.base import BaseSpecialist


def cap_rows(X, y, limit, name):
    """Deterministic row-cap subsample (seed = RANDOM_STATE x name; sorted positions)."""
    if limit is None or len(X) <= limit:
        return X, y
    rng = np.random.default_rng(RANDOM_STATE + zlib.crc32(name.encode()))
    positions = np.sort(rng.choice(len(X), size=int(limit), replace=False))
    return X.iloc[positions], y.iloc[positions]


class SklearnBaseline(BaseSpecialist):
    """Generic wrapper: any sklearn-style estimator as an unclipped pure-row baseline.

    ``max_train_rows`` is an int cap or a callable ``n_features -> int`` (for methods whose
    budget depends on the expanded design matrix). ``predict_kwargs`` covers estimators whose
    point prediction needs arguments (e.g. quantile_forest's ``quantiles=0.5``). Fit/predict
    go through ``to_numpy`` — inputs are already imputed + standardized by FoldPreprocessor.
    """

    def __init__(self, name, estimator, max_train_rows=None, predict_kwargs=None):
        self.name = name
        self.estimator = estimator
        self.max_train_rows = max_train_rows
        self.predict_kwargs = dict(predict_kwargs or {})

    def fit(self, X_train, y_train, sample_weight=None):
        limit = self.max_train_rows
        if callable(limit):
            limit = limit(X_train.shape[1])
        X_fit, y_fit = cap_rows(X_train, y_train, limit, self.name)
        self.model_ = self.estimator
        self.model_.fit(X_fit.to_numpy(dtype=float), np.asarray(y_fit, dtype=float))
        self._record_train(X_train, y_train)
        return self

    def predict(self, X_eval):
        raw = self.model_.predict(X_eval[self.columns_].to_numpy(dtype=float),
                                  **self.predict_kwargs)
        return self._finalize(np.asarray(raw, dtype=float).reshape(-1), X_eval.index)


# --- factories (lazy imports: a missing optional dep fails only its own row) ---

def _ridge():
    from experiments.lib.specialists.linear import RidgeSpecialist
    return RidgeSpecialist()


def _lineartree():
    from experiments.lib.specialists.tree import LinearTreeSpecialist
    return LinearTreeSpecialist()


def _xgboost():
    from xgboost import XGBRegressor
    return SklearnBaseline('xgboost', XGBRegressor(**XGB_PARAMS))


def _catboost():
    from catboost import CatBoostRegressor
    return SklearnBaseline('catboost', CatBoostRegressor(**CATBOOST_PARAMS))


def _lasso():
    from sklearn.linear_model import Lasso
    return SklearnBaseline('lasso', Lasso(**LASSO_PARAMS))


def _elastic_net():
    from sklearn.linear_model import ElasticNet
    return SklearnBaseline('elastic_net', ElasticNet(**ENET_PARAMS))


def _poly2():
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures
    est = make_pipeline(PolynomialFeatures(degree=2, include_bias=False),
                        Ridge(alpha=POLY2_RIDGE_ALPHA))

    def cap(n_features):
        expanded = math.comb(n_features + 2, 2) - 1
        return max(250, POLY2_MAX_MATRIX_VALUES // max(expanded, 1))

    return SklearnBaseline('poly2', est, max_train_rows=cap)


def _svr_rbf():
    from sklearn.svm import SVR
    return SklearnBaseline('svr_rbf', SVR(**SVR_RBF_PARAMS),
                           max_train_rows=SVR_MAX_TRAIN_ROWS)


def _gp_rbf():
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    kernel = (ConstantKernel(GP_PARAMS['constant_value'])
              * RBF(length_scale=GP_PARAMS['length_scale'])
              + WhiteKernel(noise_level=GP_PARAMS['noise_level']))
    est = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                   n_restarts_optimizer=GP_PARAMS['n_restarts_optimizer'],
                                   random_state=RANDOM_STATE)
    return SklearnBaseline('gp_rbf', est, max_train_rows=GP_MAX_TRAIN_ROWS)


def _quantile_forest():
    from quantile_forest import RandomForestQuantileRegressor
    return SklearnBaseline('quantile_forest', RandomForestQuantileRegressor(**QRF_PARAMS),
                           predict_kwargs={'quantiles': 0.5})


def _mlp():
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    # Standardize the TARGET inside the fit scope (raw-scale targets, e.g. 1e6 house prices,
    # stall SGD); inputs are already standardized upstream. Leak-free: fit-scope statistics only.
    est = TransformedTargetRegressor(regressor=MLPRegressor(**MLP_PARAMS),
                                     transformer=StandardScaler())
    return SklearnBaseline('mlp', est)


def _pygam():
    from pygam import LinearGAM
    return SklearnBaseline('pygam', LinearGAM(lam=PYGAM_LAM))


def _rerf():
    from experiments.lib.specialists.rerf import RERFSpecialist
    return RERFSpecialist()


def _engression():
    # Import the shim first: it pins OMP_NUM_THREADS before either dependency can initialize
    # PyTorch's OpenMP runtime. A missing dependency must still fail at factory time so callers
    # can drop just this optional row.
    from experiments.lib.specialists.engression import EngressionEstimator
    import engression  # noqa: F401
    import torch       # noqa: F401
    return SklearnBaseline('engression', EngressionEstimator())


# Row name -> factory. 'pygam' (a classical spline GAM baseline) is deliberately NOT 'gam' —
# that name is the LLM-elicited synthetic-tail row.
BASELINE_REGISTRY = {
    'ridge': _ridge,
    'lineartree': _lineartree,
    'xgboost': _xgboost,
    'catboost': _catboost,
    'lasso': _lasso,
    'elastic_net': _elastic_net,
    'poly2': _poly2,
    'svr_rbf': _svr_rbf,
    'gp_rbf': _gp_rbf,
    'quantile_forest': _quantile_forest,
    'mlp': _mlp,
    'pygam': _pygam,
    'rerf': _rerf,
    'engression': _engression,
}
assert 'gam' not in BASELINE_REGISTRY


def make_baseline(name):
    """Instantiate the registered baseline ``name`` (raises KeyError on an unknown name)."""
    return BASELINE_REGISTRY[name]()
