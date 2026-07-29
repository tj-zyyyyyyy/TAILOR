"""sklearn-style shim over the engression package (Shen & Meinshausen, JRSS-B 2025).

engression's own entry point is ``engression(x, y, ...)`` returning an ``Engressor``; it accepts
only torch float32 tensors, requires y with shape (n, 1), has no seed argument, and its
``predict(target='mean')`` is a Monte-Carlo average over sampled noise. This shim gives the
registry the float64-numpy-in / float64-numpy-out contract that ``SklearnBaseline`` expects and
owns everything the package leaves to the caller: dtype, y shape, thread count, and seeding of
BOTH the fit and the (stochastic) prediction.
"""

import os
import warnings

# torch and xgboost bundle distinct OpenMP runtimes, and OpenMP must be pinned to one thread for
# them to coexist. This runs at module import, before the registry factory probes either optional
# dependency, so it precedes any PyTorch OpenMP init and covers predict() as well as fit(). The
# assignment is unconditional rather than `setdefault`: an inherited OMP_NUM_THREADS must not win,
# but a deliberate operator setting is named in a warning rather than silently contradicted.
_prior_omp = os.environ.get('OMP_NUM_THREADS')
if _prior_omp is not None and _prior_omp != '1':
    warnings.warn(
        f"engression: overriding inherited OMP_NUM_THREADS={_prior_omp!r} to '1' to avoid a "
        f"torch/xgboost OpenMP segfault (OMP: Error #179); set OMP_NUM_THREADS=1 in the "
        f"environment to silence this warning.")
os.environ['OMP_NUM_THREADS'] = '1'

import numpy as np

from experiments.lib.config import (
    ENGRESSION_PARAMS,
    ENGRESSION_SAMPLE_SIZE,
    ENGRESSION_TORCH_THREADS,
    RANDOM_STATE,
)


class EngressionEstimator:
    """Fixed-parameter engression regressor: ``fit(X, y)`` / ``predict(X) -> (n,) float64``."""

    def __init__(self, params=None, sample_size=ENGRESSION_SAMPLE_SIZE, seed=RANDOM_STATE):
        self.params = dict(ENGRESSION_PARAMS if params is None else params)
        self.sample_size = int(sample_size)
        self.seed = int(seed)

    @staticmethod
    def _tensor(a):
        import torch
        # torch.tensor (not as_tensor/from_numpy): under pandas 3.0 copy-on-write the incoming
        # buffer can be read-only, which as_tensor would only warn about.
        return torch.tensor(np.ascontiguousarray(a, dtype=np.float32))

    def fit(self, X, y):
        import torch
        from engression import engression
        torch.set_num_threads(ENGRESSION_TORCH_THREADS)
        torch.manual_seed(self.seed)                       # network init + batch order
        y2d = np.asarray(y, dtype=np.float32).reshape(-1, 1)      # the package indexes y.shape[1]
        self.model_ = engression(self._tensor(X), self._tensor(y2d), **self.params)
        return self

    def predict(self, X):
        import torch
        torch.manual_seed(self.seed + 1)                   # predict('mean') samples noise
        out = self.model_.predict(self._tensor(X), target='mean', sample_size=self.sample_size)
        return out.reshape(-1).cpu().numpy().astype(np.float64)
