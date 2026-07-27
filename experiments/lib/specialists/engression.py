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

# torch bundles its own OpenMP runtime, distinct from xgboost's; loading both into one process
# segfaults an xgboost fit at the numpy-marshalling step (order-dependent, uncatchable). Every
# model in this benchmark is already pinned single-threaded by protocol, so constraining OpenMP to
# one thread costs nothing semantically. Set at THIS module's import (not lib.config, which every
# run imports) so a run with no torch anywhere in it never has its thread environment touched.
# Module scope, not inside fit(), so predict() and any other torch entry point are covered too. The
# registry factory imports this shim before probing either optional dependency, ensuring the
# variable is set before engression or torch can initialize PyTorch's OpenMP runtime.
#
# Hard assignment, NOT `os.environ.setdefault`: SLURM and many dev shells export
# `OMP_NUM_THREADS` before the process starts, and honoring an inherited value here is exactly
# how the guard fails silently -- measured, `OMP_NUM_THREADS=8` inherited then torch-then-xgboost
# loaded dies with `OMP: Error #179: pthread_mutex_init failed` (SIGSEGV, exit 139), which
# `run_xy`'s `except Exception` cannot catch. An operator who deliberately exported a different
# value is not silently contradicted, though: the prior value is read first and a warning names it.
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
