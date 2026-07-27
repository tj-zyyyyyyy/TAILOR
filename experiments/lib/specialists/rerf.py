"""Independent CRAN RegEnRF reference-package adapter.

Zhang, Nettleton and Zhu did not release RERF software. For a reproducible comparison, this row
therefore evaluates the separately authored CRAN ``RegEnRF`` 1.0.0 package as a black box and
labels it accordingly. Every outer fold uses its documented example's fixed ``lambda=0.1`` on
the raw training response, plus the package's ``glmnet`` and ``randomForest`` defaults. There is
no hyperparameter search and no outer-validation response enters fitting.

``RegEnRF`` requires more than one input column. For the benchmark's single-feature datasets we
append one exact duplicate of the informative feature before both fit and predict. This narrow
transport preserves the feature seen by randomForest's default ``mtry``; a zero dummy does not.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from functools import lru_cache

import numpy as np

from experiments.lib.config import (
    RANDOM_STATE,
    RERF_GLMNET_VERSION,
    RERF_LAMBDA,
    RERF_REGENRF_VERSION,
    RERF_RANDOMFOREST_VERSION,
)
from experiments.lib.specialists.base import BaseSpecialist

_BRIDGE = Path(__file__).with_name('rerf_reference.R')
_BRIDGE_SCHEMA = 'regenrf-v1'
_FRAME_COLUMNS = tuple(f'x{i}' for i in range(10_000))


def _rscript() -> str:
    """Resolve Rscript without depending on an interactive shell's PATH."""
    override = os.environ.get('RERF_RSCRIPT')
    candidates = [
        override,
        shutil.which('Rscript'),
        '/Library/Frameworks/R.framework/Resources/bin/Rscript',
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise ImportError(
        'RERF requires Rscript plus R RegEnRF=='
        f'{RERF_REGENRF_VERSION}, glmnet=={RERF_GLMNET_VERSION}, and '
        f'randomForest=={RERF_RANDOMFOREST_VERSION}')


def _run_bridge(*args: object) -> subprocess.CompletedProcess:
    cmd = [_rscript(), '--vanilla', str(_BRIDGE), *(str(arg) for arg in args)]
    try:
        return subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or str(exc)).strip()
        raise RuntimeError(f'RegEnRF reference bridge failed: {detail}') from exc


def _parse_metadata(output: str) -> dict[str, str]:
    """Parse the bridge's dependency-free tab-separated scalar metadata."""
    metadata = {}
    for line in output.splitlines():
        if not line:
            continue
        if '\t' not in line:
            raise ValueError(f'metadata line has no tab separator: {line!r}')
        key, value = line.split('\t', 1)
        if not key or key in metadata:
            raise ValueError(f'invalid or duplicate metadata key: {key!r}')
        metadata[key] = value
    if not metadata:
        raise ValueError('metadata output is empty')
    return metadata


@lru_cache(maxsize=2)
def rerf_reference_versions(*, require_pinned: bool = True) -> dict[str, str]:
    """Return recursive R/runtime provenance and enforce the three source-release pins."""
    try:
        result = _run_bridge('versions')
    except RuntimeError as exc:
        raise ImportError(str(exc)) from exc
    try:
        versions = _parse_metadata(result.stdout)
    except ValueError as exc:
        raise ImportError(
            f'RegEnRF bridge returned invalid version metadata: {result.stdout!r}') from exc
    expected = {
        'RegEnRF': RERF_REGENRF_VERSION,
        'glmnet': RERF_GLMNET_VERSION,
        'randomForest': RERF_RANDOMFOREST_VERSION,
    }
    mismatches = {
        name: (versions.get(name), version)
        for name, version in expected.items()
        if versions.get(name) != version
    }
    if require_pinned and mismatches:
        detail = ', '.join(
            f'{name}={got!r} (need {want!r})'
            for name, (got, want) in mismatches.items()
        )
        raise ImportError(f'RegEnRF reference-package version mismatch: {detail}')
    return versions


def _write_matrix(path: Path, values: np.ndarray) -> None:
    """Write a headered numeric CSV that preserves the p=1 matrix shape in R."""
    import pandas as pd

    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f'expected a 2-D matrix, got shape {arr.shape}')
    if arr.shape[1] == 0:
        raise ValueError('RegEnRF requires at least one feature')
    if arr.shape[1] > len(_FRAME_COLUMNS):
        raise ValueError(f'RegEnRF feature count {arr.shape[1]} exceeds transport limit')
    if not np.isfinite(arr).all():
        raise ValueError('RegEnRF received non-finite features')
    pd.DataFrame(arr, columns=_FRAME_COLUMNS[:arr.shape[1]]).to_csv(path, index=False)


class RERFSpecialist(BaseSpecialist):
    """Fixed, raw-response ``RegEnRF::RegEnRF`` 1.0.0 black-box adapter."""

    name = 'rerf'

    def __init__(
        self,
        lasso_lambda: float = RERF_LAMBDA,
        random_state: int = RANDOM_STATE,
    ):
        self.lasso_lambda = float(lasso_lambda)
        self.random_state = int(random_state)
        if self.lasso_lambda <= 0:
            raise ValueError('RERF lasso_lambda must be positive')
        # Factory-time probing lets the registry treat this external reference package like every
        # other optional dependency. The clean runner turns any missing row into a hard failure.
        self.reference_versions_ = rerf_reference_versions(require_pinned=True)

    def fit(self, X_train, y_train, sample_weight=None):
        if sample_weight is not None:
            raise ValueError('the RegEnRF reference package does not define sample weights')
        A = X_train.to_numpy(dtype=float)
        y = np.asarray(y_train, dtype=float).reshape(-1)
        if A.ndim != 2 or len(A) != len(y):
            raise ValueError('RegEnRF X/y shape mismatch')
        if not np.isfinite(y).all():
            raise ValueError('RegEnRF received a non-finite response')

        self._workdir_ = tempfile.TemporaryDirectory(prefix='regenrf-reference-')
        work = Path(self._workdir_.name)
        x_path = work / 'x_train.csv'
        y_path = work / 'y_train.csv'
        model_path = work / 'model.rds'
        _write_matrix(x_path, A)

        import pandas as pd
        # Raw response is intentional: this is the literal RegEnRF 1.0.0 example procedure.
        pd.DataFrame({'y': y}).to_csv(y_path, index=False)
        _run_bridge(
            'fit',
            x_path,
            y_path,
            model_path,
            self.lasso_lambda,
            self.random_state,
            RERF_REGENRF_VERSION,
            RERF_GLMNET_VERSION,
            RERF_RANDOMFOREST_VERSION,
            _BRIDGE_SCHEMA,
        )
        if not model_path.is_file() or model_path.stat().st_size == 0:
            raise RuntimeError('RegEnRF reference bridge did not produce a fitted model')
        self.model_path_ = model_path
        self.p1_duplicate_ = A.shape[1] == 1
        self.transport_feature_count_ = 2 if self.p1_duplicate_ else A.shape[1]
        self.mtry_ = max(1, self.transport_feature_count_ // 3)
        self._record_train(X_train, y_train)
        return self

    def predict(self, X_eval):
        if not hasattr(self, 'model_path_'):
            raise RuntimeError('RegEnRF must be fitted before predict')
        work = Path(self._workdir_.name)
        x_path = work / 'x_eval.csv'
        pred_path = work / 'pred.csv'
        _write_matrix(x_path, X_eval[self.columns_].to_numpy(dtype=float))
        _run_bridge(
            'predict',
            self.model_path_,
            x_path,
            pred_path,
            RERF_REGENRF_VERSION,
            RERF_GLMNET_VERSION,
            RERF_RANDOMFOREST_VERSION,
            _BRIDGE_SCHEMA,
        )
        pred = np.loadtxt(pred_path, delimiter=',', ndmin=1)
        if pred.shape != (len(X_eval),) or not np.isfinite(pred).all():
            raise RuntimeError(
                f'RegEnRF reference bridge returned invalid predictions: {pred.shape}, '
                f'expected {(len(X_eval),)}')
        return self._finalize(pred, X_eval.index)
