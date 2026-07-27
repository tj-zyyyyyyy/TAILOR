"""Pinned independent RegEnRF 1.0.0 black-box adapter."""

import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest

from experiments.lib.config import (
    RERF_GLMNET_VERSION,
    RERF_LAMBDA,
    RERF_MIN_SAMPLES_LEAF,
    RERF_N_ESTIMATORS,
    RERF_REGENRF_VERSION,
    RERF_RANDOMFOREST_VERSION,
)
import experiments.lib.specialists.rerf as rerf_module
from experiments.lib.specialists.rerf import (
    RERFSpecialist,
    rerf_reference_versions,
)

_REPO_ROOT = Path(__file__).parents[1]
_REQUIREMENTS = _REPO_ROOT / 'requirements-rerf.R'

try:
    _VERSIONS = rerf_reference_versions()
except ImportError as exc:
    pytest.skip(str(exc), allow_module_level=True)


def _data(n=120, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({
        'x0': rng.uniform(0, 10, n),
        'x1': rng.uniform(0, 10, n),
        'x2': rng.normal(0, 1, n),
    })
    y = pd.Series(2.0 * X['x0'] + rng.normal(0, 0.3, n), name='y')
    return X, y


def _golden_case(n, p, data_seed):
    rng = np.random.RandomState(data_seed)
    values = rng.normal(size=(n, p))
    coefficients = np.linspace(0.4, 1.3, p)
    y = values @ coefficients + 0.25 * np.sin(1.7 * values[:, 0])
    y += rng.normal(scale=0.08, size=n)
    columns = [f'x{i}' for i in range(p)]
    X = pd.DataFrame(values, columns=columns)
    evaluation = np.vstack([
        values[0],
        values[n // 2],
        values[-1],
        np.linspace(-1.5, 2.0, p),
        np.linspace(2.25, -1.25, p),
    ])
    return X, pd.Series(y, name='y'), pd.DataFrame(evaluation, columns=columns)


def _direct_package_prediction(tmp_path, X, y, X_eval, seed):
    """Independent test oracle: call RegEnRF directly, without the production bridge."""
    train_path = tmp_path / 'train.csv'
    eval_path = tmp_path / 'eval.csv'
    pred_path = tmp_path / 'prediction.csv'
    script_path = tmp_path / 'oracle.R'
    pd.concat([X.reset_index(drop=True), y.reset_index(drop=True)], axis=1).to_csv(
        train_path, index=False)
    X_eval.to_csv(eval_path, index=False)
    script_path.write_text(
        """
args <- commandArgs(trailingOnly = TRUE)
.libPaths(unique(c(args[[5]], .libPaths())))
train <- utils::read.csv(args[[1]], check.names = FALSE)
x <- as.matrix(train[, seq_len(ncol(train) - 1L), drop = FALSE])
y <- as.numeric(train[[ncol(train)]])
xnew <- as.matrix(utils::read.csv(args[[2]], check.names = FALSE))
if (ncol(x) == 1L) {
  x <- cbind(x, .rerf_duplicate = x[, 1L])
  xnew <- cbind(xnew, .rerf_duplicate = xnew[, 1L])
}
set.seed(as.integer(args[[4]]))
fit <- suppressWarnings(RegEnRF::RegEnRF(x = x, y = y, lambda = 0.1))
stopifnot(
  normalizePath(dirname(find.package("RegEnRF"))) ==
    normalizePath(args[[5]])
)
prediction <- as.numeric(stats::predict(fit, newx = xnew))
utils::write.table(
  prediction, args[[3]], sep = ",", row.names = FALSE, col.names = FALSE
)
""".lstrip()
    )
    subprocess.run(
        [
            rerf_module._rscript(),
            '--vanilla',
            str(script_path),
            str(train_path),
            str(eval_path),
            str(pred_path),
            str(seed),
            _VERSIONS['runtime/reference_library'],
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return np.loadtxt(pred_path, delimiter=',', ndmin=1)


def test_reference_versions_are_exactly_pinned_with_recursive_provenance():
    assert _VERSIONS['RegEnRF'] == RERF_REGENRF_VERSION
    assert _VERSIONS['glmnet'] == RERF_GLMNET_VERSION
    assert _VERSIONS['randomForest'] == RERF_RANDOMFOREST_VERSION
    for key in (
        'runtime/platform',
        'runtime/os',
        'runtime/BLAS',
        'runtime/LAPACK',
        'package/RegEnRF/built',
        'package/glmnet/description_sha256',
        'package/randomForest/library',
        'package/Matrix/version',
        'package/RcppEigen/version',
    ):
        assert _VERSIONS[key]
    reference_library = Path(_VERSIONS['runtime/reference_library']).resolve()
    for package in ('RegEnRF', 'glmnet', 'randomForest'):
        package_library = Path(_VERSIONS[f'package/{package}/library']).resolve()
        assert package_library.parent == reference_library


def test_bridge_refuses_global_same_version_fallback(tmp_path):
    missing_library = tmp_path / 'missing-isolated-library'
    env = os.environ.copy()
    env['RERF_R_LIBRARY'] = str(missing_library)
    result = subprocess.run(
        [
            rerf_module._rscript(),
            '--vanilla',
            str(rerf_module._BRIDGE),
            'versions',
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert 'missing completed isolated RegEnRF stack' in result.stderr


def test_bridge_rejects_corrupted_artifact_marker(tmp_path):
    corrupt_library = tmp_path / 'corrupt-isolated-library'
    corrupt_library.mkdir()
    valid_marker = (
        Path(_VERSIONS['runtime/reference_library'])
        / '.groupc-rerf-stack.tsv'
    ).read_text()
    assert '62c1e181' in valid_marker or 'aad33227' in valid_marker
    (corrupt_library / '.groupc-rerf-stack.tsv').write_text(
        valid_marker.replace('f0b23da6', '00000000')
    )

    env = os.environ.copy()
    env['RERF_R_LIBRARY'] = str(corrupt_library)
    result = subprocess.run(
        [
            rerf_module._rscript(),
            '--vanilla',
            str(rerf_module._BRIDGE),
            'versions',
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert 'incompatible R/platform/package artifact provenance' in result.stderr


def test_failed_pinned_archive_does_not_replace_or_accept_prior_library(tmp_path):
    prior_library = tmp_path / 'reference-library'
    prior_library.mkdir()
    sentinel = prior_library / 'prior-stack-sentinel'
    sentinel.write_text('must survive\n')
    archives = tmp_path / 'archives'
    archives.mkdir()
    # The first required artifact has its canonical name but the wrong checksum.
    (archives / 'glmnet_5.0.tar.gz').write_bytes(b'not the pinned archive')

    env = os.environ.copy()
    env['RERF_R_LIBRARY'] = str(prior_library)
    env['RERF_ARCHIVE_DIR'] = str(archives)
    result = subprocess.run(
        [rerf_module._rscript(), '--vanilla', str(_REQUIREMENTS)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert 'checksum' in result.stderr
    assert sentinel.read_text() == 'must survive\n'
    assert not list(tmp_path.glob('reference-library-staging-*'))


def test_fixed_reference_example_configuration():
    assert RERF_LAMBDA == 0.1
    assert RERF_N_ESTIMATORS == 500
    assert RERF_MIN_SAMPLES_LEAF == 5


def test_fit_predict_contract_and_reference_mtry():
    X, y = _data()
    model = RERFSpecialist().fit(X, y)
    pred = model.predict(X.iloc[:11])
    assert model.mtry_ == 1
    assert not model.p1_duplicate_
    assert isinstance(pred, pd.Series)
    assert list(pred.index) == list(X.iloc[:11].index)
    assert np.isfinite(pred.to_numpy(dtype=float)).all()


def test_single_feature_uses_exact_duplicate_transport():
    X, y = _data()
    model = RERFSpecialist().fit(X[['x0']], y)
    assert model.p1_duplicate_
    assert model.transport_feature_count_ == 2
    assert model.mtry_ == 1
    pred = model.predict(X[['x0']].iloc[:5])
    assert np.isfinite(pred.to_numpy(dtype=float)).all()


@pytest.mark.parametrize(
    ('n', 'p', 'data_seed', 'model_seed', 'golden'),
    (
        (
            37,
            1,
            3,
            7,
            [0.720023798587097, 0.527697698774640, -0.518807618131768,
             -0.680112664769277, 0.883884129629386],
        ),
        (
            53,
            3,
            9,
            11,
            [-1.640072752802050, 0.437696977025247, 0.308886717323823,
             2.056837914372260, -0.382425037016948],
        ),
        (
            41,
            5,
            5,
            19,
            [1.989551541370850, 0.438336149200608, -2.422259249630800,
             2.694261044496190, 0.309807835479129],
        ),
    ),
)
def test_golden_multi_seed_and_shape_parity(
    tmp_path,
    n,
    p,
    data_seed,
    model_seed,
    golden,
):
    X, y, X_eval = _golden_case(n, p, data_seed)
    wrapped = (
        RERFSpecialist(random_state=model_seed)
        .fit(X, y)
        .predict(X_eval)
        .to_numpy(dtype=float)
    )
    direct = _direct_package_prediction(tmp_path, X, y, X_eval, model_seed)
    expected = np.asarray(golden)
    assert np.allclose(direct, expected, rtol=1e-12, atol=1e-12)
    assert np.allclose(wrapped, direct, rtol=1e-12, atol=1e-12)


def test_reference_row_is_unclipped_and_extrapolates():
    X, y = _data()
    X_ood = pd.DataFrame({'x0': [400.0], 'x1': [5.0], 'x2': [0.0]})
    pred = RERFSpecialist().fit(X, y).predict(X_ood)
    assert float(pred.iloc[0]) > float(y.max())


def test_determinism_covers_regenrf_random_forest():
    X, y = _data()
    a = RERFSpecialist(random_state=23).fit(X, y).predict(X).to_numpy(dtype=float)
    b = RERFSpecialist(random_state=23).fit(X, y).predict(X).to_numpy(dtype=float)
    assert np.array_equal(a, b)


def test_predict_enforces_pinned_versions_again(monkeypatch):
    X, y = _data(n=40)
    model = RERFSpecialist().fit(X, y)
    monkeypatch.setattr(rerf_module, 'RERF_REGENRF_VERSION', '0.0.0')
    with pytest.raises(RuntimeError, match='RegEnRF version 1.0.0 != required 0.0.0'):
        model.predict(X.iloc[:2])


def test_sample_weights_fail_instead_of_silently_changing_the_method():
    X, y = _data()
    with pytest.raises(ValueError, match='does not define sample weights'):
        RERFSpecialist().fit(X, y, sample_weight=np.ones(len(X)))
