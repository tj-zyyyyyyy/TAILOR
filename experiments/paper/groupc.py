"""Fail-closed clean runner for the three extrapolation-designed Group-C models.

This runner never reads, splices, or preserves a stored Group-C result. The legacy table supplies
only the canonical dataset keys and public column order. Each model/dataset unit is run through the
shared outer-fold pipeline and atomically checkpointed; finalization requires the three fresh
LightGBM twins for a dataset to match one another exactly. Public files are published only when all
three models cover the exact same 50 datasets.

Long runs resume from ``.groupc_runs/<fingerprint>/``. A checkpoint is reusable only under the
same committed source, dependency versions, protocol/configuration, expected keys, and finalized
input-data hash.

Usage:
    python -m experiments.paper.groupc
    python -m experiments.paper.groupc --models engression,rerf
    python -m experiments.paper.groupc --models xtrapolation
    python -m experiments.paper.groupc --finalize-only
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

# Must precede torch/engression/LightGBM initialization; see tests/conftest.py.
os.environ['OMP_NUM_THREADS'] = '1'

import numpy as np
import pandas as pd

from experiments.lib.config import (
    ENGRESSION_PARAMS,
    ENGRESSION_SAMPLE_SIZE,
    ENGRESSION_TORCH_THREADS,
    RANDOM_STATE,
    RERF_GLMNET_VERSION,
    RERF_LAMBDA,
    RERF_MIN_SAMPLES_LEAF,
    RERF_N_ESTIMATORS,
    RERF_REGENRF_VERSION,
    RERF_RANDOMFOREST_VERSION,
)
from experiments.lib.data import (
    CATALOGS,
    feature_roles,
    geometry_columns,
    load_raw_features,
    lookup_dataset,
)
from experiments.lib.evaluation.aggregation import (
    mean_over_datasets,
    real_datasets,
    summary_over_datasets,
)
from experiments.lib.specialists.rerf import rerf_reference_versions
from experiments.lib.preprocessing import CATEGORICAL_MIN_FREQUENCY
from experiments.method.config import (
    CV_SPLITS,
    K_DEFAULT,
    MIN_ROWS,
    Q_BORDER,
    Q_OOD,
    REPO_ROOT,
    XTRA_DERIV,
    XTRA_DIRECTION_BATCH_SIZE,
    XTRA_EXTRA,
    XTRA_ORDERS,
    XTRA_SUPPORT_BATCH_SIZE,
    XTRA_TARGET_BATCH_SIZE,
)
from experiments.method.pipeline import run_xy
from experiments.paper.config import (
    GROUPC_CSV,
    GROUPC_MANIFEST,
    GROUPC_MEAN_CSV,
    GROUPC_MODELS,
    GROUPC_PROVENANCE,
    GROUPC_SUMMARY_CSV,
    STORED_ALL,
)
from experiments.paper.source_identity import relevant_source_tree

os.environ.setdefault('UCI_CACHE_DIR', str(REPO_ROOT / 'datasets' / 'uci'))

SCRATCH_ROOT = REPO_ROOT / '.groupc_runs'
EXPECTED_DATASETS = 50
SCHEMA = 2
_NUMERIC_PREFIXES = ('n_', 'RMSE_', 'ratio_')
_DISTRIBUTIONS = {
    'python': 'Python',
    'numpy': 'numpy',
    'pandas': 'pandas',
    'scikit-learn': 'scikit-learn',
    'scipy': 'scipy',
    'lightgbm': 'lightgbm',
    'ucimlrepo': 'ucimlrepo',
    'engression': 'engression',
    'torch': 'torch',
    'adaXT': 'adaXT',
    'pydantic': 'pydantic',
}


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
    temporary.write_text(text)
    os.replace(temporary, path)


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _git_output(*args: str) -> str:
    result = subprocess.run(
        ['git', *args],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    # Preserve porcelain status' leading status byte (for example ``" M path"``).
    return result.stdout.rstrip()


def _generated_output_paths() -> set[str]:
    """Repository-relative outputs that may exist from the preceding clean Group-C run."""
    return {
        path.relative_to(REPO_ROOT).as_posix()
        for path in (
            GROUPC_CSV,
            GROUPC_MEAN_CSV,
            GROUPC_SUMMARY_CSV,
            GROUPC_MANIFEST,
            GROUPC_PROVENANCE,
        )
    }


def committed_source() -> dict[str, object]:
    """Require committed source, allowing only this runner's generated public artifacts."""
    status = _git_output('status', '--porcelain', '--untracked-files=all')
    allowed = _generated_output_paths()
    dirty = []
    for line in status.splitlines():
        # Porcelain-v1 paths begin at byte 3. All allowlisted paths are simple ASCII paths; a
        # rename/copy ("old -> new") or quoted path is deliberately not allowlisted.
        path = line[3:] if len(line) >= 4 else ''
        if path not in allowed:
            dirty.append(line)
    if dirty:
        raise RuntimeError(
            'Group-C evaluation requires committed source and no untracked source files; '
            'commit or remove these paths first:\n'
            + '\n'.join(dirty))
    return {
        'commit': _git_output('rev-parse', 'HEAD'),
        'branch': _git_output('branch', '--show-current'),
    }


def dependency_versions() -> dict[str, str]:
    versions = {'python': platform.python_version()}
    for key, distribution in _DISTRIBUTIONS.items():
        if key == 'python':
            continue
        try:
            versions[key] = metadata.version(distribution)
        except metadata.PackageNotFoundError as exc:
            raise RuntimeError(f'missing Group-C dependency {distribution!r}') from exc
    versions.update({f'R/{k}': v for k, v in rerf_reference_versions().items()})
    return versions


def fixed_model_configs() -> dict:
    return {
        'shared_preprocessing': {
            'fit_scope': 'retained outer-training rows only',
            'numeric': 'training-median imputation then StandardScaler',
            'categorical': (
                'one-hot; no target encoding; singleton levels pooled on retained training rows; '
                'unknown validation levels use that infrequent bucket when available; '
                f'min_frequency={CATEGORICAL_MIN_FREQUENCY}'
            ),
            'model_features': 'Continuous + Integer + Categorical + Binary',
            'geometry_features': 'Continuous only',
        },
        'engression': {
            'params': ENGRESSION_PARAMS,
            'prediction_sample_size': ENGRESSION_SAMPLE_SIZE,
            'torch_threads': ENGRESSION_TORCH_THREADS,
            'seed': RANDOM_STATE,
            'selection': 'fixed published/default configuration; no tuning',
        },
        'rerf': {
            'engine': 'independent CRAN RegEnRF black box',
            'implementation': 'RegEnRF 1.0.0 by Umberto Minora; not author-released software',
            'lambda': RERF_LAMBDA,
            'lambda_source': (
                'documented RegEnRF 1.0.0 reference-package example; not an author default'
            ),
            'response_scale': 'raw outer-training response, exactly as in the package example',
            'ntree': f'package/randomForest default ({RERF_N_ESTIMATORS}); fit-time verified',
            'nodesize': f'package/randomForest regression default ({RERF_MIN_SAMPLES_LEAF})',
            'mtry': 'randomForest default on the matrix supplied to RegEnRF',
            'single_feature_transport': (
                'when and only when p=1, append one exact duplicate of the informative feature'
            ),
            'numerical_status': (
                'require glmnet jerr=0; fail unexpected fit/predict warnings; allow only the '
                'RegEnRF 1.0.0 raw-y vector/matrix recycling deprecation on R 4.6'
            ),
            'RegEnRF_version': RERF_REGENRF_VERSION,
            'glmnet_version': RERF_GLMNET_VERSION,
            'randomForest_version': RERF_RANDOMFOREST_VERSION,
            'selection': (
                'fixed reference-example lambda + default forest configuration; no tuning; '
                'independent package, not author software or the paper-tuned RERF'
            ),
        },
        'xtrapolation': {
            'pilot': 'outer-fold LightGBM; in-sample support predictions',
            'orders': XTRA_ORDERS,
            'derivative': XTRA_DERIV,
            'extrapolation': XTRA_EXTRA,
            'support': 'all retained outer-training rows',
            'features': (
                'derivatives/Taylor directions on fold.feats (canonical k=1); '
                'every other encoded feature is passed through the author API as '
                'no_xtra_features and may condition both forests, but cannot be extrapolated'
            ),
            'rank_deficient_blocks': (
                'Moore-Penrose minimum-norm least-squares argmin; '
                'rank tolerance = 3*eps(float64)*sigma_max; actual per-fold rank/fallback '
                'counts required in checkpoint provenance'
            ),
            'anchor_ties': (
                'exact current-engine full-row numpy.argsort semantics, including cutoff ties'
            ),
            'streaming_batches': {
                'targets': XTRA_TARGET_BATCH_SIZE,
                'directions': XTRA_DIRECTION_BATCH_SIZE,
                'support': XTRA_SUPPORT_BATCH_SIZE,
            },
            'point_prediction': (
                'Proposition-1 lower/upper midpoint; deliberately not the 2024 code third '
                'channel (forest-weighted median-derivative continuation)'
            ),
            'deployment': 'order-1 bound midpoint on every outer-validation row',
            'selection': (
                'fixed hybrid of the published biomass derivative grid cell and abalone '
                'RF-neighbour speed-up; no tuning'
            ),
            'engine': (
                'January-2026 author engine / adaXT 1.5.1; not the historical adaXT 1.0.0 '
                'forest-weight implementation'
            ),
            'engine_source_commit': 'e02601db4bdec32449948ae0049cce44c498b56a',
            'configuration_source_commit': '3f70e0df2a9836cec45b2e00d30409919574ba54',
        },
    }


def reference_table(path: Path = STORED_ALL) -> tuple[pd.DataFrame, list[str]]:
    stored = real_datasets(pd.read_csv(path))
    ref = stored[stored['model'] == 'lgbm'].copy()
    if len(ref) != EXPECTED_DATASETS or ref['dataset_key'].nunique() != EXPECTED_DATASETS:
        raise RuntimeError(
            f'expected {EXPECTED_DATASETS} unique stored LGBM datasets, '
            f'got {len(ref)} rows/{ref["dataset_key"].nunique()} keys')
    if ref['dataset_key'].duplicated().any():
        raise RuntimeError('stored LGBM reference has duplicate dataset keys')
    keys = sorted(ref['dataset_key'].astype(str))
    uci = set(keys) & set(CATALOGS['uci'])
    kaggle = set(keys) & set(CATALOGS['kaggle'])
    if (len(uci), len(kaggle)) != (18, 32):
        raise RuntimeError(f'expected 18 UCI + 32 Kaggle keys, got {len(uci)} + {len(kaggle)}')
    return ref.set_index('dataset_key', drop=False), keys


def run_identity(
    source: dict[str, object],
    versions: dict[str, str],
    keys: list[str],
) -> tuple[str, dict]:
    payload = {
        'schema': 2,
        'source': source,
        'dependencies': versions,
        'protocol': {
            'outer_folds': CV_SPLITS,
            'routing_k': K_DEFAULT,
            'q_border': Q_BORDER,
            'q_ood': Q_OOD,
            'random_state': RANDOM_STATE,
        },
        'models': fixed_model_configs(),
        'expected_keys': keys,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), default=str).encode()
    return _sha256_bytes(encoded), payload


def dataset_signature(X: pd.DataFrame, y: pd.Series) -> dict[str, object]:
    roles = feature_roles(X)
    digest = hashlib.sha256()
    digest.update(json.dumps(
        {
            'columns': list(X.columns),
            'dtypes': [str(x) for x in X.dtypes],
            'roles': [(column, roles[column]) for column in X.columns],
            'geometry_columns': geometry_columns(X),
            'y_dtype': str(y.dtype),
        },
        sort_keys=True,
    ).encode())
    digest.update(pd.util.hash_pandas_object(X, index=True).to_numpy().tobytes())
    digest.update(pd.util.hash_pandas_object(y, index=True).to_numpy().tobytes())
    return {
        'n': int(len(X)),
        'p_raw_model': int(X.shape[1]),
        'p_geometry': int(len(geometry_columns(X))),
        'roles': {role: int(list(roles.values()).count(role)) for role in sorted(set(roles.values()))},
        'feature_roles': [[column, roles[column]] for column in X.columns],
        'geometry_columns': geometry_columns(X),
        'sha256': digest.hexdigest(),
    }


def current_dataset_signatures(expected_keys: list[str]) -> dict[str, dict[str, object]]:
    """Reload and hash every finalized input; finalization is never checkpoint-only trust."""
    signatures = {}
    for key in expected_keys:
        X, y = load_raw_features(key)
        if len(X) < MIN_ROWS:
            raise RuntimeError(f'{key}: only {len(X)} usable rows (< MIN_ROWS={MIN_ROWS})')
        signatures[key] = dataset_signature(X, y)
    return signatures


def validate_unit(
    rows: pd.DataFrame,
    *,
    model: str,
    dataset_key: str,
    stored_lgbm: pd.Series,
) -> pd.DataFrame:
    """Validate one fresh ``{lgbm, model}`` result; never accept a dropped model row.

    ``stored_lgbm`` supplies only the stable public column order. Its numerical values belong to
    the superseded continuous-only protocol and are deliberately never compared.
    """
    if len(rows) != 2:
        raise RuntimeError(f'{dataset_key}/{model}: expected 2 rows, got {len(rows)}')
    if set(rows['model']) != {'lgbm', model}:
        raise RuntimeError(
            f'{dataset_key}/{model}: expected models {{lgbm, {model}}}, '
            f'got {sorted(set(rows["model"]))}')
    if set(rows['dataset_key'].astype(str)) != {dataset_key}:
        raise RuntimeError(f'{dataset_key}/{model}: wrong dataset key in fresh rows')
    if rows.duplicated(['dataset_key', 'model']).any():
        raise RuntimeError(f'{dataset_key}/{model}: duplicate row')

    numeric = [column for column in rows.columns if column.startswith(_NUMERIC_PREFIXES)]
    values = rows[numeric].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise RuntimeError(f'{dataset_key}/{model}: non-finite metric/count/ratio')

    indexed = rows.set_index('model')
    count_cols = ('n_core', 'n_border', 'n_ood', 'n_overall')
    if (indexed.loc[:, count_cols].to_numpy(dtype=float) <= 0).any():
        raise RuntimeError(f'{dataset_key}/{model}: an evaluation stratum is empty')
    if not np.array_equal(
        indexed.loc['lgbm', count_cols].to_numpy(dtype=float),
        indexed.loc[model, count_cols].to_numpy(dtype=float),
    ):
        raise RuntimeError(f'{dataset_key}/{model}: model/reference sample counts differ')
    if not np.isclose(
        float(indexed.loc[model, 'n_overall']),
        float(indexed.loc[model, ['n_core', 'n_border', 'n_ood']].sum()),
        rtol=0,
        atol=0,
    ):
        raise RuntimeError(f'{dataset_key}/{model}: n_overall is not the stratum sum')

    missing_columns = [column for column in stored_lgbm.index if column not in rows.columns]
    if missing_columns:
        raise RuntimeError(
            f'{dataset_key}/{model}: fresh rows lack public columns {missing_columns}')
    return rows.loc[:, list(stored_lgbm.index)].copy()


def validate_complete(rows: pd.DataFrame, expected_keys: list[str]) -> pd.DataFrame:
    expected_models = ('lgbm', *GROUPC_MODELS)
    if rows.duplicated(['dataset_key', 'model']).any():
        raise RuntimeError('complete Group-C table contains duplicate dataset/model rows')
    if set(rows['model']) != set(expected_models):
        raise RuntimeError(
            f'complete Group-C model set {sorted(set(rows["model"]))} '
            f'!= {sorted(expected_models)}')
    for model in expected_models:
        keys = sorted(rows.loc[rows['model'] == model, 'dataset_key'].astype(str))
        if keys != expected_keys:
            missing = sorted(set(expected_keys) - set(keys))
            extra = sorted(set(keys) - set(expected_keys))
            raise RuntimeError(
                f'{model}: incomplete key set ({len(keys)}/{len(expected_keys)}); '
                f'missing={missing}, extra={extra}')
    numeric = [column for column in rows.columns if column.startswith(_NUMERIC_PREFIXES)]
    if not np.isfinite(rows[numeric].to_numpy(dtype=float)).all():
        raise RuntimeError('complete Group-C table contains non-finite numeric values')
    expected_rows = len(expected_models) * len(expected_keys)
    if len(rows) != expected_rows:
        raise RuntimeError(f'expected {expected_rows} final rows, got {len(rows)}')
    return rows.sort_values(['dataset_key', 'model'], kind='stable').reset_index(drop=True)


def _checkpoint_paths(run_dir: Path, model: str, key: str) -> tuple[Path, Path]:
    base = run_dir / 'checkpoints' / model / key
    return base.with_suffix('.csv'), base.with_suffix('.json')


def validate_fit_diagnostics(model: str, diagnostics: object) -> list[dict]:
    """Require auditable per-fold Xtrapolation rank diagnostics."""
    if model != 'xtrapolation':
        if diagnostics not in (None, []):
            raise RuntimeError(f'{model}: unexpected routed-model fit diagnostics')
        return []
    if not isinstance(diagnostics, list) or len(diagnostics) != CV_SPLITS:
        raise RuntimeError(
            f'xtrapolation: expected {CV_SPLITS} per-fold diagnostic records')
    expected_folds = set(range(CV_SPLITS))
    observed_folds = set()
    validated = []
    for record in diagnostics:
        if not isinstance(record, dict):
            raise RuntimeError('xtrapolation: a fit diagnostic record is not an object')
        fold = record.get('fold')
        n_train = record.get('retained_train_rows')
        routes = record.get('route_features')
        total = record.get('total_local_quadratics')
        deficient = record.get('rank_deficient_local_quadratics')
        ranks = record.get('rank_counts')
        tolerance = record.get('rank_tolerance_relative')
        if (
            type(fold) is not int
            or type(n_train) is not int
            or n_train <= 0
            or not isinstance(routes, list)
            or len(routes) != K_DEFAULT
            or not all(isinstance(feature, str) and feature for feature in routes)
            or type(total) is not int
            or total != n_train * len(routes)
            or type(deficient) is not int
            or deficient < 0
            or deficient > total
            or not isinstance(ranks, list)
            or len(ranks) != 4
            or not all(type(count) is int and count >= 0 for count in ranks)
            or sum(ranks) != total
            or sum(ranks[:3]) != deficient
            or not isinstance(tolerance, (int, float))
            or not np.isfinite(float(tolerance))
            or float(tolerance) <= 0
            or record.get('rank_deficient_solver') != 'Moore-Penrose minimum-norm'
        ):
            raise RuntimeError(
                f'xtrapolation: invalid fit diagnostics for fold {fold!r}: {record!r}')
        observed_folds.add(fold)
        validated.append(record)
    if observed_folds != expected_folds:
        raise RuntimeError(
            f'xtrapolation: diagnostic fold set {sorted(observed_folds)} '
            f'!= {sorted(expected_folds)}')
    return validated


def validate_preprocessing_diagnostics(diagnostics: object) -> list[dict]:
    """Require complete per-fold mixed-feature preprocessing provenance."""
    if not isinstance(diagnostics, list) or len(diagnostics) != CV_SPLITS:
        raise RuntimeError(
            f'preprocessing: expected {CV_SPLITS} per-fold diagnostic records')
    observed_folds = set()
    validated = []
    for record in diagnostics:
        if not isinstance(record, dict):
            raise RuntimeError('preprocessing: a diagnostic record is not an object')
        fold = record.get('fold')
        numeric = record.get('numeric_source_columns')
        categorical = record.get('categorical_source_columns')
        geometry = record.get('continuous_geometry_columns')
        fitted_levels = record.get('categorical_fitted_level_counts')
        unknown_rows = record.get('categorical_unknown_evaluation_rows')
        encoded = record.get('encoded_model_features')
        if (
            type(fold) is not int
            or type(record.get('retained_train_rows')) is not int
            or record['retained_train_rows'] <= 0
            or not all(isinstance(value, list) for value in (numeric, categorical, geometry))
            or not all(isinstance(value, str) for value in numeric + categorical + geometry)
            or not set(geometry).issubset(numeric)
            or set(numeric) & set(categorical)
            or not isinstance(fitted_levels, dict)
            or not isinstance(unknown_rows, dict)
            or set(fitted_levels) != set(categorical)
            or set(unknown_rows) != set(categorical)
            or not all(type(value) is int and value >= 1 for value in fitted_levels.values())
            or not all(type(value) is int and value >= 0 for value in unknown_rows.values())
            or record.get('categorical_min_frequency') != CATEGORICAL_MIN_FREQUENCY
            or type(encoded) is not int
            or encoded <= 0
        ):
            raise RuntimeError(
                f'preprocessing: invalid diagnostics for fold {fold!r}: {record!r}')
        observed_folds.add(fold)
        validated.append(record)
    if observed_folds != set(range(CV_SPLITS)):
        raise RuntimeError(
            f'preprocessing: fold set {sorted(observed_folds)} '
            f'!= {list(range(CV_SPLITS))}')
    return validated


def _write_checkpoint(
    run_dir: Path,
    *,
    fingerprint: str,
    model: str,
    key: str,
    rows: pd.DataFrame,
    data: dict[str, object],
    fit_diagnostics: list[dict],
    preprocessing_diagnostics: list[dict],
    seconds: float,
) -> None:
    csv_path, meta_path = _checkpoint_paths(run_dir, model, key)
    _atomic_csv(csv_path, rows)
    record = {
        'schema': SCHEMA,
        'fingerprint': fingerprint,
        'dataset_key': key,
        'model': model,
        'data': data,
        'fit_diagnostics': validate_fit_diagnostics(model, fit_diagnostics),
        'preprocessing_diagnostics': validate_preprocessing_diagnostics(
            preprocessing_diagnostics),
        'seconds': round(seconds, 3),
        'completed_utc': _utc_now(),
        'rows_sha256': sha256_file(csv_path),
    }
    _atomic_text(meta_path, json.dumps(record, indent=2, sort_keys=True) + '\n')


def _read_checkpoint(
    run_dir: Path,
    *,
    fingerprint: str,
    model: str,
    key: str,
    stored_lgbm: pd.Series,
    expected_data: dict[str, object] | None = None,
) -> tuple[pd.DataFrame, dict]:
    csv_path, meta_path = _checkpoint_paths(run_dir, model, key)
    if not csv_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f'no complete checkpoint for {key}/{model}')
    record = json.loads(meta_path.read_text())
    if record.get('schema') != SCHEMA:
        raise RuntimeError(f'{key}/{model}: checkpoint schema mismatch')
    if record.get('fingerprint') != fingerprint:
        raise RuntimeError(f'{key}/{model}: checkpoint fingerprint mismatch')
    if (record.get('dataset_key'), record.get('model')) != (key, model):
        raise RuntimeError(f'{key}/{model}: checkpoint metadata target mismatch')
    if record.get('rows_sha256') != sha256_file(csv_path):
        raise RuntimeError(f'{key}/{model}: checkpoint checksum mismatch')
    if expected_data is not None and record.get('data') != expected_data:
        raise RuntimeError(f'{key}/{model}: finalized input-data hash changed')
    validate_fit_diagnostics(model, record.get('fit_diagnostics'))
    validate_preprocessing_diagnostics(record.get('preprocessing_diagnostics'))
    rows = validate_unit(
        pd.read_csv(csv_path),
        model=model,
        dataset_key=key,
        stored_lgbm=stored_lgbm,
    )
    return rows, record


def _run_one(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    key: str,
    model: str,
    stored_lgbm: pd.Series,
) -> tuple[pd.DataFrame, list[dict], list[dict]]:
    run_diagnostics: dict[str, list[dict]] = {}
    fresh = run_xy(
        X,
        y,
        dataset_key=key,
        dataset_label=lookup_dataset(key)['label'],
        k=K_DEFAULT,
        q_border=Q_BORDER,
        q_ood=Q_OOD,
        n_splits=CV_SPLITS,
        random_state=RANDOM_STATE,
        only=(model,),
        run_diagnostics=run_diagnostics,
    )
    rows = validate_unit(
        fresh,
        model=model,
        dataset_key=key,
        stored_lgbm=stored_lgbm,
    )
    fit_diagnostics = run_diagnostics.get(model, [])
    preprocessing_diagnostics = run_diagnostics.get('preprocessing', [])
    return (
        rows,
        validate_fit_diagnostics(model, fit_diagnostics),
        validate_preprocessing_diagnostics(preprocessing_diagnostics),
    )


def finalize(
    *,
    run_dir: Path,
    fingerprint: str,
    identity: dict,
    reference: pd.DataFrame,
    expected_keys: list[str],
    started_utc: str,
    command: list[str],
) -> pd.DataFrame:
    final_rows = []
    provenance = []
    data_by_key: dict[str, dict] = {}
    preprocessing_by_key: dict[str, list[dict]] = {}
    current_data = current_dataset_signatures(expected_keys)
    for key in expected_keys:
        lgbm_rows = []
        for model in GROUPC_MODELS:
            rows, record = _read_checkpoint(
                run_dir,
                fingerprint=fingerprint,
                model=model,
                key=key,
                stored_lgbm=reference.loc[key],
                expected_data=current_data[key],
            )
            provenance.append(record)
            if key in data_by_key and data_by_key[key] != record['data']:
                raise RuntimeError(f'{key}: model units used different finalized input data')
            data_by_key[key] = record['data']
            current_preprocessing = validate_preprocessing_diagnostics(
                record.get('preprocessing_diagnostics'))
            if (
                key in preprocessing_by_key
                and preprocessing_by_key[key] != current_preprocessing
            ):
                raise RuntimeError(
                    f'{key}: model units used different fold preprocessing designs')
            preprocessing_by_key[key] = current_preprocessing
            # Keep the model column in the retained Series. With the default ``drop=True``,
            # DataFrame(final_rows) has no ``model`` column and finalization fails before it can
            # validate or publish the complete table.
            indexed = rows.set_index('model', drop=False)
            lgbm_rows.append(indexed.loc['lgbm'])
            final_rows.append(indexed.loc[model])

        # All three units independently refit the same LightGBM folds. Compare every numeric field,
        # not only the stored-table guard subset, before retaining one reference twin.
        first = lgbm_rows[0]
        for other in lgbm_rows[1:]:
            numeric = [c for c in first.index if c.startswith(_NUMERIC_PREFIXES)]
            if not np.allclose(
                first[numeric].to_numpy(dtype=float),
                other[numeric].to_numpy(dtype=float),
                rtol=1e-12,
                atol=0,
                equal_nan=True,
            ):
                raise RuntimeError(f'{key}: fresh LightGBM twins differ between Group-C units')
        final_rows.append(first)

    columns = list(reference.columns)
    frame = pd.DataFrame(final_rows).loc[:, columns]
    frame = validate_complete(frame, expected_keys)
    mean = mean_over_datasets(frame)
    summary = summary_over_datasets(frame)

    _atomic_csv(GROUPC_CSV, frame)
    _atomic_csv(GROUPC_MEAN_CSV, mean)
    _atomic_csv(GROUPC_SUMMARY_CSV, summary)
    provenance_text = ''.join(
        json.dumps(record, sort_keys=True) + '\n'
        for record in sorted(provenance, key=lambda r: (r['dataset_key'], r['model']))
    )
    _atomic_text(GROUPC_PROVENANCE, provenance_text)

    artifacts = {
        path.relative_to(REPO_ROOT).as_posix(): {
            'sha256': sha256_file(path),
            'rows': int(pd.read_csv(path).shape[0]) if path.suffix == '.csv' else len(provenance),
        }
        for path in (GROUPC_CSV, GROUPC_MEAN_CSV, GROUPC_SUMMARY_CSV, GROUPC_PROVENANCE)
    }
    manifest = {
        'schema': SCHEMA,
        'status': 'complete',
        'fingerprint': fingerprint,
        'started_utc': started_utc,
        'completed_utc': _utc_now(),
        'command': command,
        'identity': identity,
        'dataset_count': len(expected_keys),
        'row_counts': {
            model: int((frame['model'] == model).sum())
            for model in ('lgbm', *GROUPC_MODELS)
        },
        'datasets': data_by_key,
        'artifacts': artifacts,
    }
    # Manifest last: analysis treats it as the completion marker and verifies every checksum.
    _atomic_text(GROUPC_MANIFEST, json.dumps(manifest, indent=2, sort_keys=True, default=str) + '\n')
    return frame


def mark_in_progress(
    *,
    fingerprint: str,
    identity: dict,
    started_utc: str,
    command: list[str],
) -> None:
    """Invalidate any older completion marker before the first unit of this identity runs."""
    marker = {
        'schema': SCHEMA,
        'status': 'in_progress',
        'fingerprint': fingerprint,
        'started_utc': started_utc,
        'updated_utc': _utc_now(),
        'command': command,
        'identity': identity,
        'dataset_count': len(identity['expected_keys']),
    }
    _atomic_text(
        GROUPC_MANIFEST,
        json.dumps(marker, indent=2, sort_keys=True, default=str) + '\n',
    )


def mark_environment_probe(
    *,
    source: dict[str, object],
    started_utc: str,
    command: list[str],
) -> None:
    """Invalidate an older completion lease before dependency/data identity probing.

    A dependency failure must not leave a prior ``complete`` marker looking current. This small
    marker is replaced by :func:`mark_in_progress` once the full reproducibility identity exists.
    """
    marker = {
        'schema': SCHEMA,
        'status': 'in_progress',
        'phase': 'environment_probe',
        'started_utc': started_utc,
        'updated_utc': _utc_now(),
        'command': command,
        'source': source,
    }
    _atomic_text(
        GROUPC_MANIFEST,
        json.dumps(marker, indent=2, sort_keys=True, default=str) + '\n',
    )


def is_explicit_shard(
    models: tuple[str, ...],
    selected_keys: list[str],
    expected_keys: list[str],
    *,
    finalize_only: bool,
) -> bool:
    """Only an intentional compute shard may finish successfully before global completion."""
    if finalize_only:
        return False
    return set(models) != set(GROUPC_MODELS) or set(selected_keys) != set(expected_keys)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', default=','.join(GROUPC_MODELS),
                        help='comma-separated shard; public files finalize only after all models')
    parser.add_argument('--datasets', default=None, help='comma-separated dataset shard')
    parser.add_argument('--stored', type=Path, default=STORED_ALL,
                        help='legacy table used only for the canonical 50-key set and public columns')
    parser.add_argument('--rerun', action='store_true',
                        help='recompute selected units, atomically replacing valid checkpoints')
    parser.add_argument('--finalize-only', action='store_true',
                        help='publish from a complete, already validated checkpoint set')
    args = parser.parse_args()

    models = tuple(x for x in args.models.split(',') if x)
    bad_models = sorted(set(models) - set(GROUPC_MODELS))
    if bad_models or not models:
        raise SystemExit(f'--models must be a nonempty subset of {GROUPC_MODELS}; bad={bad_models}')

    source = committed_source()
    source['relevant_tree'] = relevant_source_tree(REPO_ROOT)
    started_utc = _utc_now()
    command = [sys.executable, '-m', 'experiments.paper.groupc', *sys.argv[1:]]
    # Invalidate a previous completion marker before a missing/mismatched R package (or another
    # identity probe) can abort this invocation and accidentally leave stale results publishable.
    mark_environment_probe(source=source, started_utc=started_utc, command=command)

    reference, expected_keys = reference_table(args.stored)
    selected_keys = args.datasets.split(',') if args.datasets else expected_keys
    bad_keys = sorted(set(selected_keys) - set(expected_keys))
    if bad_keys:
        raise SystemExit(f'unknown/noncanonical --datasets keys: {bad_keys}')

    versions = dependency_versions()
    fingerprint, identity = run_identity(source, versions, expected_keys)
    run_dir = SCRATCH_ROOT / fingerprint
    run_dir.mkdir(parents=True, exist_ok=True)
    run_meta_path = run_dir / 'run.json'
    if run_meta_path.exists():
        run_meta = json.loads(run_meta_path.read_text())
        if run_meta.get('fingerprint') != fingerprint:
            raise RuntimeError('scratch run metadata fingerprint mismatch')
    else:
        run_meta = {
            'fingerprint': fingerprint,
            'started_utc': started_utc,
            'identity': identity,
        }
        _atomic_text(run_meta_path, json.dumps(run_meta, indent=2, sort_keys=True, default=str) + '\n')

    # Completion is a lease, not a historical claim: once any new invocation starts, an older
    # complete manifest must no longer authorize publication while this identity is incomplete.
    mark_in_progress(
        fingerprint=fingerprint,
        identity=identity,
        started_utc=run_meta['started_utc'],
        command=command,
    )

    if not args.finalize_only:
        for key in selected_keys:
            X, y = load_raw_features(key)
            if len(X) < MIN_ROWS:
                raise RuntimeError(f'{key}: only {len(X)} usable rows (< MIN_ROWS={MIN_ROWS})')
            data = dataset_signature(X, y)
            for model in models:
                if not args.rerun:
                    try:
                        _read_checkpoint(
                            run_dir,
                            fingerprint=fingerprint,
                            model=model,
                            key=key,
                            stored_lgbm=reference.loc[key],
                            expected_data=data,
                        )
                        print(f'  reuse {key}/{model}', flush=True)
                        continue
                    except FileNotFoundError:
                        pass
                print(f'  run   {key}/{model}', flush=True)
                started = time.monotonic()
                rows, fit_diagnostics, preprocessing_diagnostics = _run_one(
                    X,
                    y,
                    key=key,
                    model=model,
                    stored_lgbm=reference.loc[key],
                )
                _write_checkpoint(
                    run_dir,
                    fingerprint=fingerprint,
                    model=model,
                    key=key,
                    rows=rows,
                    data=data,
                    fit_diagnostics=fit_diagnostics,
                    preprocessing_diagnostics=preprocessing_diagnostics,
                    seconds=time.monotonic() - started,
                )
                print(f'  ok    {key}/{model}', flush=True)

    missing = []
    for key in expected_keys:
        for model in GROUPC_MODELS:
            csv_path, meta_path = _checkpoint_paths(run_dir, model, key)
            if not csv_path.exists() or not meta_path.exists():
                missing.append(f'{key}/{model}')
    if missing:
        message = (
            f'checkpoint set is incomplete ({len(missing)} of '
            f'{len(expected_keys) * len(GROUPC_MODELS)} units missing); '
            'public Group-C artifacts were not written'
        )
        if is_explicit_shard(
            models,
            selected_keys,
            expected_keys,
            finalize_only=args.finalize_only,
        ):
            print(message, flush=True)
            return
        raise RuntimeError(message)

    final = finalize(
        run_dir=run_dir,
        fingerprint=fingerprint,
        identity=identity,
        reference=reference,
        expected_keys=expected_keys,
        started_utc=run_meta['started_utc'],
        command=command,
    )
    print(
        f'wrote fail-closed Group C: {GROUPC_CSV} '
        f'({len(final)} rows; {len(expected_keys)} datasets x 4 models)',
        flush=True,
    )


if __name__ == '__main__':
    main()
