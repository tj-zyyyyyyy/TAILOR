"""Fail-closed Group-C checkpoint/final-table validation."""

import hashlib
import json
import subprocess

import numpy as np
import pandas as pd
import pytest

import experiments.paper.analysis as analysis
import experiments.paper.groupc as groupc
from experiments.paper.config import GROUPC_MODELS
from experiments.paper.groupc import (
    finalize,
    validate_complete,
    validate_fit_diagnostics,
    validate_preprocessing_diagnostics,
    validate_unit,
)
from experiments.paper.source_identity import relevant_source_tree


def _row(key, model, ratio=1.0):
    return {
        'dataset_key': key,
        'dataset': key.upper(),
        'model': model,
        'n_core': 70,
        'n_border': 20,
        'n_ood': 10,
        'n_overall': 100,
        'RMSE_core': 2.0 * ratio,
        'RMSE_border': 3.0 * ratio,
        'RMSE_ood': 4.0 * ratio,
        'RMSE_overall': 2.5 * ratio,
        'ratio_core': ratio,
        'ratio_border': ratio,
        'ratio_ood': ratio,
        'ratio_overall': ratio,
    }


def _fit_diagnostics(model):
    if model != 'xtrapolation':
        return []
    return [
        {
            'fold': fold,
            'retained_train_rows': 20,
            'route_features': ['x0'],
            'total_local_quadratics': 20,
            'rank_deficient_local_quadratics': 0,
            'rank_counts': [0, 0, 0, 20],
            'rank_tolerance_relative': 3.0 * np.finfo(np.float64).eps,
            'rank_deficient_solver': 'Moore-Penrose minimum-norm',
        }
        for fold in range(5)
    ]


def _preprocessing_diagnostics():
    return [
        {
            'fold': fold,
            'retained_train_rows': 20,
            'numeric_source_columns': ['x0', 'count'],
            'categorical_source_columns': ['group'],
            'continuous_geometry_columns': ['x0'],
            'categorical_fitted_level_counts': {'group': 2},
            'categorical_unknown_evaluation_rows': {'group': 0},
            'categorical_min_frequency': 2,
            'encoded_model_features': 4,
        }
        for fold in range(5)
    ]


def test_xtrapolation_fit_diagnostics_are_complete_and_self_consistent():
    valid = _fit_diagnostics('xtrapolation')
    assert validate_fit_diagnostics('xtrapolation', valid) == valid
    assert validate_fit_diagnostics('rerf', []) == []

    missing_fold = valid[:-1]
    with pytest.raises(RuntimeError, match='per-fold diagnostic'):
        validate_fit_diagnostics('xtrapolation', missing_fold)
    inconsistent = [dict(record) for record in valid]
    inconsistent[2]['rank_deficient_local_quadratics'] = 1
    with pytest.raises(RuntimeError, match='invalid fit diagnostics'):
        validate_fit_diagnostics('xtrapolation', inconsistent)


def test_preprocessing_diagnostics_are_complete_and_self_consistent():
    valid = _preprocessing_diagnostics()
    assert validate_preprocessing_diagnostics(valid) == valid
    with pytest.raises(RuntimeError, match='per-fold diagnostic'):
        validate_preprocessing_diagnostics(valid[:-1])
    invalid = [dict(record) for record in valid]
    invalid[0]['categorical_min_frequency'] = 9
    with pytest.raises(RuntimeError, match='invalid diagnostics'):
        validate_preprocessing_diagnostics(invalid)


def test_unit_requires_fresh_model_and_public_schema():
    stored = pd.Series(_row('d0', 'lgbm'))
    valid = pd.DataFrame([_row('d0', 'lgbm'), _row('d0', 'rerf', 1.2)])
    out = validate_unit(valid, model='rerf', dataset_key='d0', stored_lgbm=stored)
    assert set(out.model) == {'lgbm', 'rerf'}

    with pytest.raises(RuntimeError, match='expected 2 rows'):
        validate_unit(valid.iloc[:1], model='rerf', dataset_key='d0', stored_lgbm=stored)
    # Legacy continuous-only metric values are no longer an admissible identity guard.
    broken = valid.copy()
    broken.loc[broken.model == 'lgbm', 'RMSE_ood'] += 0.01
    assert len(validate_unit(
        broken, model='rerf', dataset_key='d0', stored_lgbm=stored
    )) == 2
    with pytest.raises(RuntimeError, match='lack public columns'):
        validate_unit(
            valid.drop(columns='RMSE_ood'),
            model='rerf',
            dataset_key='d0',
            stored_lgbm=stored,
        )


@pytest.mark.parametrize('damage', ('missing', 'duplicate', 'nan', 'extra'))
def test_complete_table_refuses_partial_or_corrupt_groupc(damage):
    keys = ['d0', 'd1']
    rows = pd.DataFrame([
        _row(key, model, 1.0 if model == 'lgbm' else 1.1)
        for key in keys for model in ('lgbm', *GROUPC_MODELS)
    ])
    if damage == 'missing':
        rows = rows[~((rows.dataset_key == 'd1') & (rows.model == 'rerf'))]
    elif damage == 'duplicate':
        rows = pd.concat([rows, rows.iloc[[0]]], ignore_index=True)
    elif damage == 'nan':
        rows.loc[0, 'RMSE_ood'] = np.nan
    else:
        rows = pd.concat([rows, pd.DataFrame([_row('d2', 'rerf')])], ignore_index=True)
    with pytest.raises(RuntimeError):
        validate_complete(rows, keys)


def test_complete_table_has_exact_common_key_set():
    keys = ['d0', 'd1']
    rows = pd.DataFrame([
        _row(key, model, 1.0 if model == 'lgbm' else 1.1)
        for key in keys for model in ('lgbm', *GROUPC_MODELS)
    ])
    out = validate_complete(rows, keys)
    assert len(out) == 8
    assert out.groupby('model').size().to_dict() == {
        'engression': 2, 'lgbm': 2, 'rerf': 2, 'xtrapolation': 2}


def _clean_artifacts(tmp_path, monkeypatch, keys):
    root = tmp_path / 'root'
    paper = root / 'results' / 'paper'
    paths = {
        'rows': paper / 'groupc_rows.csv',
        'mean': paper / 'groupc_rows_mean.csv',
        'summary': paper / 'groupc_summary.csv',
        'provenance': paper / 'groupc_fit_provenance.jsonl',
        'manifest': paper / 'groupc_manifest.json',
    }
    paper.mkdir(parents=True)
    clean = pd.DataFrame([
        _row(key, model, 1.0 if model == 'lgbm' else 1.1)
        for key in keys for model in ('lgbm', *GROUPC_MODELS)
    ])
    clean.to_csv(paths['rows'], index=False)
    pd.DataFrame({'model': ('lgbm', *GROUPC_MODELS)}).to_csv(paths['mean'], index=False)
    pd.DataFrame({'model': ('lgbm', *GROUPC_MODELS)}).to_csv(paths['summary'], index=False)

    signatures = {
        key: {
            'n': 100,
            'p_raw_model': 3,
            'p_geometry': 1,
            'roles': {'categorical': 1, 'continuous': 1, 'numeric': 1},
            'feature_roles': [
                ['x0', 'continuous'],
                ['count', 'numeric'],
                ['group', 'categorical'],
            ],
            'geometry_columns': ['x0'],
            'sha256': hashlib.sha256(key.encode()).hexdigest(),
        }
        for key in keys
    }
    source_tree = {
        'schema': 1,
        'sha256': hashlib.sha256(b'source').hexdigest(),
        'file_count': 12,
    }
    current_source_tree = source_tree.copy()
    identity = {
        'schema': 2,
        'source': {
            'commit': 'abc123',
            'branch': 'test',
            'relevant_tree': source_tree,
        },
        'dependencies': {'python': 'test'},
        'protocol': {'outer_folds': 5},
        'models': {
            'shared_preprocessing': {},
            **{model: {} for model in GROUPC_MODELS},
        },
        'expected_keys': keys,
    }
    fingerprint = analysis._identity_fingerprint(identity)
    provenance = [
        {
            'schema': 2,
            'fingerprint': fingerprint,
            'dataset_key': key,
            'model': model,
            'data': signatures[key],
            'fit_diagnostics': _fit_diagnostics(model),
            'preprocessing_diagnostics': _preprocessing_diagnostics(),
        }
        for key in keys for model in GROUPC_MODELS
    ]
    paths['provenance'].write_text(
        ''.join(json.dumps(record, sort_keys=True) + '\n' for record in provenance))

    artifact_rows = {
        'rows': len(keys) * (1 + len(GROUPC_MODELS)),
        'mean': 1 + len(GROUPC_MODELS),
        'summary': 1 + len(GROUPC_MODELS),
        'provenance': len(keys) * len(GROUPC_MODELS),
    }
    artifacts = {
        str(paths[name].relative_to(root)): {
            'sha256': hashlib.sha256(paths[name].read_bytes()).hexdigest(),
            'rows': artifact_rows[name],
        }
        for name in artifact_rows
    }
    manifest = {
        'schema': 2,
        'status': 'complete',
        'fingerprint': fingerprint,
        'identity': identity,
        'dataset_count': len(keys),
        'row_counts': {model: len(keys) for model in ('lgbm', *GROUPC_MODELS)},
        'datasets': signatures,
        'artifacts': artifacts,
    }
    paths['manifest'].write_text(json.dumps(manifest))
    monkeypatch.setattr(analysis, 'GROUPC_CSV', paths['rows'])
    monkeypatch.setattr(analysis, 'GROUPC_MEAN_CSV', paths['mean'])
    monkeypatch.setattr(analysis, 'GROUPC_SUMMARY_CSV', paths['summary'])
    monkeypatch.setattr(analysis, 'GROUPC_PROVENANCE', paths['provenance'])
    monkeypatch.setattr(analysis, 'GROUPC_MANIFEST', paths['manifest'])
    monkeypatch.setattr(analysis, 'EXPECTED_DATASETS', len(keys))
    monkeypatch.setattr(
        analysis,
        'relevant_source_tree',
        lambda root: current_source_tree.copy(),
    )
    monkeypatch.setattr(
        analysis,
        'current_dataset_signatures',
        lambda expected_keys: {
            key: signatures[key].copy() for key in expected_keys
        },
    )
    return clean, manifest, paths


def test_analysis_requires_complete_identity_checksums_and_rows(tmp_path, monkeypatch):
    keys = ['d0', 'd1']
    clean, manifest, paths = _clean_artifacts(tmp_path, monkeypatch, keys)

    # Stored Group-C values are intentionally absent/irrelevant; only its LGBM reference is read.
    stored = pd.DataFrame([_row(key, 'lgbm') for key in keys])
    loaded = analysis.load_groupc(stored)
    assert set(loaded.model) == {'lgbm', *GROUPC_MODELS}

    partial = clean[~((clean.dataset_key == 'd1') & (clean.model == 'xtrapolation'))]
    partial.to_csv(paths['rows'], index=False)
    rel = str(paths['rows'].relative_to(paths['rows'].parents[2]))
    manifest['artifacts'][rel]['sha256'] = hashlib.sha256(paths['rows'].read_bytes()).hexdigest()
    paths['manifest'].write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match='artifact row count mismatch'):
        analysis.load_groupc(stored)


def test_analysis_rejects_changed_finalized_dataset_signature(tmp_path, monkeypatch):
    keys = ['d0', 'd1']
    _, manifest, _ = _clean_artifacts(tmp_path, monkeypatch, keys)
    changed = json.loads(json.dumps(manifest['datasets']))
    changed['d1']['feature_roles'][0][1] = 'numeric'
    monkeypatch.setattr(
        analysis,
        'current_dataset_signatures',
        lambda expected_keys: {key: changed[key] for key in expected_keys},
    )
    stored = pd.DataFrame([_row(key, 'lgbm') for key in keys])
    with pytest.raises(RuntimeError, match='data or feature roles changed'):
        analysis.load_groupc(stored)


@pytest.mark.parametrize('artifact_name', ('rows', 'mean', 'summary', 'provenance'))
def test_analysis_verifies_every_declared_artifact_checksum(
    tmp_path,
    monkeypatch,
    artifact_name,
):
    keys = ['d0', 'd1']
    _, _, paths = _clean_artifacts(tmp_path, monkeypatch, keys)
    with paths[artifact_name].open('a') as stream:
        stream.write('\n')
    stored = pd.DataFrame([_row(key, 'lgbm') for key in keys])
    with pytest.raises(RuntimeError, match='artifact checksum mismatch'):
        analysis.load_groupc(stored)


@pytest.mark.parametrize(
    ('damage', 'message'),
    (
        ('status', 'not complete'),
        ('fingerprint', 'fingerprint'),
        ('dataset_count', 'dataset_count'),
        ('row_counts', 'row_counts'),
        ('identity_keys', 'canonical dataset keys'),
        ('source_tree', 'relevant source tree changed'),
    ),
)
def test_analysis_rejects_inconsistent_completion_manifest(
    tmp_path,
    monkeypatch,
    damage,
    message,
):
    keys = ['d0', 'd1']
    _, manifest, paths = _clean_artifacts(tmp_path, monkeypatch, keys)
    if damage == 'status':
        manifest['status'] = 'in_progress'
    elif damage == 'fingerprint':
        manifest['fingerprint'] = '0' * 64
    elif damage == 'dataset_count':
        manifest['dataset_count'] = 1
    elif damage == 'row_counts':
        manifest['row_counts']['rerf'] = 1
    elif damage == 'source_tree':
        manifest['identity']['source']['relevant_tree']['sha256'] = '0' * 64
        manifest['fingerprint'] = analysis._identity_fingerprint(manifest['identity'])
    else:
        manifest['identity']['expected_keys'] = ['d0', 'wrong']
        manifest['fingerprint'] = analysis._identity_fingerprint(manifest['identity'])
    paths['manifest'].write_text(json.dumps(manifest))
    stored = pd.DataFrame([_row(key, 'lgbm') for key in keys])
    with pytest.raises(RuntimeError, match=message):
        analysis.load_groupc(stored)


def test_new_run_marks_old_public_manifest_in_progress(tmp_path, monkeypatch):
    manifest_path = tmp_path / 'groupc_manifest.json'
    manifest_path.write_text(json.dumps({'schema': 1, 'status': 'complete'}))
    monkeypatch.setattr(groupc, 'GROUPC_MANIFEST', manifest_path)
    identity = {'schema': 1, 'expected_keys': ['d0']}
    groupc.mark_in_progress(
        fingerprint='fingerprint',
        identity=identity,
        started_utc='2026-01-01T00:00:00+00:00',
        command=['python', '-m', 'experiments.paper.groupc'],
    )
    marker = json.loads(manifest_path.read_text())
    assert marker['status'] == 'in_progress'
    assert marker['fingerprint'] == 'fingerprint'
    assert marker['identity'] == identity


def test_environment_probe_invalidates_old_manifest_before_full_identity(
    tmp_path,
    monkeypatch,
):
    manifest_path = tmp_path / 'groupc_manifest.json'
    manifest_path.write_text(json.dumps({'schema': 1, 'status': 'complete'}))
    monkeypatch.setattr(groupc, 'GROUPC_MANIFEST', manifest_path)
    groupc.mark_environment_probe(
        source={'commit': 'abc123', 'relevant_tree': {'sha256': 'a' * 64}},
        started_utc='2026-01-01T00:00:00+00:00',
        command=['python', '-m', 'experiments.paper.groupc'],
    )
    marker = json.loads(manifest_path.read_text())
    assert marker['status'] == 'in_progress'
    assert marker['phase'] == 'environment_probe'
    assert marker['source']['commit'] == 'abc123'


def test_relevant_source_tree_ignores_results_but_detects_implementation_changes(tmp_path):
    subprocess.run(['git', 'init', '-q'], cwd=tmp_path, check=True)
    (tmp_path / 'experiments').mkdir()
    (tmp_path / 'experiments' / 'method.py').write_text('VALUE = 1\n')
    (tmp_path / 'third_party' / 'xtrapolation').mkdir(parents=True)
    (tmp_path / 'third_party' / 'xtrapolation' / 'engine.py').write_text('ENGINE = 1\n')
    (tmp_path / 'requirements.txt').write_text('numpy==1\n')
    subprocess.run(
        ['git', 'add', 'experiments', 'third_party', 'requirements.txt'],
        cwd=tmp_path,
        check=True,
    )

    original = relevant_source_tree(tmp_path)
    (tmp_path / 'results').mkdir()
    (tmp_path / 'results' / 'groupc.csv').write_text('generated\n')
    assert relevant_source_tree(tmp_path) == original

    (tmp_path / 'experiments' / 'method.py').write_text('VALUE = 2\n')
    changed = relevant_source_tree(tmp_path)
    assert changed['sha256'] != original['sha256']
    assert changed['file_count'] == original['file_count']


def test_committed_source_rejects_untracked_source_but_allows_generated_outputs(monkeypatch):
    def output_for(status):
        def fake_git(*args):
            if args[0] == 'status':
                return status
            if args[:2] == ('rev-parse', 'HEAD'):
                return 'abc123'
            if args[:2] == ('branch', '--show-current'):
                return 'test-branch'
            raise AssertionError(args)
        return fake_git

    monkeypatch.setattr(groupc, '_git_output', output_for('?? experiments/untracked.py'))
    with pytest.raises(RuntimeError, match='untracked source'):
        groupc.committed_source()

    allowed = str(groupc.GROUPC_CSV.relative_to(groupc.REPO_ROOT))
    monkeypatch.setattr(groupc, '_git_output', output_for(f'?? {allowed}'))
    assert groupc.committed_source() == {'commit': 'abc123', 'branch': 'test-branch'}
    monkeypatch.setattr(groupc, '_git_output', output_for(f' M {allowed}'))
    assert groupc.committed_source() == {'commit': 'abc123', 'branch': 'test-branch'}


def test_finalize_checks_each_checkpoint_against_reloaded_current_data(tmp_path, monkeypatch):
    expected_data = {
        'n': 100,
        'p_raw_model': 3,
        'p_geometry': 1,
        'roles': {'categorical': 1, 'continuous': 1, 'numeric': 1},
        'feature_roles': [
            ['x0', 'continuous'],
            ['count', 'numeric'],
            ['group', 'categorical'],
        ],
        'geometry_columns': ['x0'],
        'sha256': 'a' * 64,
    }
    monkeypatch.setattr(
        groupc,
        'current_dataset_signatures',
        lambda keys: {'d0': expected_data},
    )
    seen = []

    def fake_read_checkpoint(
        run_dir,
        *,
        fingerprint,
        model,
        key,
        stored_lgbm,
        expected_data=None,
    ):
        seen.append((key, model, expected_data))
        rows = pd.DataFrame([
            _row(key, 'lgbm'),
            _row(key, model, 1.1),
        ])
        return rows, {
            'fingerprint': fingerprint,
            'dataset_key': key,
            'model': model,
            'data': expected_data,
            'preprocessing_diagnostics': _preprocessing_diagnostics(),
        }

    monkeypatch.setattr(groupc, '_read_checkpoint', fake_read_checkpoint)
    paper = tmp_path / 'results' / 'paper'
    monkeypatch.setattr(groupc, 'REPO_ROOT', tmp_path)
    monkeypatch.setattr(groupc, 'GROUPC_CSV', paper / 'groupc_rows.csv')
    monkeypatch.setattr(groupc, 'GROUPC_MEAN_CSV', paper / 'groupc_rows_mean.csv')
    monkeypatch.setattr(groupc, 'GROUPC_SUMMARY_CSV', paper / 'groupc_summary.csv')
    monkeypatch.setattr(groupc, 'GROUPC_PROVENANCE', paper / 'groupc_fit_provenance.jsonl')
    monkeypatch.setattr(groupc, 'GROUPC_MANIFEST', paper / 'groupc_manifest.json')

    reference = pd.DataFrame([_row('d0', 'lgbm')]).set_index('dataset_key', drop=False)
    out = finalize(
        run_dir=tmp_path / 'run',
        fingerprint='fingerprint',
        identity={'expected_keys': ['d0']},
        reference=reference,
        expected_keys=['d0'],
        started_utc='2026-01-01T00:00:00+00:00',
        command=['test'],
    )
    assert len(out) == 4
    assert seen == [
        ('d0', model, expected_data)
        for model in GROUPC_MODELS
    ]


def test_only_explicit_compute_shards_may_end_incomplete():
    keys = ['d0', 'd1']
    assert groupc.is_explicit_shard(
        ('engression',), keys, keys, finalize_only=False)
    assert groupc.is_explicit_shard(
        GROUPC_MODELS, ['d0'], keys, finalize_only=False)
    assert not groupc.is_explicit_shard(
        GROUPC_MODELS, keys, keys, finalize_only=False)
    assert not groupc.is_explicit_shard(
        ('engression',), keys, keys, finalize_only=True)


@pytest.mark.parametrize('malformed_source', ('stored', 'groupb'))
def test_maintable_rejects_wrong_same_length_key_sets(
    tmp_path,
    monkeypatch,
    malformed_source,
):
    monkeypatch.setattr(analysis, 'EXPECTED_DATASETS', 2)
    monkeypatch.setattr(analysis, 'PAPER_OUT', tmp_path)
    monkeypatch.setattr(analysis, 'note', lambda *args, **kwargs: None)
    monkeypatch.setattr(analysis, 'TABLE4_ROWS', (
        ('LightGBM', 'lgbm', 'A'),
        ('Ridge', 'ridge', 'A'),
        ('Group B', 'groupb', 'B'),
    ))
    stored = pd.DataFrame([
        _row('d0', 'lgbm'),
        _row('d1', 'lgbm'),
        _row('d0', 'ridge'),
        _row('d2' if malformed_source == 'stored' else 'd1', 'ridge'),
    ])
    groupb_path = tmp_path / 'groupb.csv'
    pd.DataFrame([
        *[_row(key, 'lgbm') for key in ('d0', 'd1')],
        _row('d0', 'groupb'),
        _row('d2' if malformed_source == 'groupb' else 'd1', 'groupb'),
    ]).to_csv(groupb_path, index=False)
    with pytest.raises(RuntimeError, match='unexpected dataset keys'):
        analysis._maintable(stored, groupb_path, 'table', 'test')


def test_appendix_table_never_falls_back_to_legacy_groupc(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, 'EXPECTED_DATASETS', 2)
    monkeypatch.setattr(analysis, 'PAPER_OUT', tmp_path)
    monkeypatch.setattr(analysis, 'note', lambda *args, **kwargs: None)
    monkeypatch.setattr(analysis, 'TABLE4_ROWS', (
        ('LightGBM', 'lgbm', 'A'),
        ('Xtrapolation', 'xtrapolation', 'X'),
    ))
    stored = pd.DataFrame([
        _row(key, model)
        for key in ('d0', 'd1')
        for model in ('lgbm', 'xtrapolation')
    ])
    out = analysis._maintable(
        stored,
        tmp_path / 'missing-groupb.csv',
        'appendix',
        'k3',
        groupc=None,
    ).set_index('model')
    assert np.isnan(out.loc['xtrapolation', 'ood_mean'])
    per_dataset = pd.read_csv(tmp_path / 'appendix_per_dataset.csv')
    assert 'xtrapolation' not in per_dataset.columns


def test_failed_main_table_rebuild_invalidates_stale_figure_inputs(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(analysis, 'PAPER_OUT', tmp_path)
    for name in ('table4_main.csv', 'table4_main_per_dataset.csv'):
        (tmp_path / name).write_text('stale\n')
    monkeypatch.setattr(
        analysis,
        'load_stored',
        lambda path: (_ for _ in ()).throw(RuntimeError('stale protocol')),
    )
    with pytest.raises(RuntimeError, match='stale protocol'):
        analysis.build_table4()
    assert not (tmp_path / 'table4_main.csv').exists()
    assert not (tmp_path / 'table4_main_per_dataset.csv').exists()
