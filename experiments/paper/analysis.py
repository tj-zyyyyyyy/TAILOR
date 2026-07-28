"""Build the paper deliverable files in results/paper/ from stored + rerun CSVs.

Idempotent and incremental: each builder writes its file only when its inputs
exist, and consistency checks run before anything is written. Never touches
results/benchmark_all*.

Usage: python -m experiments.paper.analysis           # build everything available
       python -m experiments.paper.analysis --only table4
"""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from experiments.lib.data import CATALOGS, geometry_columns, load_raw_features
from experiments.lib.evaluation.aggregation import real_datasets
from experiments.paper.config import (
    GROUPC_CSV,
    GROUPC_MANIFEST,
    GROUPC_MEAN_CSV,
    GROUPC_MODELS,
    GROUPC_PROVENANCE,
    GROUPC_SUMMARY_CSV,
    LGBM_CHECK_COLS,
    PAPER_OUT,
    RUNS_DIR,
    STORED_ALL,
    STORED_K3,
    TABLE4_ROWS,
)
from experiments.paper.runlog import note, task
from experiments.paper.source_identity import relevant_source_tree
from experiments.paper.stats import bootstrap_indices, holm, mean_ci, wilcoxon_log, wtl
from experiments.method.config import RULES_DIRS

GROUPB_CSV = PAPER_OUT / 'groupb_rows.csv'
# k=3 / k=5 appendix full tables (same layout as Table 4): the k-matched stored table
# supplies Group A + gam, the k-matched Group B CSV supplies the routed-replacement rows.
GROUPB_CSV_K3 = PAPER_OUT / 'groupb_rows_k3.csv'
GROUPB_CSV_K5 = PAPER_OUT / 'groupb_rows_k5.csv'
K5_STORED = RUNS_DIR / 'k5' / 'table_core_border_ood.csv'
EXPECTED_DATASETS = 50

ABLATION_ROWS = (
    # (variant label, source: 'stored'|'stored_k3'|run-dir name)
    ('$k=1$ (default)', 'stored'),
    ('$k=3$', 'stored_k3'),
    ('$k=5$', 'k5'),
    ('Flat continuation', 'flat'),
    ('Random prior', 'random'),
    ('Identity transform', 'identity'),
    ('No directional veto', 'no_veto'),
    ('Global scope only', 'global_only'),
    ('Border scope only', 'border_only'),
    ('Shallow depths $(0.5, 1)$', 'shallow'),
    ('Deep depths $(0.5, 1, 2, 3, 5)$', 'deep'),
)


def load_stored(path):
    return real_datasets(pd.read_csv(path))


def ratios(df, model, col='ratio_ood'):
    sub = df[df['model'] == model].set_index('dataset_key')[col].sort_index()
    return sub


def run_checks(k1):
    keys = set(k1['dataset_key'].unique())
    assert len(keys) == 50, f'expected 50 datasets, got {len(keys)}'
    uci = set(CATALOGS['uci']) & keys
    kag = set(CATALOGS['kaggle']) & keys
    assert len(uci) == 18 and len(kag) == 32, (len(uci), len(kag))
    gam = k1[k1.model == 'gam']
    assert (gam.ratio_core == 1.0).all() and (gam.ratio_border == 1.0).all()
    assert (k1[k1.model == 'lgbm'].n_ood > 0).all()
    w, t, losses = wtl(ratios(k1, 'gam').to_numpy())
    assert w + t + losses == len(keys)
    note('checks', result='pass', gam_wtl=[w, t, losses])


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _identity_fingerprint(identity):
    encoded = json.dumps(
        identity,
        sort_keys=True,
        separators=(',', ':'),
        default=str,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _artifact_relative(path):
    try:
        return path.relative_to(GROUPC_CSV.parents[2]).as_posix()
    except ValueError as exc:
        raise RuntimeError(f'Group-C artifact is outside the repository root: {path}') from exc


def _jsonl_records(path):
    records = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f'invalid Group-C provenance JSON on line {line_number}') from exc
    return records


def current_dataset_signatures(expected_keys):
    """Lazy bridge keeps table-only analysis imports independent of model libraries."""
    from experiments.paper.groupc import current_dataset_signatures as compute_signatures
    return compute_signatures(expected_keys)


def load_groupc(stored):
    """Load the complete, checksum-verified clean Group-C artifact.

    The mixed canonical table is deliberately not a fallback: a missing, partial, stale, or
    corrupted clean run must stop publication analysis rather than preserve earlier Group-C rows.
    """
    if not GROUPC_MANIFEST.exists():
        raise RuntimeError(
            'clean Group-C artifacts are missing; run python -m experiments.paper.groupc')
    manifest = json.loads(GROUPC_MANIFEST.read_text())
    if manifest.get('schema') != 2:
        raise RuntimeError('Group-C manifest schema is missing or unsupported')
    if manifest.get('status') != 'complete':
        raise RuntimeError('Group-C manifest is not complete')

    stored_ref = stored.loc[stored.model == 'lgbm']
    stored_keys = stored_ref['dataset_key'].astype(str)
    if stored_keys.duplicated().any():
        raise RuntimeError('stored LGBM reference contains duplicate dataset keys')
    expected_keys = sorted(stored_keys)
    if len(expected_keys) != EXPECTED_DATASETS:
        raise RuntimeError(
            f'expected {EXPECTED_DATASETS} stored LGBM datasets, got {len(expected_keys)}')
    expected_models = ('lgbm', *GROUPC_MODELS)

    identity = manifest.get('identity')
    if not isinstance(identity, dict) or identity.get('schema') != 2:
        raise RuntimeError('Group-C manifest has no valid run identity')
    for field in ('source', 'dependencies', 'protocol', 'models'):
        if not isinstance(identity.get(field), dict):
            raise RuntimeError(f'Group-C run identity has no valid {field!r} section')
    if not identity['source'].get('commit'):
        raise RuntimeError('Group-C run identity has no source commit')
    if set(identity['models']) != {'shared_preprocessing', *GROUPC_MODELS}:
        raise RuntimeError('Group-C run identity has the wrong model configuration set')
    recorded_tree = identity['source'].get('relevant_tree')
    if (
        not isinstance(recorded_tree, dict)
        or recorded_tree.get('schema') != 1
        or not isinstance(recorded_tree.get('sha256'), str)
        or len(recorded_tree['sha256']) != 64
        or not isinstance(recorded_tree.get('file_count'), int)
        or recorded_tree['file_count'] <= 0
    ):
        raise RuntimeError('Group-C run identity has no valid relevant-source tree')
    current_tree = relevant_source_tree(GROUPC_CSV.parents[2])
    if recorded_tree != current_tree:
        raise RuntimeError(
            'Group-C results are stale: the relevant source tree changed after evaluation')
    identity_keys = [str(key) for key in identity.get('expected_keys', ())]
    if identity_keys != expected_keys:
        raise RuntimeError('Group-C run identity has the wrong canonical dataset keys')
    fingerprint = manifest.get('fingerprint')
    if not isinstance(fingerprint, str) or fingerprint != _identity_fingerprint(identity):
        raise RuntimeError('Group-C manifest fingerprint does not match its run identity')

    if manifest.get('dataset_count') != len(expected_keys):
        raise RuntimeError('Group-C manifest dataset_count is inconsistent')
    expected_row_counts = {model: len(expected_keys) for model in expected_models}
    if manifest.get('row_counts') != expected_row_counts:
        raise RuntimeError('Group-C manifest row_counts are inconsistent')
    datasets = manifest.get('datasets')
    if not isinstance(datasets, dict) or set(datasets) != set(expected_keys):
        raise RuntimeError('Group-C manifest dataset signatures have the wrong key set')
    for key, signature in datasets.items():
        if (
            not isinstance(signature, dict)
            or not isinstance(signature.get('n'), int)
            or not isinstance(signature.get('p_raw_model'), int)
            or not isinstance(signature.get('p_geometry'), int)
            or signature['n'] <= 0
            or signature['p_raw_model'] <= 0
            or signature['p_geometry'] <= 0
            or signature['p_geometry'] > signature['p_raw_model']
            or not isinstance(signature.get('roles'), dict)
            or not isinstance(signature.get('feature_roles'), list)
            or len(signature['feature_roles']) != signature['p_raw_model']
            or not all(
                isinstance(item, list)
                and len(item) == 2
                and all(isinstance(value, str) for value in item)
                for item in signature['feature_roles']
            )
            or not isinstance(signature.get('geometry_columns'), list)
            or len(signature['geometry_columns']) != signature['p_geometry']
            or not set(signature['geometry_columns']).issubset(
                {item[0] for item in signature['feature_roles']}
            )
            or not isinstance(signature.get('sha256'), str)
            or len(signature['sha256']) != 64
        ):
            raise RuntimeError(f'Group-C manifest has an invalid dataset signature for {key}')
    if current_dataset_signatures(expected_keys) != datasets:
        raise RuntimeError(
            'Group-C results are stale: finalized data or feature roles changed after evaluation')

    artifact_paths = (
        GROUPC_CSV,
        GROUPC_MEAN_CSV,
        GROUPC_SUMMARY_CSV,
        GROUPC_PROVENANCE,
    )
    expected_artifact_rows = {
        _artifact_relative(GROUPC_CSV): len(expected_keys) * len(expected_models),
        _artifact_relative(GROUPC_MEAN_CSV): len(expected_models),
        _artifact_relative(GROUPC_SUMMARY_CSV): len(expected_models),
        _artifact_relative(GROUPC_PROVENANCE): len(expected_keys) * len(GROUPC_MODELS),
    }
    artifacts = manifest.get('artifacts')
    if not isinstance(artifacts, dict) or set(artifacts) != set(expected_artifact_rows):
        raise RuntimeError('Group-C manifest has the wrong artifact set')
    provenance = None
    for path in artifact_paths:
        rel = _artifact_relative(path)
        if not path.is_file():
            raise RuntimeError(f'Group-C artifact is missing: {rel}')
        artifact = artifacts[rel]
        if (
            not isinstance(artifact, dict)
            or artifact.get('sha256') != _sha256(path)
        ):
            raise RuntimeError(f'Group-C artifact checksum mismatch: {rel}')
        if path.suffix == '.csv':
            actual_rows = len(pd.read_csv(path))
        else:
            provenance = _jsonl_records(path)
            actual_rows = len(provenance)
        expected_rows = expected_artifact_rows[rel]
        if artifact.get('rows') != expected_rows or actual_rows != expected_rows:
            raise RuntimeError(
                f'Group-C artifact row count mismatch: {rel} '
                f'({actual_rows}/{expected_rows})')

    expected_targets = {
        (key, model)
        for key in expected_keys
        for model in GROUPC_MODELS
    }
    targets = [(str(record.get('dataset_key')), record.get('model')) for record in provenance]
    if len(set(targets)) != len(targets) or set(targets) != expected_targets:
        raise RuntimeError('Group-C provenance has duplicate or missing dataset/model units')
    from experiments.paper.groupc import (
        validate_fit_diagnostics,
        validate_preprocessing_diagnostics,
    )
    for record in provenance:
        key = str(record['dataset_key'])
        if (
            record.get('schema') != 2
            or record.get('fingerprint') != fingerprint
            or record.get('data') != datasets[key]
        ):
            raise RuntimeError(f'Group-C provenance identity/data mismatch: {key}/{record["model"]}')
        validate_fit_diagnostics(record['model'], record.get('fit_diagnostics'))
        validate_preprocessing_diagnostics(record.get('preprocessing_diagnostics'))

    clean = pd.read_csv(GROUPC_CSV)
    if clean.duplicated(['dataset_key', 'model']).any():
        raise RuntimeError('clean Group-C CSV contains duplicate dataset/model rows')
    if set(clean.model) != set(expected_models):
        raise RuntimeError(
            f'clean Group-C model set {sorted(set(clean.model))} != {sorted(set(expected_models))}')
    numeric = [c for c in clean if c.startswith(('n_', 'RMSE_', 'ratio_'))]
    if not np.isfinite(clean[numeric].to_numpy(dtype=float)).all():
        raise RuntimeError('clean Group-C CSV contains non-finite numeric values')
    for model in expected_models:
        keys = sorted(clean.loc[clean.model == model, 'dataset_key'].astype(str))
        if keys != expected_keys:
            raise RuntimeError(
                f'clean Group-C row {model} has {len(keys)}/{len(expected_keys)} datasets')

    # Independently recheck the fresh reference twin before allowing Group C into paper statistics.
    fresh_ref = clean[clean.model == 'lgbm'].set_index('dataset_key')
    old_ref = stored_ref.set_index('dataset_key')
    for key in expected_keys:
        for column in ('n_core', 'n_border', 'n_ood',
                       'RMSE_core', 'RMSE_border', 'RMSE_ood'):
            if not np.isclose(
                float(fresh_ref.loc[key, column]),
                float(old_ref.loc[key, column]),
                rtol=1e-9,
                atol=0,
                equal_nan=True,
            ):
                raise RuntimeError(f'clean Group-C LGBM identity mismatch: {key}/{column}')
    return clean


def _maintable(stored, groupb_csv, out_stub, tag, groupc=None):
    """Assemble a Table-4-style CSV from explicit, group-specific sources.

    ``stored`` supplies Group A + the gam row; ``groupb_csv`` supplies the Group B
    routed-replacement rows; ``groupc`` supplies Group C exclusively when provided. A partial
    Group-C run is always fatal. Statistics (mean-of-ratios, bootstrap CI, q50/q95, W/T/L,
    raw + Holm Wilcoxon) match ``build_table4`` exactly.
    """
    stored_lgbm = stored[stored.model == 'lgbm']
    lgbm_keys = stored_lgbm['dataset_key'].astype(str)
    if lgbm_keys.duplicated().any():
        raise RuntimeError('stored LGBM reference contains duplicate dataset keys')
    canonical_keys = sorted(lgbm_keys)
    n_full = len(canonical_keys)
    if n_full != EXPECTED_DATASETS:
        raise RuntimeError(f'expected {EXPECTED_DATASETS} canonical datasets, got {n_full}')
    canonical_set = set(canonical_keys)

    # A row spliced dataset-by-dataset is in the stored table before it covers every dataset.
    # Taking it would shrink the common index for EVERY row, so an incomplete row is deferred
    # exactly like an incomplete Group B row rather than silently truncating the table.
    frames = {}
    sources = {}

    def add_frame(source, model, source_name, *, required=False):
        sub = source[source.model == model]
        keys = sub['dataset_key'].astype(str)
        if keys.duplicated().any():
            raise RuntimeError(f'{source_name}/{model} contains duplicate dataset keys')
        key_set = set(keys)
        extra = sorted(key_set - canonical_set)
        if extra:
            raise RuntimeError(f'{source_name}/{model} has unexpected dataset keys: {extra}')
        missing = sorted(canonical_set - key_set)
        if missing:
            if required:
                raise RuntimeError(
                    f'{source_name}/{model} has {len(key_set)}/{n_full} canonical datasets; '
                    f'missing={missing}')
            note(
                out_stub,
                warn=f'{model} has {len(key_set)}/{n_full} datasets in {source_name}; row deferred',
            )
            return
        frame = pd.Series(
            sub['ratio_ood'].to_numpy(dtype=float),
            index=pd.Index(keys, name='dataset_key'),
            name=model,
        ).sort_index()
        if list(frame.index) != canonical_keys:
            raise RuntimeError(f'{source_name}/{model} dataset-key ordering validation failed')
        frames[model] = frame
        sources[model] = source

    for _, m, group in TABLE4_ROWS:
        if group in ('B', 'X'):
            continue
        if m not in set(stored.model):
            continue
        add_frame(stored, m, 'stored table', required=(m == 'lgbm'))
    groupb_models = [name for _, name, group in TABLE4_ROWS if group == 'B']
    gb = None
    if groupb_models:
        if not groupb_csv.exists():
            raise RuntimeError(f'complete Group-B artifact is missing: {groupb_csv}')
        gb = pd.read_csv(groupb_csv)
        if gb.duplicated(['dataset_key', 'model']).any():
            raise RuntimeError('Group-B artifact contains duplicate dataset/model rows')
        groupb_ref = gb[gb.model == 'lgbm'].set_index('dataset_key')
        if sorted(groupb_ref.index.astype(str)) != canonical_keys:
            raise RuntimeError(
                'Group-B artifact has missing or unexpected LGBM dataset keys')
        stored_ref = stored_lgbm.set_index('dataset_key')
        for key in canonical_keys:
            for column in LGBM_CHECK_COLS:
                if not np.isclose(
                    float(groupb_ref.loc[key, column]),
                    float(stored_ref.loc[key, column]),
                    rtol=1e-9,
                    atol=0,
                    equal_nan=True,
                ):
                    raise RuntimeError(
                        f'Group-B LGBM identity mismatch: {key}/{column}')
        for _, name, grp in TABLE4_ROWS:
            if grp != 'B':
                continue
            add_frame(gb, name, str(groupb_csv), required=True)
    if groupc is not None:
        for _, name, group in TABLE4_ROWS:
            if group != 'X':
                continue
            add_frame(groupc, name, 'clean Group-C table', required=True)
    # With no explicit clean Group-C source (the k=3/k=5 appendix builders), Group-C rows remain
    # label-only placeholders. Never fall back to the mixed historical table: those values were
    # not generated by this fail-closed protocol and cannot inherit the k=1 run's provenance.
    common = pd.Index(canonical_keys, name='dataset_key')
    if any(list(frame.index) != canonical_keys for frame in frames.values()):
        raise RuntimeError('table sources do not share the exact canonical dataset key set')
    if len(common) != EXPECTED_DATASETS:
        raise RuntimeError(
            f'table aggregation would use {len(common)}/{EXPECTED_DATASETS} datasets')
    idx = bootstrap_indices(len(common))
    raw_p, rows, per = {}, [], []
    for label, model, group in TABLE4_ROWS:
        if model not in frames:
            rows.append({'row_label': label, 'model': model, 'group': group})
            continue
        r = frames[model].loc[common].to_numpy()
        mean, lo, hi = mean_ci(r, idx)
        w, t, losses = wtl(r)
        src = sources[model]
        rows.append({'row_label': label, 'model': model, 'group': group,
                     'core': float(src[src.model == model].ratio_core.mean()),
                     'border': float(src[src.model == model].ratio_border.mean()),
                     'ood_mean': mean, 'ood_ci_lo': lo, 'ood_ci_hi': hi,
                     'ood_q50': float(np.median(r)), 'ood_q95': float(np.quantile(r, 0.95)),
                     'W': w, 'T': t, 'L': losses,
                     'p_raw': wilcoxon_log(r) if model != 'lgbm' else float('nan')})
        if model != 'lgbm':
            raw_p[model] = rows[-1]['p_raw']
    adj = holm(raw_p)
    for row in rows:
        row['p_holm'] = adj.get(row['model'], float('nan'))
    main = pd.DataFrame(rows)
    main.to_csv(PAPER_OUT / f'{out_stub}.csv', index=False)
    for _, model, _ in TABLE4_ROWS:
        if model in frames:
            per.append(frames[model].rename(model))
    pd.concat(per, axis=1).to_csv(PAPER_OUT / f'{out_stub}_per_dataset.csv')
    note(out_stub, tag=tag, n_common=len(common),
         rows_filled=int(sum('ood_mean' in row for row in rows)))
    return main


def _invalidate_table_outputs(out_stub):
    """Remove derived table inputs before rebuilding so a failed validation cannot look current."""
    for suffix in ('.csv', '_per_dataset.csv'):
        path = PAPER_OUT / f'{out_stub}{suffix}'
        if path.exists():
            path.unlink()


def build_table4():
    _invalidate_table_outputs('table4_main')
    k1 = load_stored(STORED_ALL)
    run_checks(k1)
    return _maintable(k1, GROUPB_CSV, 'table4_main', tag='k1',
                      groupc=load_groupc(k1))


def build_table_k3():
    _invalidate_table_outputs('table_main_k3')
    return _maintable(load_stored(STORED_K3), GROUPB_CSV_K3, 'table_main_k3', tag='k3')


def build_table_k5():
    _invalidate_table_outputs('table_main_k5')
    return _maintable(load_stored(K5_STORED), GROUPB_CSV_K5, 'table_main_k5', tag='k5')


def _variant_gam_ratios(source):
    if source == 'stored':
        return ratios(load_stored(STORED_ALL), 'gam')
    if source == 'stored_k3':
        return ratios(load_stored(STORED_K3), 'gam')
    path = RUNS_DIR / source / 'table_core_border_ood.csv'
    # A run is complete only once run_benchmark wrote its summary alongside the table
    # (the orchestrator's baseline copy has no summary), so pending runs stay blank.
    if not path.exists() or not (RUNS_DIR / source / 'table_summary.csv').exists():
        return None
    return ratios(load_stored(path), 'gam')


def build_table5():
    rows = []
    for label, source in ABLATION_ROWS:
        r = _variant_gam_ratios(source)
        if r is None:
            rows.append({'variant': label, 'source': source})
            continue
        arr = r.to_numpy()
        idx = bootstrap_indices(len(arr))
        mean, lo, hi = mean_ci(arr, idx)
        w, t, losses = wtl(arr)
        rows.append({'variant': label, 'source': source, 'n_datasets': len(arr),
                     'ood_mean': mean, 'ood_ci_lo': lo, 'ood_ci_hi': hi,
                     'ood_q50': float(np.median(arr)), 'ood_q95': float(np.quantile(arr, 0.95)),
                     'W': w, 'T': t, 'L': losses, 'p_raw': wilcoxon_log(arr)})
    out = pd.DataFrame(rows)
    out.to_csv(PAPER_OUT / 'table5_ablation.csv', index=False)
    return out


def build_prior_stats():
    rows = []
    for suite in ('uci', 'kaggle'):
        docs = [json.loads(p.read_text()) for p in sorted(RULES_DIRS[suite].glob('*.json'))]
        rules = [r for d in docs for r in d['feature_rules'].values()]
        row = {'suite': suite, 'n_datasets': len(docs), 'n_rules': len(rules),
               'confidence_mean': float(np.mean([r['confidence'] for r in rules]))}
        for d in (-1, 0, 1):
            row[f'dir_{d}'] = sum(r['direction'] == d for r in rules)
        for reg in ('steady', 'decelerating', 'accelerating', 'turning'):
            row[reg] = sum(r['regime'] == reg for r in rules)
        for sup in ('real', 'lower', 'upper', 'interval'):
            row[f'support_{sup}'] = sum(d['target']['support'] == sup for d in docs)
        rows.append(row)
    total = {k: (sum(r[k] for r in rows) if k not in ('suite', 'confidence_mean')
                 else ('all' if k == 'suite' else float(np.mean([r[k] for r in rows]))))
             for k in rows[0]}
    out = pd.DataFrame(rows + [total])
    out.to_csv(PAPER_OUT / 'tableB2_prior_stats.csv', index=False)
    return out


def build_datasets_tables():
    k1 = load_stored(STORED_ALL)
    # This builder combines benchmark metrics with current feature-role counts. Requiring the
    # clean Group-C identity check prevents current mixed-feature dimensions from being paired
    # with a superseded continuous-only Group-A table.
    load_groupc(k1)
    lgbm = k1[k1.model == 'lgbm'].set_index('dataset_key')
    gam = ratios(k1, 'gam')
    rules = {}
    for suite in ('uci', 'kaggle'):
        for p in RULES_DIRS[suite].glob('*.json'):
            rules[p.stem] = json.loads(p.read_text())
    rows = []
    for key in sorted(lgbm.index):
        suite = 'UCI' if key in CATALOGS['uci'] else 'Kaggle'
        doc = rules.get(key, {})
        X, _ = load_raw_features(key)
        rmse_core = float(lgbm.loc[key, 'RMSE_core'])
        rows.append({'dataset_key': key, 'suite': suite,
                     'label': lgbm.loc[key, 'dataset'],
                     'n': int(lgbm.loc[key, 'n_overall']),
                     'p_raw_model': int(X.shape[1]),
                     'p_continuous_geometry': int(len(geometry_columns(X))),
                     'support': doc.get('target', {}).get('support'),
                     'ood_share': float(lgbm.loc[key, 'n_ood'] / lgbm.loc[key, 'n_overall']),
                     'lgbm_ood_over_core': (float(lgbm.loc[key, 'RMSE_ood'] / rmse_core)
                                            if rmse_core > 0 else float('nan')),
                     'tailor_ratio_ood': float(gam.loc[key])})
    b1 = pd.DataFrame(rows)
    b1.to_csv(PAPER_OUT / 'tableB1_per_dataset.csv', index=False)
    summary = []
    for suite, grp in [('UCI', b1[b1.suite == 'UCI']), ('Kaggle', b1[b1.suite == 'Kaggle']),
                       ('All', b1)]:
        summary.append({'suite': suite, 'n_datasets': len(grp),
                        'n_median': int(grp.n.median()), 'n_min': int(grp.n.min()),
                        'n_max': int(grp.n.max()),
                        'p_raw_model_median': int(grp.p_raw_model.median()),
                        'p_raw_model_min': int(grp.p_raw_model.min()),
                        'p_raw_model_max': int(grp.p_raw_model.max()),
                        'p_geometry_median': int(grp.p_continuous_geometry.median()),
                        'p_geometry_min': int(grp.p_continuous_geometry.min()),
                        'p_geometry_max': int(grp.p_continuous_geometry.max())})
    pd.DataFrame(summary).to_csv(PAPER_OUT / 'table3_datasets.csv', index=False)
    return b1


BUILDERS = {'table4': build_table4, 'table5': build_table5,
            'table3_B1': build_datasets_tables, 'B2': build_prior_stats,
            'table_k3': build_table_k3, 'table_k5': build_table_k5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None)
    args = ap.parse_args()
    for name, fn in BUILDERS.items():
        if args.only and name != args.only:
            continue
        with task('analysis', builder=name):
            fn()


if __name__ == '__main__':
    main()
