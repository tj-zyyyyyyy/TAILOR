"""Build the paper deliverable files in results/paper/ from stored + rerun CSVs.

Idempotent and incremental: each builder writes its file only when its inputs
exist, and consistency checks run before anything is written. Never touches
results/benchmark_all*.

Usage: python -m experiments.paper.analysis           # build everything available
       python -m experiments.paper.analysis --only table4
"""

import argparse
import json

import numpy as np
import pandas as pd

from experiments.lib.data import CATALOGS
from experiments.lib.evaluation.aggregation import real_datasets
from experiments.paper.config import (
    PAPER_OUT,
    RUNS_DIR,
    STORED_ALL,
    STORED_K3,
    TABLE4_ROWS,
)
from experiments.paper.runlog import note, task
from experiments.paper.stats import bootstrap_indices, holm, mean_ci, wilcoxon_log, wtl
from experiments.method.config import RULES_DIRS

GROUPB_CSV = PAPER_OUT / 'groupb_rows.csv'
# k=3 / k=5 appendix full tables (same layout as Table 4): the k-matched stored table
# supplies Group A + gam, the k-matched Group B CSV supplies the routed-replacement rows.
GROUPB_CSV_K3 = PAPER_OUT / 'groupb_rows_k3.csv'
GROUPB_CSV_K5 = PAPER_OUT / 'groupb_rows_k5.csv'
K5_STORED = RUNS_DIR / 'k5' / 'table_core_border_ood.csv'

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
    assert (w, t, losses) == (28, 17, 5), f'stored gam W/T/L drifted: {(w, t, losses)}'
    note('checks', result='pass', gam_wtl=[w, t, losses])


def _maintable(stored, groupb_csv, out_stub, tag):
    """Assemble a Table-4-style CSV from a k-matched stored table + Group B CSV.

    ``stored`` supplies Group A + the gam row; ``groupb_csv`` supplies the Group B
    routed-replacement rows. Statistics (mean-of-ratios, bootstrap CI, q50/q95, W/T/L,
    raw + Holm Wilcoxon) match ``build_table4`` exactly. Rows whose model is absent, or
    whose Group B CSV is short of the full dataset set, are emitted as label-only
    placeholders so a partial run still writes a readable table.
    """
    n_full = int(stored[stored.model == 'lgbm']['dataset_key'].nunique())
    # A row spliced dataset-by-dataset is in the stored table before it covers every dataset.
    # Taking it would shrink the common index for EVERY row, so an incomplete row is deferred
    # exactly like an incomplete Group B row rather than silently truncating the table.
    frames = {}
    for _, m, _ in TABLE4_ROWS:
        if m not in set(stored.model):
            continue
        r = ratios(stored, m)
        if len(r) == n_full:
            frames[m] = r
        else:
            note(out_stub, warn=f'{m} has {len(r)}/{n_full} datasets in the stored table; row deferred')
    gb = None
    if groupb_csv.exists():
        gb = pd.read_csv(groupb_csv)
        for _, name, grp in TABLE4_ROWS:
            if grp != 'B':
                continue
            if name in set(gb.model):
                r = ratios(gb, name)
                if len(r) == n_full:
                    frames[name] = r
                else:
                    note(out_stub, warn=f'{name} has {len(r)}/{n_full} datasets; row deferred')
    common = None
    for r in frames.values():
        common = r.index if common is None else common.intersection(r.index)
    idx = bootstrap_indices(len(common))
    raw_p, rows, per = {}, [], []
    for label, model, group in TABLE4_ROWS:
        if model not in frames:
            rows.append({'row_label': label, 'model': model, 'group': group})
            continue
        r = frames[model].loc[common].to_numpy()
        mean, lo, hi = mean_ci(r, idx)
        w, t, losses = wtl(r)
        src = gb if (gb is not None and model.startswith('ood_repl_')) else stored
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


def build_table4():
    k1 = load_stored(STORED_ALL)
    run_checks(k1)
    return _maintable(k1, GROUPB_CSV, 'table4_main', tag='k1')


def build_table_k3():
    return _maintable(load_stored(STORED_K3), GROUPB_CSV_K3, 'table_main_k3', tag='k3')


def build_table_k5():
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
        rmse_core = float(lgbm.loc[key, 'RMSE_core'])
        rows.append({'dataset_key': key, 'suite': suite,
                     'label': lgbm.loc[key, 'dataset'],
                     'n': int(lgbm.loc[key, 'n_overall']),
                     'p': len(doc.get('feature_rules', {})),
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
                        'n_max': int(grp.n.max()), 'p_median': int(grp.p.median()),
                        'p_min': int(grp.p.min()), 'p_max': int(grp.p.max())})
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
