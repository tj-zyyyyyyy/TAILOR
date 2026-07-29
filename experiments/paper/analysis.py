"""Build the paper deliverable files in results/paper/ from the run tables under runs/.

Idempotent and incremental: each builder writes its file only when its inputs
exist, and consistency checks run before anything is written. Reads the run
dirs, never writes to them.

Usage: python -m experiments.paper.analysis           # build everything available
       python -m experiments.paper.analysis --only table4
"""

import argparse
import json

import numpy as np
import pandas as pd

from experiments.lib.data import CATALOGS, load_raw_numeric, lookup_dataset
from experiments.lib.evaluation.aggregation import real_datasets, safe_ratio
from experiments.paper.config import (
    CANONICAL_RUN,
    INSTR_JSONL,
    K3_RUN,
    K5_RUN,
    PAPER_OUT,
    RUN_K1,
    RUN_K3,
    RUN_K5,
    RUNS_DIR,
    TABLE4_ROWS,
)
from experiments.paper.runlog import note, task
from experiments.paper.stats import bootstrap_indices, holm, ratio_stats, wtl
from experiments.method.config import RULES_DIRS, TABLE_CSV
from experiments.method.gam_rules import REGIMES, SUPPORTS, iter_rule_dicts, iter_rule_docs

GROUPB_CSV = PAPER_OUT / 'groupb_rows.csv'
# k=3 / k=5 appendix full tables (same layout as Table 4): the k-matched run table
# supplies Group A + gam, the k-matched Group B CSV supplies the routed-replacement rows.
GROUPB_CSV_K3 = PAPER_OUT / 'groupb_rows_k3.csv'
GROUPB_CSV_K5 = PAPER_OUT / 'groupb_rows_k5.csv'
# The instrumented canonical variant writes per-(dataset, fold, route) accounting: the only
# record of which feature each fold routed on.

ABLATION_ROWS = (
    # (variant label, run dir under results/paper/runs/)
    ('$k=1$ (default)', CANONICAL_RUN),
    ('$k=3$', K3_RUN),
    ('$k=5$', K5_RUN),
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
    # The headline W/T/L is a measurement rather than an invariant, so it goes to the run log,
    # where drift stays visible without failing an assertion.
    w, t, losses = wtl(ratios(k1, 'gam').to_numpy())
    note('checks', result='pass', gam_wtl=[w, t, losses])
    print(f'  gam ood W/T/L over {len(keys)} datasets: {w}/{t}/{losses}', flush=True)


def _maintable(stored, groupb_csv, out_stub, tag):
    """Assemble a Table-4-style CSV from a k-matched stored table + Group B CSV.

    ``stored`` supplies Group A + the gam row; ``groupb_csv`` supplies the Group B
    routed-replacement rows. Statistics are mean-of-ratios, bootstrap CI, q50/q95, W/T/L and
    raw + Holm Wilcoxon. A row whose model is absent, or that covers fewer than the full set of
    datasets, is emitted as a label-only placeholder.
    """
    n_full = int(stored[stored.model == 'lgbm']['dataset_key'].nunique())
    # A dataset-by-dataset splice reaches the stored table before it covers every dataset, and
    # taking it would shrink the common index of every other row, so incomplete rows are deferred.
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
        src = gb if (gb is not None and model.startswith('ood_repl_')) else stored
        rows.append({'row_label': label, 'model': model, 'group': group,
                     'core': float(src[src.model == model].ratio_core.mean()),
                     'border': float(src[src.model == model].ratio_border.mean()),
                     **ratio_stats(r, idx)})
        if model == 'lgbm':
            # the reference row is not tested against itself
            rows[-1]['p_raw'] = float('nan')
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
    k1 = load_stored(RUN_K1)
    run_checks(k1)
    return _maintable(k1, GROUPB_CSV, 'table4_main', tag='k1')


def build_table_k3():
    return _maintable(load_stored(RUN_K3), GROUPB_CSV_K3, 'table_main_k3', tag='k3')


def build_table_k5():
    return _maintable(load_stored(RUN_K5), GROUPB_CSV_K5, 'table_main_k5', tag='k5')


def _variant_gam_ratios(run):
    path = RUNS_DIR / run / TABLE_CSV
    # A run is complete only once run_benchmark wrote its summary alongside the table
    # (the orchestrator's baseline copy has no summary), so pending runs stay blank.
    if not path.exists() or not (RUNS_DIR / run / 'table_summary.csv').exists():
        return None
    return ratios(load_stored(path), 'gam')


def build_table5():
    rows = []
    for label, run in ABLATION_ROWS:
        r = _variant_gam_ratios(run)
        if r is None:
            rows.append({'variant': label, 'source': run})
            continue
        arr = r.to_numpy()
        rows.append({'variant': label, 'source': run, 'n_datasets': len(arr),
                     **ratio_stats(arr, bootstrap_indices(len(arr)))})
    out = pd.DataFrame(rows)
    out.to_csv(PAPER_OUT / 'table5_ablation.csv', index=False)
    return out


def build_prior_stats():
    rows = []
    for suite in ('uci', 'kaggle'):
        docs = list(iter_rule_docs(RULES_DIRS[suite]))
        # One rule per feature-side: a feature_rules value may hold a per-side map, so plain
        # .values() would yield the side map rather than a rule.
        rules = [r for d in docs for _, _, r in iter_rule_dicts(d)]
        row = {'suite': suite, 'n_datasets': len(docs), 'n_rules': len(rules),
               'confidence_mean': float(np.mean([r['confidence'] for r in rules]))}
        for d in (-1, 0, 1):
            row[f'dir_{d}'] = sum(r['direction'] == d for r in rules)
        for reg in REGIMES:
            row[reg] = sum(r['regime'] == reg for r in rules)
        # Table B2 reports the direction x regime cross-tab, not the two margins: an abstaining
        # rule still carries a regime word, so the margins cannot split 'steady' by direction.
        for d, name in ((1, '+1'), (-1, '-1'), (0, '0')):
            for reg in REGIMES:
                row[f'xtab_{name}_{reg}'] = sum(r['direction'] == d and r['regime'] == reg
                                                for r in rules)
        for sup in SUPPORTS:
            row[f'support_{sup}'] = sum(d['target']['support'] == sup for d in docs)
        rows.append(row)
    total = {k: (sum(r[k] for r in rows) if k not in ('suite', 'confidence_mean')
                 else ('all' if k == 'suite' else float(np.mean([r[k] for r in rows]))))
             for k in rows[0]}
    out = pd.DataFrame(rows + [total])
    out.to_csv(PAPER_OUT / 'tableB2_prior_stats.csv', index=False)
    return out


def _modal_routing_features():
    """{dataset_key: modal routing feature} from the instrumented canonical run, {} if absent.

    The router picks the top-k feature per training fold, so the axis is a per-fold quantity and
    the table reports the modal one. The instrument JSONL is the only place it is recorded, so a
    run without one leaves the column blank.
    """
    if not INSTR_JSONL.exists():
        return {}
    seen = {}
    for line in INSTR_JSONL.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        seen.setdefault(rec['dataset'], []).append(rec['route'])
    return {ds: max(set(feats), key=feats.count) for ds, feats in seen.items()}


def _median(counts):
    """The median of an integer column, exact: an even count keeps its .5 instead of flooring."""
    med = float(counts.median())
    return int(med) if med.is_integer() else med


def _aux_lane_widths(keys):
    """{dataset_key: number of aux source columns that reach the models}.

    Counted before one-hot encoding, so the number is comparable with the continuous count: a
    categorical column counts once however many indicators it expands into. Columns the level
    ceiling drops are excluded, since they reach no model.
    """
    return {key: len(load_raw_numeric(key)[0].attrs['aux_columns']) for key in keys}


def build_datasets_tables():
    k1 = load_stored(RUN_K1)
    lgbm = k1[k1.model == 'lgbm'].set_index('dataset_key')
    gam = ratios(k1, 'gam')
    rules = {d['dataset_key']: d
             for suite in ('uci', 'kaggle') for d in iter_rule_docs(RULES_DIRS[suite])}
    routing = _modal_routing_features()
    aux_widths = _aux_lane_widths(sorted(lgbm.index))
    rows = []
    for key in sorted(lgbm.index):
        suite = 'UCI' if key in CATALOGS['uci'] else 'Kaggle'
        doc = rules.get(key, {})
        rows.append({'dataset_key': key, 'suite': suite,
                     'label': lgbm.loc[key, 'dataset'],
                     'n': int(lgbm.loc[key, 'n_overall']),
                     'p': len(doc.get('feature_rules', {})),
                     'p_aux': aux_widths[key],
                     'target': lookup_dataset(key).get('target_name'),
                     'routing_feature': routing.get(key),
                     'support': doc.get('target', {}).get('support'),
                     'ood_share': float(lgbm.loc[key, 'n_ood'] / lgbm.loc[key, 'n_overall']),
                     'lgbm_ood_over_core': safe_ratio(lgbm.loc[key, 'RMSE_ood'],
                                                      lgbm.loc[key, 'RMSE_core']),
                     'tailor_ratio_ood': float(gam.loc[key])})
    b1 = pd.DataFrame(rows)
    b1.to_csv(PAPER_OUT / 'tableB1_per_dataset.csv', index=False)
    summary = []
    for suite, grp in [('UCI', b1[b1.suite == 'UCI']), ('Kaggle', b1[b1.suite == 'Kaggle']),
                       ('All', b1)]:
        summary.append({'suite': suite, 'n_datasets': len(grp),
                        'n_median': _median(grp.n), 'n_min': int(grp.n.min()),
                        'n_max': int(grp.n.max()), 'p_median': _median(grp.p),
                        'p_min': int(grp.p.min()), 'p_max': int(grp.p.max()),
                        'p_aux_median': _median(grp.p_aux),
                        'p_aux_min': int(grp.p_aux.min()), 'p_aux_max': int(grp.p_aux.max())})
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
