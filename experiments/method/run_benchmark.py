"""benchmark runner: core/border/ood RMSE table over the UCI / Kaggle / combined datasets.

Three modes:
  default        — the full 12-row benchmark (baselines {lgbm, ridge, lineartree} + 8 correction
                   variants + the ``gam`` row) -> <out>/table_core_border_ood.csv. The gam row is
                   included whenever a prior JSON exists for the dataset in the catalog's gam_rules
                   dir (auto-loaded); datasets with no prior fall back to the 11 baseline rows.
                   ``--baselines NAMES`` adds pure-row baselines from the lib.baselines registry
                   (fixed params, unclipped, no tuning) to the fresh run.
  --gam-only DIR — fit ONLY the ``gam`` row (+ its lgbm consistency twin) per dataset and splice
                   it into the existing baseline table at <out>/, rewritten in place. The fresh
                   lgbm row must match the stored one, since the folds and seed are the same.
  --add NAMES    — the same splice mechanism for registry baselines: fit ONLY the named pure-row
                   baselines (+ the lgbm twin) per dataset and splice them onto the stored table at
                   <out>/, so a new baseline lands on the canonical result without re-running the
                   other rows. Also accepts routed rows (currently: xtrapolation), which need the
                   fold + base model and so cannot be fit through --baselines on a fresh run.

--catalog: uci (20 keys, 18 usable), kaggle (36 keys, 34 usable), or all (UCI+Kaggle in ONE
combined table -> results/paper/runs/k1/, the canonical run the paper deliverables are built from).

--sides selects which ends of each routing axis count as beyond-range: both (the default and the
protocol of record) or upper, the one-sided protocol. It moves the STRATA, so each setting scores
every model against a different held-out point set: a run under one cannot be spliced onto a table
built under the other and needs its own --out. Compare ratios within a run, against that run's own
lgbm row. --gam-rules DIR supplies priors to a FRESH run from a directory of their own; --gam-only
is the splice path and reads its priors from its own argument.

Columns: RMSE / n / ratio-to-LGBM for core / border / ood (+ overall).

Run:
  python -m experiments.method.run_benchmark                       # 12-row UCI table
  python -m experiments.method.run_benchmark --catalog all         # 12-row combined UCI+Kaggle table (fresh)
  python -m experiments.method.run_benchmark --catalog all --gam-only   # re-splice ONLY gam into the existing
                                                                #   results/paper/runs/k1/ baseline in place
                                                                #   (auto-merges both suites' gam_rules dirs)
  python -m experiments.method.run_benchmark --gam-only results/uci_rules
  python -m experiments.method.run_benchmark --catalog all --add xgboost,catboost   # splice new baseline rows
  python -m experiments.method.run_benchmark --datasets energy_efficiency,concrete --baselines mlp
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.lib.baselines import BASELINE_REGISTRY
from experiments.lib.data import CATALOGS
from experiments.lib.evaluation.aggregation import (
    mean_over_datasets,
    real_datasets,
    summary_over_datasets,
)
from experiments.method.config import (
    CANONICAL_RUN,
    CV_SPLITS,
    K_DEFAULT,
    LGBM_CHECK_COLS,
    Q_BORDER,
    Q_OOD,
    ROUTED_ROWS,
    RULES_DIRS,
    RUNS_DIR,
    SIDES_CHOICES,
    SIDES_DEFAULT_NAME,
    TABLE_CSV,
)
from experiments.method.gam_rules import load_rules_dir
from experiments.method.pipeline import run_dataset

# Every run lands under the pipeline's runs/ root; the combined suite defaults to the canonical
# run dir the paper deliverables are built from, the single-suite runs to probe dirs of their own.
DEFAULT_OUT = {'uci': RUNS_DIR / 'uci',
               'kaggle': RUNS_DIR / 'kaggle',
               'all': RUNS_DIR / CANONICAL_RUN}
_SUITES = {'uci': ['uci'], 'kaggle': ['kaggle'], 'all': ['uci', 'kaggle']}


def _load_priors(suites):
    """Merge the standard gam-prior dirs that exist for ``suites`` -> (priors, source_paths)."""
    priors, srcs = {}, []
    for s in suites:
        if RULES_DIRS[s].exists():
            priors.update(load_rules_dir(str(RULES_DIRS[s])))
            srcs.append(str(RULES_DIRS[s]))
    return priors, srcs


def _splice_rows(key, fresh, baseline, row_names):
    """Stored baseline rows + the fresh ``row_names`` rows for one dataset (fresh = {lgbm, *rows}).

    Any ``row_names`` rows already in the baseline are dropped first, so the splice is idempotent
    and a fresh row always replaces the stored one. A stored row whose fresh twin is MISSING (e.g. a
    baseline dropped on a missing dep) is kept as stored. The fresh lgbm row is the consistency
    check: same folds/seed/preprocessing, so it must match the stored baseline lgbm row. Only that
    row is re-verified; it pins fold identity and preprocessing, while every other stored row is
    trusted from disk, so re-run the default benchmark after any corrector change.
    """
    fresh_rows = fresh[fresh['model'].isin(row_names)]
    base = baseline[(baseline['dataset_key'] == key)
                    & ~baseline['model'].isin(set(fresh_rows['model']))]
    if base.empty:
        raise ValueError('no baseline rows — run the default benchmark first')
    stored = base[base['model'] == 'lgbm'].iloc[0]
    computed = fresh[fresh['model'] == 'lgbm'].iloc[0]
    for c in LGBM_CHECK_COLS:
        if not np.isclose(float(stored[c]), float(computed[c]), rtol=1e-9, equal_nan=True):
            raise ValueError(f'lgbm {c} mismatch vs the stored baseline '
                             f'({computed[c]:.6g} != {stored[c]:.6g}) — the baseline at --out is '
                             f'stale or was generated with different --k/--q-border/--q-ood/'
                             f'--n-splits; point --out at a full run with matching knobs')
    return pd.concat([base, fresh_rows], ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--k', type=int, default=K_DEFAULT)
    ap.add_argument('--q-border', type=float, default=Q_BORDER)
    ap.add_argument('--q-ood', type=float, default=Q_OOD)
    ap.add_argument('--n-splits', type=int, default=CV_SPLITS)
    ap.add_argument('--sides', choices=tuple(SIDES_CHOICES), default=SIDES_DEFAULT_NAME,
                    help='which ends of each routing axis count as beyond-range. both (default) is '
                         'the protocol of record; upper is the one-sided protocol. The setting MOVES '
                         'THE STRATA for every model, so changing it needs a fresh full run into its '
                         'own --out (the splice modes refuse a table whose per-stratum counts '
                         'disagree with the stored one)')
    ap.add_argument('--datasets', type=str, default=None, help='comma-separated subset of keys')
    ap.add_argument('--catalog', choices=('uci', 'kaggle', 'all'), default='uci',
                    help='dataset suite: uci = the 20-key UCI catalog (18 usable: yacht_hydrodynamics '
                         'and bias_correction_tmax are expected skips), kaggle = the 34-key local '
                         'Kaggle suite (32 usable: house_jenil and pm25_india have no Continuous '
                         'column), all = UCI+Kaggle in ONE combined table '
                         '(results/paper/runs/k1/, the canonical deliverable)')
    ap.add_argument('--out', type=Path, default=None,
                    help='output dir (default: results/paper/runs/[uci|kaggle|k1] per --catalog)')
    ap.add_argument('--gam-only', nargs='?', const='__auto__', default=None, metavar='DIR',
                    help='splice only the gam row into the EXISTING baseline table at <out>/. Give a DIR '
                         'of {key}.json priors, or pass the flag with no value to auto-use the catalog '
                         'standard gam_rules dir(s) (both suites when --catalog all). Writes the '
                         'refreshed table back to <out>/ in place.')
    ap.add_argument('--gam-rules', type=Path, default=None, metavar='DIR',
                    help='fresh-run only: read the gam priors from DIR instead of the catalog '
                         'standard gam_rules dir(s). For prior sets that cannot be spliced, e.g. an '
                         'ablation variant directory or a probe elicitation. Mutually exclusive with '
                         '--gam-only, which is the splice path.')
    ap.add_argument('--baselines', type=str, default=None, metavar='NAMES',
                    help='comma-separated lib.baselines registry rows to add to a fresh full run '
                         f'(available: {", ".join(sorted(BASELINE_REGISTRY))})')
    ap.add_argument('--add', type=str, default=None, metavar='NAMES',
                    help='splice mode: fit ONLY these rows (+ the lgbm consistency twin) per '
                         'dataset and splice them into the EXISTING baseline table at <out>/ in '
                         'place. Accepts registry baselines AND routed rows (currently: '
                         f'{", ".join(sorted(ROUTED_ROWS))}); --baselines (fresh full runs) takes '
                         'registry rows only. Mutually exclusive with --gam-only (use --gam-only '
                         'for the gam row).')
    args = ap.parse_args()
    # A fresh run writes <out>/table_core_border_ood.csv unconditionally and --out defaults to the
    # published directory, so refuse the default location for any knob that changes what the
    # written table IS: the folds, the strata, or the rows and datasets it carries. --datasets
    # counts, since a subset run leaves the deliverable truncated to the keys it processed, MEAN
    # block included, which reads exactly like a complete table. The splice modes are guarded
    # separately, by the LGBM_CHECK_COLS comparison in _splice_rows.
    off_protocol = {name: value for name, value, default in (
        ('--sides', args.sides, SIDES_DEFAULT_NAME), ('--k', args.k, K_DEFAULT),
        ('--q-border', args.q_border, Q_BORDER), ('--q-ood', args.q_ood, Q_OOD),
        ('--n-splits', args.n_splits, CV_SPLITS), ('--datasets', args.datasets, None),
        ('--baselines', args.baselines, None), ('--gam-rules', args.gam_rules, None),
    ) if value != default}
    if args.out is None:
        if off_protocol:
            raise SystemExit(
                'refusing to write an off-protocol run to the published directory '
                f'{DEFAULT_OUT[args.catalog]}: '
                + ', '.join(f'{k}={v!r}' for k, v in sorted(off_protocol.items()))
                + ' differ(s) from the protocol of record. Pass --out DIR to send this run '
                  'somewhere of its own. (To refresh a row ON the published table, use the splice '
                  'modes --add / --gam-only, which verify the stored lgbm row first.)')
        args.out = DEFAULT_OUT[args.catalog]
    add_rows = tuple(args.add.split(',')) if args.add else None
    extra_baselines = tuple(args.baselines.split(',')) if args.baselines else ()
    valid_add = set(BASELINE_REGISTRY) | set(ROUTED_ROWS)
    bad_add = sorted(set(add_rows or ()) - valid_add)
    bad_fresh = sorted(set(extra_baselines) - set(BASELINE_REGISTRY))
    if bad_add or bad_fresh:
        raise SystemExit(f'unknown row(s) {sorted(set(bad_add) | set(bad_fresh))} — --add takes '
                         f'{", ".join(sorted(valid_add))}; --baselines takes registry rows only '
                         f'({", ".join(sorted(BASELINE_REGISTRY))}); the gam row goes via --gam-only')
    if add_rows and args.gam_only is not None:
        raise SystemExit('--add and --gam-only are mutually exclusive (run them as two passes)')
    if args.gam_rules is not None and (args.gam_only is not None or add_rows):
        raise SystemExit('--gam-rules applies to a fresh full run; the splice modes read their '
                         'priors from --gam-only DIR (or reuse stored rows for --add)')
    sides = SIDES_CHOICES[args.sides]
    suites = _SUITES[args.catalog]
    catalog_keys = [k for s in suites for k in CATALOGS[s]]
    keys = args.datasets.split(',') if args.datasets else catalog_keys

    priors = {}
    if args.gam_only is not None:
        if args.gam_only == '__auto__':                   # merge the standard gam_rules dir(s) per suite
            priors, srcs = _load_priors(suites)
            print(f'  gam-only: {len(priors)} priors from {", ".join(srcs)}', flush=True)
        else:
            priors = load_rules_dir(args.gam_only)
    if args.gam_only is not None or add_rows:
        # Splice modes reuse the stored per-dataset baseline rows and rewrite <out>/ in place, so a
        # non-default-knob probe (e.g. --k 3) needs --out pointed at a directory of its own.
        baseline_path = args.out / TABLE_CSV
        if not baseline_path.exists():
            raise SystemExit(f'no baseline table at {baseline_path} — run the default benchmark first: '
                             f'python -m experiments.method.run_benchmark --catalog {args.catalog}')
        baseline = real_datasets(pd.read_csv(baseline_path))
        mtime = datetime.fromtimestamp(baseline_path.stat().st_mtime).isoformat(timespec='seconds')
        print(f'  reusing stored baseline rows/dataset from {baseline_path} (mtime {mtime}); '
              f'only the lgbm row is re-verified per dataset', flush=True)
        print(f'  knobs: k={args.k} q_border={args.q_border} q_ood={args.q_ood} '
              f'n_splits={args.n_splits} sides={sides} — the baseline must come from a full run '
              f'with these same knobs (every dataset is refused otherwise)', flush=True)
        out_dir = args.out
    else:
        # Default run is the full 12-row benchmark: auto-load the gam priors for each suite so the
        # gam row is fitted in the same pass (a dataset with no prior falls back to 11 baseline rows).
        # --gam-rules substitutes a directory of its own for those standard dirs.
        if args.gam_rules is not None:
            priors, src = load_rules_dir(str(args.gam_rules)), str(args.gam_rules)
        else:
            priors, srcs = _load_priors(suites)
            src = ", ".join(srcs)      # only the dirs that actually existed and were read
        baseline, out_dir = None, args.out
        print(f'  default run: {len(priors)} gam priors loaded ({src}); '
              f'gam row included where a prior exists', flush=True)

    tables = []
    knobs = dict(k=args.k, q_border=args.q_border, q_ood=args.q_ood, n_splits=args.n_splits,
                 sides=sides)
    for key in keys:
        try:
            if args.gam_only is not None:
                if key not in priors:
                    print(f'  skip {key}: no prior JSON', flush=True)
                    continue
                fresh = run_dataset(key, **knobs, gam_prior=priors[key], only=('gam',))
                tables.append(_splice_rows(key, fresh, baseline, ('gam',)))
            elif add_rows:
                fresh = run_dataset(key, **knobs, only=add_rows)
                tables.append(_splice_rows(key, fresh, baseline, add_rows))
            else:
                tables.append(run_dataset(key, **knobs, extra_baselines=extra_baselines,
                                          gam_prior=priors.get(key)))
            print(f'  ok   {key}', flush=True)
        except Exception as exc:  # noqa: BLE001  (skip + log; never crash the batch)
            print(f'  skip {key}: {exc}', flush=True)

    if not tables:
        print('no datasets succeeded.')
        return

    per_ds = pd.concat(tables, ignore_index=True)
    if baseline is not None:
        # Splice modes refresh rows in place, so baseline datasets NOT processed in this invocation
        # (subset --datasets runs, per-dataset failures) keep their stored rows instead of being
        # dropped from the rewritten table.
        untouched = baseline[~baseline['dataset_key'].isin(set(per_ds['dataset_key']))]
        if len(untouched):
            print(f'  keeping {untouched["dataset_key"].nunique()} unprocessed baseline '
                  f'dataset(s) from the stored table', flush=True)
            per_ds = pd.concat([untouched, per_ds], ignore_index=True)
    mean = mean_over_datasets(per_ds)
    full = pd.concat([per_ds, mean], ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    full.to_csv(out_dir / TABLE_CSV, index=False)
    mean.to_csv(out_dir / TABLE_CSV.replace('.csv', '_mean.csv'), index=False)
    summary = summary_over_datasets(per_ds)
    summary.to_csv(out_dir / 'table_summary.csv', index=False)

    pd.set_option('display.width', 240, 'display.max_columns', None)
    print('\n=== HEADLINE: median ratio-to-LGBM + ood win/tie/loss + Wilcoxon ===')
    print(summary.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    show = ['model', 'RMSE_core', 'RMSE_border', 'RMSE_ood', 'ratio_border', 'ratio_ood']
    print('\n=== mean over datasets (secondary; RMSE mean is scale-dominated) ===')
    print(mean[show].to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    print(f'\nwrote {out_dir}/{TABLE_CSV} (+ _mean, + table_summary.csv)')


if __name__ == '__main__':
    main()
