"""Orchestrate every benchmark run the paper reads, into results/paper/runs/<name>/.

Two kinds of run:

- Full runs (``FULL_RUNS``) fit a whole table from scratch: a fresh default pass that also carries
  the registry baselines that run's tables report, then an ``--add`` pass for the rows that need the
  fold and base model, or an optional dependency, and so cannot ride the fresh pass. The canonical
  ``k1`` run is the table the paper's main results come from; ``k3`` and ``k5`` are the routing
  appendix; ``one_sided`` holds out one end instead of two, so it scores a smaller held-out set and
  is read against its own run's lgbm row, not cell-to-cell against the canonical one.
- Variants (``VARIANTS``) are gam-only splices: each copies the canonical table into its own run
  dir, sets the variant's env, and shells run_benchmark. Splice mode edits the table at --out in
  place and re-verifies the lgbm row, so the copy keeps the staleness guard while leaving the
  canonical dir alone.

A bare sweep runs everything except the canonical k=1 and k=3 tables, which ship in the repository
and are the ground every other row is read against; name them explicitly to refit them. Runs are
independent, so several can go in parallel with --only <name> from separate shells.

Usage: python -m experiments.paper.runs                 # the default sweep
       python -m experiments.paper.runs --only flat
       python -m experiments.paper.runs --only k1       # refit the canonical table
       python -m experiments.paper.runs --list
"""

import argparse
import os
import shutil
import subprocess
import sys

from experiments.paper.config import CANONICAL_RUN, INSTR_JSONL, K3_RUN, K5_RUN, PAPER_OUT, RUNS_DIR
from experiments.paper.runlog import task
from experiments.method.config import REPO_ROOT, TABLE_CSV

# Offline UCI loads, so concurrent runs read the local cache instead of refetching.
os.environ.setdefault('UCI_CACHE_DIR', str(REPO_ROOT / 'datasets' / 'uci'))

# variant -> (rules_dir or None for canonical priors, env overrides, extra CLI args)
VARIANTS = {
    'canonical': (None, {'TAILOR_INSTRUMENT': str(INSTR_JSONL)}, []),
    'flat': (None, {'TAILOR_ABLATION': 'flat'}, []),
    'random': (str(PAPER_OUT / 'rules_random'), {}, []),
    'identity': (str(PAPER_OUT / 'rules_identity'), {}, []),
    'no_veto': (None, {'TAILOR_ABLATION': 'no_veto'}, []),
    'global_only': (None, {'TAILOR_ABLATION': 'global_only'}, []),
    'border_only': (None, {'TAILOR_ABLATION': 'border_only'}, []),
    'shallow': (None, {'TAILOR_DEPTHS': '0.5,1'}, []),
    'deep': (None, {'TAILOR_DEPTHS': '0.5,1,2,3,5'}, []),
}

# Registry rows a full run carries beyond the default 12. k=1 and k=3 report the whole registry
# (the main table plus the appendix baselines); k=5 and the one-sided probe report the main-table
# models only, so they fit those alone.
FULL_REGISTRY = 'xgboost,catboost,lasso,elastic_net,poly2,svr_rbf,gp_rbf,quantile_forest,mlp,pygam'
MAIN_REGISTRY = 'xgboost,catboost,gp_rbf,mlp,poly2'
# Second pass: xtrapolation is a routed row, which --baselines does not take, and rerf and
# engression each rest on an optional dependency, so splicing them separately lets a missing one
# drop its own row instead of costing the whole fresh run.
SPLICED_ROWS = 'rerf,engression,xtrapolation'
# name -> (knobs that move the folds or the strata, registry rows for the fresh pass)
FULL_RUNS = {
    CANONICAL_RUN: ([], FULL_REGISTRY),
    K3_RUN: (['--k', '3'], FULL_REGISTRY),
    K5_RUN: (['--k', '5'], MAIN_REGISTRY),
    'one_sided': (['--sides', 'upper'], MAIN_REGISTRY),
}
# k=1 and k=3 ship in the repository, and every variant splices onto a copy of the k=1 table, so a
# bare sweep leaves them alone rather than refitting the ground it stands on. Both stay available
# by name.
SHIPPED_RUNS = (CANONICAL_RUN, K3_RUN)
ALL_RUNS = tuple(FULL_RUNS) + tuple(VARIANTS)
DEFAULT_SWEEP = tuple(name for name in ALL_RUNS if name not in SHIPPED_RUNS)


def _benchmark(*args):
    return [sys.executable, '-m', 'experiments.method.run_benchmark', '--catalog', 'all', *args]


def run_variant(name, datasets=None):
    out_dir = RUNS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    subset = ['--datasets', datasets] if datasets else []
    if name in FULL_RUNS:
        knobs, registry = FULL_RUNS[name]
        # Both passes carry the knobs: the splice re-verifies the stored lgbm row, and the folds and
        # strata it has to reproduce are the ones the fresh pass just wrote.
        cmds = [_benchmark('--out', str(out_dir), *knobs, '--baselines', registry, *subset),
                _benchmark('--out', str(out_dir), *knobs, '--add', SPLICED_ROWS, *subset)]
        env = dict(os.environ)
    else:
        rules_dir, env_over, extra = VARIANTS[name]
        target = out_dir / TABLE_CSV
        if not target.exists():
            baseline = RUNS_DIR / CANONICAL_RUN / TABLE_CSV
            if not baseline.exists():
                raise SystemExit(f'no canonical table at {baseline} — a gam-only variant splices '
                                 'onto a copy of it: python -m experiments.paper.runs --only '
                                 f'{CANONICAL_RUN}')
            shutil.copy(baseline, target)
        cmds = [_benchmark('--gam-only', *([rules_dir] if rules_dir else []),
                           '--out', str(out_dir), *extra, *subset)]
        env = {**os.environ, **env_over}
    for cmd in cmds:
        with task('benchmark_run', variant=name, cmd=' '.join(cmd)):
            subprocess.run(cmd, check=True, env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None, help='single run name')
    ap.add_argument('--datasets', default=None, help='comma-separated key subset (probe)')
    ap.add_argument('--list', action='store_true')
    args = ap.parse_args()
    if args.list:
        for name in ALL_RUNS:
            kind = 'full run' if name in FULL_RUNS else 'gam-only variant'
            shipped = '  (ships in the repo; --only to refit)' if name in SHIPPED_RUNS else ''
            print(f'{name:12s} {kind}{shipped}')
        return
    if args.only and args.only not in ALL_RUNS:
        raise SystemExit(f'unknown run {args.only!r} — one of {", ".join(ALL_RUNS)}')
    for name in ([args.only] if args.only else DEFAULT_SWEEP):
        run_variant(name, datasets=args.datasets)


if __name__ == '__main__':
    main()
