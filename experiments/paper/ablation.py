"""Orchestrate the ablation splice runs into results/paper/runs/<variant>/.

Each gam-only variant copies the stored canonical table into its own run dir
(the splice mode edits the table at --out in place and re-verifies the lgbm
row, so the copy preserves the staleness guard while protecting the canonical
dir), sets the variant's env, and shells run_benchmark. The k=5 row is a fresh
full 12-row run. Variants are independent; run several in parallel with
--only <variant> from separate shells.

Usage: python -m experiments.paper.ablation --only flat
       python -m experiments.paper.ablation --list
"""

import argparse
import os
import shutil
import subprocess
import sys

from experiments.paper.config import PAPER_OUT, RUNS_DIR, STORED_ALL
from experiments.paper.runlog import task
from experiments.method.config import REPO_ROOT

# Offline UCI loads: without this, concurrent runs hammer the UCI provider and
# datasets get skipped on transient fetch failures.
os.environ.setdefault('UCI_CACHE_DIR', str(REPO_ROOT / 'datasets' / 'uci'))

# variant -> (rules_dir or None for canonical priors, env overrides, extra CLI args)
VARIANTS = {
    'canonical': (None, {'TAILOR_INSTRUMENT': str(PAPER_OUT / 'instr_canonical.jsonl')}, []),
    'flat': (None, {'TAILOR_ABLATION': 'flat'}, []),
    'random': (str(PAPER_OUT / 'rules_random'), {}, []),
    'identity': (str(PAPER_OUT / 'rules_identity'), {}, []),
    'no_veto': (None, {'TAILOR_ABLATION': 'no_veto'}, []),
    'global_only': (None, {'TAILOR_ABLATION': 'global_only'}, []),
    'border_only': (None, {'TAILOR_ABLATION': 'border_only'}, []),
    'shallow': (None, {'TAILOR_DEPTHS': '0.5,1'}, []),
    'deep': (None, {'TAILOR_DEPTHS': '0.5,1,2,3,5'}, []),
}
FULL_RUNS = {'k5': ['--k', '5']}   # fresh full runs (not splices)


def run_variant(name, datasets=None):
    out_dir = RUNS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    if name in FULL_RUNS:
        cmd = [sys.executable, '-m', 'experiments.method.run_benchmark',
               '--catalog', 'all', '--out', str(out_dir)] + FULL_RUNS[name]
        env = dict(os.environ)
    else:
        rules_dir, env_over, extra = VARIANTS[name]
        target = out_dir / 'table_core_border_ood.csv'
        if not target.exists():
            shutil.copy(STORED_ALL, target)
        cmd = [sys.executable, '-m', 'experiments.method.run_benchmark', '--catalog', 'all',
               '--gam-only'] + ([rules_dir] if rules_dir else []) \
            + ['--out', str(out_dir)] + extra
        env = {**os.environ, **env_over}
    if datasets:
        cmd += ['--datasets', datasets]
    with task('ablation_run', variant=name, cmd=' '.join(cmd)):
        subprocess.run(cmd, check=True, env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None, help='single variant name')
    ap.add_argument('--datasets', default=None, help='comma-separated key subset (probe)')
    ap.add_argument('--list', action='store_true')
    args = ap.parse_args()
    names = list(VARIANTS) + list(FULL_RUNS)
    if args.list:
        print('\n'.join(names))
        return
    for name in ([args.only] if args.only else names):
        run_variant(name, datasets=args.datasets)


if __name__ == '__main__':
    main()
