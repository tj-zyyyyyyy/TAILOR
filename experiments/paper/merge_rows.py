"""Replace model rows in a stored benchmark table with rows from another run of the same folds.

``run_benchmark`` can splice registry baselines (``--add``) and the gam row (``--gam-only``) into a
stored table, but the eight corrector rows have no splice path: they only come out of a default full
run, which writes its own 12 rows and so would drop the registry baseline rows already spliced into
the canonical table. This script closes that gap. It takes the rows named on the command line from a
fresh full run and writes them over the stored table, keeping every other stored row, then rebuilds
the mean and summary blocks exactly as ``run_benchmark`` does.

The lgbm row is the fold-identity check, same as ``run_benchmark._splice_rows``: the fresh run must
reproduce the stored per-stratum counts and RMSEs, otherwise the two tables do not describe the same
folds and nothing is merged.

Usage: python -m experiments.paper.merge_rows --into results/benchmark_all --source RUN_DIR \
           --rows ridge_direct_y_core_border,gam
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.lib.evaluation.aggregation import (
    mean_over_datasets,
    real_datasets,
    summary_over_datasets,
)
from experiments.paper.config import LGBM_CHECK_COLS
from experiments.paper.runlog import note, task

TABLE = 'table_core_border_ood.csv'


def merge(into_dir: Path, source_dir: Path, rows: tuple[str, ...]):
    stored = real_datasets(pd.read_csv(into_dir / TABLE))
    fresh = real_datasets(pd.read_csv(source_dir / TABLE))
    missing = sorted(set(rows) - set(fresh['model']))
    if missing:
        raise SystemExit(f'source run has no row(s) {missing}')

    # Only datasets the source actually carries the named rows for. A source produced by a
    # partial or split run must not delete stored rows for the datasets it never touched, so the
    # merge is a per-dataset replacement rather than a whole-column swap.
    covered = set(fresh[fresh.model.isin(rows)]['dataset_key'])
    keys = sorted(covered & set(stored['dataset_key']))
    if not keys:
        raise SystemExit(f'source run has no {sorted(rows)} row for any stored dataset')
    for key in keys:
        f = fresh[(fresh.dataset_key == key) & (fresh.model == 'lgbm')].iloc[0]
        s = stored[(stored.dataset_key == key) & (stored.model == 'lgbm')].iloc[0]
        for col in LGBM_CHECK_COLS:
            if not np.isclose(float(f[col]), float(s[col]), rtol=1e-9, equal_nan=True):
                raise SystemExit(f'{key}: fresh lgbm {col} {f[col]} != stored {s[col]} '
                                 '(different folds or knobs; refusing to merge)')

    replace = fresh[fresh.dataset_key.isin(keys) & fresh.model.isin(rows)]
    kept = stored[~(stored.dataset_key.isin(keys) & stored.model.isin(rows))]
    per_ds = pd.concat([kept, replace], ignore_index=True)
    per_ds = per_ds.sort_values(['dataset_key', 'model'], kind='stable').reset_index(drop=True)

    mean = mean_over_datasets(per_ds)
    pd.concat([per_ds, mean], ignore_index=True).to_csv(into_dir / TABLE, index=False)
    mean.to_csv(into_dir / 'table_core_border_ood_mean.csv', index=False)
    summary_over_datasets(per_ds).to_csv(into_dir / 'table_summary.csv', index=False)
    note('merge_rows', into=str(into_dir), source=str(source_dir), rows=list(rows),
         datasets=len(keys), replaced=len(replace))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--into', type=Path, required=True, help='stored table dir (rewritten)')
    ap.add_argument('--source', type=Path, required=True, help='fresh run dir to take rows from')
    ap.add_argument('--rows', required=True, help='comma-separated model names to replace')
    args = ap.parse_args()
    rows = tuple(r for r in args.rows.split(',') if r)
    with task('merge_rows', into=str(args.into), rows=list(rows)):
        merge(args.into, args.source, rows)


if __name__ == '__main__':
    main()
