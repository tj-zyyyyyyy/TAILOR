"""Group B: unclipped OOD-replacement correctors for the paper's main table.

Deployment is held fixed (replace LightGBM on OOD points only; core and border stay LightGBM) while
the specialist's fit varies over the {direct-y, residual} x {global, border-only} grid, four cells
per (fold, specialist):
- ``ood_repl_<sp>_dy_global``  direct y, fit on all retained rows. On the OOD stratum this equals
  the standalone Group A model (recomposition identity), so it is emitted for that check rather
  than as a table row.
- ``ood_repl_<sp>_dy_border``  direct y, fit on the train border band only.
- ``ood_repl_<sp>_res_global`` specialist predicts the OOF-LGBM residual on all retained rows;
  deployed prediction = f_LGB + resid_pred.
- ``ood_repl_<sp>_res_border`` residual mode, border-band fit.

Both residual cells define the target against the deployed base model (LightGBM on all retained
rows): the OOF is computed once on the full retained fold and then restricted to the fit scope.

The fold protocol is a strict transcription of ``pipeline.run_xy``: the same folds, the same
``prepare_fold``, the same pooled per-stratum RMSE. Every row is produced by this module alone,
never spliced onto or checked against a stored table. A border scope below ``MIN_SCOPE_FIT`` rows
contributes no replacement (prediction = f_LGB), matching the benchmark corrector fallback. Output
is appended per dataset to ``results/paper/groupb_rows.csv`` so an interrupted run resumes.

``--k`` / ``--sides`` / ``--out`` give the k=1 canonical rows, the k=3 and k=5 appendix rows, and
any combination of sides. Each combination is regenerated in full, since the train-OOD drop, and
with it the retained fit and the held-out strata, moves with both k and the sides.

Usage: python -m experiments.paper.groupb [--datasets k1,k2] [--specs ridge,mlp]
                                          [--k 3] [--sides both] [--out CSV]
"""

import argparse
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.method.config import REPO_ROOT as _REPO_ROOT

os.environ.setdefault('UCI_CACHE_DIR', str(_REPO_ROOT / 'datasets' / 'uci'))

from experiments.lib.base_lgbm import fit_base_lgbm, predict_lgbm
from experiments.lib.baselines import make_baseline
from experiments.lib.data import CATALOGS, load_raw_numeric, lookup_dataset
from experiments.lib.evaluation.aggregation import STRATA, build_table1_subset
from experiments.lib.evaluation.metrics import squared_errors
from experiments.lib.mixture import assemble_mixture
from experiments.lib.oof import oof_lgb_predictions
from experiments.lib.splits import kfold_indices
from experiments.paper.config import GROUPB_SPECIALISTS, PAPER_OUT
from experiments.paper.runlog import note, task
from experiments.method.config import (
    CV_SPLITS,
    K_DEFAULT,
    MIN_ROWS,
    MIN_SCOPE_FIT,
    Q_BORDER,
    Q_OOD,
    RANDOM_STATE,
    SIDES_CHOICES,
    SIDES_DEFAULT,
    SIDES_DEFAULT_NAME,
)
from experiments.method.fold_setup import prepare_fold
from experiments.method.minmax_router import ood_mask

OUT_CSV = PAPER_OUT / 'groupb_rows.csv'

# {direct-y, residual} x {global = all retained rows, border = train border band};
# dy_global backs the Group A recomposition check and is not a Table 4 row.
CELLS = ('dy_global', 'dy_border', 'res_global', 'res_border')


def run_groupb_xy(X, y, *, dataset_key, dataset_label, k=K_DEFAULT, q_border=Q_BORDER,
                  q_ood=Q_OOD, n_splits=CV_SPLITS, random_state=RANDOM_STATE,
                  specs=GROUPB_SPECIALISTS, sides=SIDES_DEFAULT, continuous=None):
    models = ['lgbm'] + [f'ood_repl_{sp}_{cell}' for sp in specs for cell in CELLS]
    pooled = {m: {st: [] for st in STRATA} for m in models}
    dropped = set()

    for tr_idx, val_idx in kfold_indices(X, n_splits, random_state):
        fold = prepare_fold(X, y, tr_idx, val_idx, k, q_border, q_ood, sides=sides,
                            continuous=continuous)
        base_model = fit_base_lgbm(fold.Z_tr, fold.y_tr)
        f_lgb_val = predict_lgbm(base_model, fold.Z_val)
        not_ood = ~ood_mask(fold)

        # Per-scope pieces, shared across specialists (OOF only where the scope is fittable). The
        # OOF comes from the full retained fold, the base model the residual is added to at val
        # time, and is then restricted to the scope's rows.
        border_idx = fold.Z_tr.index[(fold.strata_tr == 'border').to_numpy()]
        scopes = {'global': (fold.Z_tr, fold.y_tr),
                  'border': (fold.Z_tr.loc[border_idx], fold.y_tr.loc[border_idx])}
        fittable = {sc: len(Zy[0]) >= MIN_SCOPE_FIT for sc, Zy in scopes.items()}
        oof_full = oof_lgb_predictions(fold.Z_tr, fold.y_tr)
        oof = {sc: oof_full.loc[scopes[sc][0].index] if fittable[sc] else None
               for sc in scopes}

        preds = {'lgbm': f_lgb_val}
        for sp in specs:
            if sp in dropped:
                continue
            try:
                for cell in CELLS:
                    mode, sc = cell.split('_')
                    Z_s, y_s = scopes[sc]
                    if not fittable[sc]:
                        f_ext_val = f_lgb_val          # no replacement: yhat = f_LGB everywhere
                    elif mode == 'dy':
                        f_ext_val = make_baseline(sp).fit(Z_s, y_s).predict(fold.Z_val)
                    else:
                        resid_s = y_s - oof[sc]
                        resid_pred = make_baseline(sp).fit(Z_s, resid_s).predict(fold.Z_val)
                        f_ext_val = f_lgb_val + resid_pred
                    preds[f'ood_repl_{sp}_{cell}'] = assemble_mixture(
                        f_lgb_val, f_ext_val, not_ood)
            except Exception as exc:  # noqa: BLE001  (drop the model, never the dataset)
                dropped.update({f'ood_repl_{sp}_{cell}' for cell in CELLS})
                dropped.add(sp)
                preds = {m: p for m, p in preds.items() if not m.startswith(f'ood_repl_{sp}_')}
                warnings.warn(f'{dataset_key}: groupb specialist {sp!r} dropped '
                              f'({type(exc).__name__}: {exc})')

        strata = fold.strata_val.reindex(fold.y_val.index)
        masks = {st: (strata == st).to_numpy() for st in STRATA}
        for m, yhat in preds.items():
            se = squared_errors(fold.y_val, yhat).to_numpy()
            for st in STRATA:
                pooled[m][st].append(se[masks[st]])

    pooled = {m: {b: (np.concatenate(v) if v else np.array([])) for b, v in d.items()}
              for m, d in pooled.items() if m not in dropped}
    return build_table1_subset(pooled, dataset_key=dataset_key, dataset_label=dataset_label)


def run_groupb(key, **kw):
    X, y, continuous = load_raw_numeric(key)
    if len(X) < MIN_ROWS:
        raise ValueError(f'{key}: fewer than {MIN_ROWS} rows')
    return run_groupb_xy(X, y, dataset_key=key, dataset_label=lookup_dataset(key)['label'],
                         continuous=continuous, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=None, help='comma-separated key subset')
    ap.add_argument('--specs', default=','.join(GROUPB_SPECIALISTS))
    ap.add_argument('--k', type=int, default=K_DEFAULT, help='number of routing axes (default 1)')
    ap.add_argument('--sides', choices=tuple(SIDES_CHOICES), default=SIDES_DEFAULT_NAME,
                    help='which ends of each routing axis count as beyond-range, in the same '
                         'vocabulary run_benchmark uses. These rows are regenerated per setting, so '
                         'a two-sided set needs a --out of its own to sit beside the one-sided one')
    ap.add_argument('--out', type=Path, default=OUT_CSV,
                    help='output CSV (default results/paper/groupb_rows.csv); appended per dataset')
    args = ap.parse_args()

    specs = tuple(s for s in args.specs.split(',') if s)
    sides = SIDES_CHOICES[args.sides]
    keys = (args.datasets.split(',') if args.datasets
            else [k for suite in ('uci', 'kaggle') for k in CATALOGS[suite]])
    out_csv = args.out
    done = set()
    if out_csv.exists():
        done = set(pd.read_csv(out_csv)['dataset_key'].unique())
        note('groupb', resume=True, already_done=len(done), out=str(out_csv), k=args.k,
             sides=list(sides))

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    for key in keys:
        if key in done:
            continue
        try:
            with task('groupb', dataset=key, specs=list(specs), k=args.k, sides=list(sides)):
                rows = run_groupb(key, specs=specs, k=args.k, sides=sides)
                rows.to_csv(out_csv, mode='a', header=not out_csv.exists(), index=False)
        except Exception as exc:  # noqa: BLE001  (skip the dataset, keep the batch)
            warnings.warn(f'{key}: SKIPPED ({type(exc).__name__}: {exc})')
    note('groupb', event_detail='batch complete', n_keys=len(keys), k=args.k, sides=list(sides))


if __name__ == '__main__':
    main()
