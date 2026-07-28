"""Group B: unclipped OOD-replacement correctors for the paper's main table.

Deployment is held fixed (replace LightGBM on OOD points only; core+border stay
LightGBM) while the specialist's fit varies over the {direct-y, residual} x
{global, border-only} grid — four cells per (fold, specialist):
- ``ood_repl_<sp>_dy_global``  direct y, fit on all retained rows. On the OOD
  stratum this is numerically the standalone Group A model (recomposition
  identity, checked below); it is emitted for that check, not as a table row.
- ``ood_repl_<sp>_dy_border``  direct y, fit on the train border band only.
- ``ood_repl_<sp>_res_global`` specialist predicts the OOF-LGBM residual on all
  retained rows; deployed prediction = f_LGB + resid_pred.
- ``ood_repl_<sp>_res_border`` residual mode, border-band fit.

Both residual cells define the target against the DEPLOYED base model (LightGBM on all retained
rows): the OOF is computed once on the full retained fold and then restricted to the fit scope, so
the border cell does not regress a border-only learner's residual.

The fold protocol is a strict transcription of ``pipeline.run_xy`` (same folds,
same ``prepare_fold``, same pooled per-stratum RMSE), so the fresh ``lgbm`` row
must match the stored canonical row per dataset (hard check). A border scope
below ``MIN_SCOPE_FIT`` rows contributes no replacement (prediction = f_LGB),
matching the benchmark corrector fallback. Output is appended per dataset to
``results/paper/groupb_rows.csv`` so an interrupted run resumes.

The routing k, the output CSV, and the stored table to verify against are all
overridable (``--k`` / ``--out`` / ``--stored``) so the same code produces the
k=1 canonical rows and the k=3 / k=5 appendix rows. The lgbm fold-identity check
must run against the k-matched stored table, since the train-OOD drop (and thus
the retained fit) changes with k.

Usage: python -m experiments.paper.groupb [--datasets k1,k2] [--specs ridge,mlp]
                                          [--k 3] [--out CSV] [--stored TABLE]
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
from experiments.lib.data import CATALOGS, load_raw_features, lookup_dataset
from experiments.lib.evaluation.aggregation import STRATA, build_table1_subset, real_datasets
from experiments.lib.evaluation.metrics import squared_errors
from experiments.lib.mixture import assemble_mixture
from experiments.lib.oof import oof_lgb_predictions
from experiments.lib.splits import kfold_indices
from experiments.paper.config import (
    GROUPB_SPECIALISTS,
    LGBM_CHECK_COLS,
    PAPER_OUT,
    STORED_ALL,
)
from experiments.paper.runlog import note, task
from experiments.method.config import (
    CV_SPLITS,
    K_DEFAULT,
    MIN_ROWS,
    MIN_SCOPE_FIT,
    Q_BORDER,
    Q_OOD,
    RANDOM_STATE,
)
from experiments.method.fold_setup import prepare_fold

OUT_CSV = PAPER_OUT / 'groupb_rows.csv'

# {direct-y, residual} x {global = all retained rows, border = train border band};
# dy_global backs the Group A recomposition check and is not a Table 4 row.
CELLS = ('dy_global', 'dy_border', 'res_global', 'res_border')


def run_groupb_xy(X, y, *, dataset_key, dataset_label, k=K_DEFAULT, q_border=Q_BORDER,
                  q_ood=Q_OOD, n_splits=CV_SPLITS, random_state=RANDOM_STATE,
                  specs=GROUPB_SPECIALISTS):
    models = ['lgbm'] + [f'ood_repl_{sp}_{cell}' for sp in specs for cell in CELLS]
    pooled = {m: {st: [] for st in STRATA} for m in models}
    dropped = set()

    for tr_idx, val_idx in kfold_indices(X, n_splits, random_state):
        fold = prepare_fold(X, y, tr_idx, val_idx, k, q_border, q_ood)
        base_model = fit_base_lgbm(fold.Z_tr, fold.y_tr)
        f_lgb_val = predict_lgbm(base_model, fold.Z_val)
        not_ood = pd.Series(fold.strata_val.to_numpy() != 'ood', index=fold.Z_val.index)

        # per-scope pieces, shared across specialists (OOF only where the scope is fittable).
        # The OOF is computed once on the FULL retained fold, i.e. against the base model the
        # residual prediction is added to at val time, then restricted to the scope's rows.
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
                        f_lgb_val, f_ext_val, not_ood, 1.0)
            except Exception as exc:  # noqa: BLE001  (drop the model, never the dataset)
                dropped.update({f'ood_repl_{sp}_{cell}' for cell in CELLS})
                dropped.add(sp)
                preds = {m: p for m, p in preds.items() if not m.startswith(f'ood_repl_{sp}_')}
                warnings.warn(f'{dataset_key}: groupb specialist {sp!r} dropped '
                              f'({type(exc).__name__}: {exc})')
                continue

        strata = fold.strata_val.reindex(fold.y_val.index)
        for m, yhat in preds.items():
            se = squared_errors(fold.y_val, yhat)
            for st in STRATA:
                pooled[m][st].append(se[strata == st].to_numpy())

    pooled = {m: {b: (np.concatenate(v) if v else np.array([])) for b, v in d.items()}
              for m, d in pooled.items() if m not in dropped}
    return build_table1_subset(pooled, dataset_key=dataset_key, dataset_label=dataset_label)


def run_groupb(key, **kw):
    X, y = load_raw_features(key)
    if len(X) < MIN_ROWS:
        raise ValueError(f'{key}: fewer than {MIN_ROWS} rows')
    return run_groupb_xy(X, y, dataset_key=key, dataset_label=lookup_dataset(key)['label'], **kw)


def verify_against_stored(fresh, stored, dataset_key, specs):
    """lgbm fold-identity check (hard) + recomposition identity (warn-only).

    The recomposition identity: ``ood_repl_<sp>_dy_global`` restricted to the OOD
    stratum is numerically the standalone specialist, so its OOD RMSE must match
    the stored Group A row. A mismatch indicates the stored row was computed with
    clipped specialist predictions, not an error in the fresh run.
    """
    issues = []
    f = fresh.set_index('model')
    s = stored[stored['dataset_key'] == dataset_key].set_index('model')
    if 'lgbm' not in s.index:
        raise AssertionError(f'{dataset_key}: no stored lgbm row')
    for col in LGBM_CHECK_COLS:
        # equal_nan: a stratum can be empty at higher k (e.g. energy_efficiency n_core=0 at
        # k=5 => RMSE_core NaN in both), which is a consistent fold, not a mismatch. Matches
        # run_benchmark._splice_rows.
        if not np.isclose(f.loc['lgbm', col], s.loc['lgbm', col], rtol=1e-9, equal_nan=True):
            raise AssertionError(f'{dataset_key}: fresh lgbm {col} '
                                 f'{f.loc["lgbm", col]} != stored {s.loc["lgbm", col]} '
                                 '(fold identity broken; do not splice)')
    for sp in specs:
        row = f'ood_repl_{sp}_dy_global'
        if row not in f.index or sp not in s.index:
            continue
        if not np.isclose(f.loc[row, 'RMSE_ood'], s.loc[sp, 'RMSE_ood'], rtol=1e-9):
            issues.append(f'{sp}: fresh dy_global OOD RMSE {f.loc[row, "RMSE_ood"]:.6g} '
                          f'!= stored {s.loc[sp, "RMSE_ood"]:.6g} (stored row likely computed with clipping)')
    return issues


def _validate_resume_rows(existing, stored, specs):
    """Fail closed unless every completed dataset is whole and matches the current reference."""
    if existing.duplicated(['dataset_key', 'model']).any():
        raise RuntimeError('existing Group-B output contains duplicate dataset/model rows')
    expected_models = {
        'lgbm',
        *(
            f'ood_repl_{specialist}_{cell}'
            for specialist in specs
            for cell in CELLS
        ),
    }
    done = set()
    for key, rows in existing.groupby('dataset_key', sort=False):
        missing = expected_models - set(rows['model'])
        if missing:
            raise RuntimeError(
                f'existing Group-B output is incomplete for {key}: {sorted(missing)}; '
                'rerun with --force')
        verify_against_stored(rows, stored, str(key), specs)
        done.add(str(key))
    return done


def _atomic_csv(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=None, help='comma-separated key subset')
    ap.add_argument('--specs', default=','.join(GROUPB_SPECIALISTS))
    ap.add_argument('--k', type=int, default=K_DEFAULT, help='number of routing axes (default 1)')
    ap.add_argument('--out', type=Path, default=OUT_CSV,
                    help='output CSV (default results/paper/groupb_rows.csv); appended per dataset')
    ap.add_argument('--stored', type=Path, default=STORED_ALL,
                    help='k-matched stored table for the lgbm fold-identity + recomposition '
                         'checks (default results/benchmark_all/table_core_border_ood.csv)')
    ap.add_argument('--force', action='store_true',
                    help='discard the selected output CSV before a protocol-changing rerun')
    args = ap.parse_args()

    specs = tuple(s for s in args.specs.split(',') if s)
    keys = (args.datasets.split(',') if args.datasets
            else [k for suite in ('uci', 'kaggle') for k in CATALOGS[suite]])
    out_csv = args.out
    stored = real_datasets(pd.read_csv(args.stored))
    done = set()
    accumulated = pd.DataFrame()
    if args.force and out_csv.exists():
        out_csv.unlink()
    if out_csv.exists():
        accumulated = pd.read_csv(out_csv)
        done = _validate_resume_rows(accumulated, stored, specs)
        note('groupb', resume=True, already_done=len(done), out=str(out_csv), k=args.k)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    for key in keys:
        if key in done:
            continue
        try:
            with task('groupb', dataset=key, specs=list(specs), k=args.k):
                rows = run_groupb(key, specs=specs, k=args.k)
                issues = verify_against_stored(rows, stored, key, specs)
                _validate_resume_rows(rows, stored, specs)
                for msg in issues:
                    note('groupb_recomposition_mismatch', dataset=key, detail=msg)
                accumulated = pd.concat([accumulated, rows], ignore_index=True)
                _atomic_csv(out_csv, accumulated)
        except Exception as exc:  # noqa: BLE001  (skip the dataset, keep the batch)
            warnings.warn(f'{key}: SKIPPED ({type(exc).__name__}: {exc})')
    note('groupb', event_detail='batch complete', n_keys=len(keys), k=args.k)


if __name__ == '__main__':
    main()
