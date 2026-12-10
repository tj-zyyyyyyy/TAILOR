# TAILOR: Tailoring Tree Ensembles with LLM-Elicited Tail Priors

Official code, datasets, and frozen LLM-elicited priors for our AAAI 2027 paper: *"TAILOR: Tailoring Tree Ensembles with LLM-Elicited Tail Priors"*, Yi Zhou, Xuan Yao, Shuping Li, Basil Kuok Zi Xi, Kelvin J.L. Koa, Ke-Wei Huang.  
*Asian Institute of Digital Finance, National University of Singapore*

TAILOR improves LightGBM's beyond-range (feature-range OOD) predictions: an LLM supplies a
qualitative tail prior per dataset, the prior is compiled into a support-preserving smooth
continuation whose magnitude is fit in-distribution, synthetic tail pairs are generated along a
gated transport path, and LightGBM is retrained on real plus synthetic rows. The retrained model
serves the OOD stratum only, so in-range predictions equal plain LightGBM by construction.

Benchmark: 50 public regression datasets (18 UCI, 32 Kaggle), 5-fold CV (seed 42), routing at
k = 1 / 3 / 5, both ends of each routing axis held out. TAILOR is compared against standalone
models, twelve routed replacement correctors, ten registry baselines, and three
extrapolation-designed methods. No LLM access is needed to reproduce any number.

## Repository layout

```
experiments/
  lib/                  shared primitives
    config.py           model hyperparameters (LightGBM, specialists, baseline registry)
    data/               UCI catalog + loader, Kaggle catalog + local-CSV loader
    baselines.py        pure-fit baseline registry (xgboost, catboost, gp_rbf, mlp, rerf, ...)
    preprocessing.py    fold-safe drop-then-impute + standardize
    splits.py           k-fold indices (seeded)
    base_lgbm.py        base LightGBM model
    oof.py              out-of-fold LightGBM predictions (residual targets)
    mixture.py          core-preserving mixture assembly
    specialists/        ridge / linear-tree wrappers + RERF and engression estimators
    evaluation/         pooled per-stratum RMSE + table aggregation
    llm.py              AWS Bedrock plumbing (offline elicitation only)
    col_types.py        CLI: LLM column-type calibration for the Kaggle suite
  method/               benchmark pipeline
    run_benchmark.py    CLI: the core/border/OOD benchmark (writes a run dir under results/paper/runs/)
    pipeline.py         merged k-fold -> pooled per-stratum RMSE per dataset
    fold_setup.py       per-fold preprocessing, routing, train-OOD drop
    minmax_router.py    leak-safe top-k feature selection + min-max strata
    correctors.py       routed correction variants ({ridge, lineartree} x {direct-y, residual})
    elicit_rules.py     CLI: dataset card -> LLM -> prior JSON (offline)
    gam_rules.py        prior schema (support/link + shape rules) + JSON I/O
    gam_generator.py    gated magnitude estimation + synthetic tail generator
    gam_corrector.py    weighted LightGBM refit on real + synthetic; OOD-only deployment
    xtrapolation_corrector.py  Xtrapolation as an OOD-only routed row (opt-in)
    config.py           protocol constants (k, quantiles, depth multipliers, W0, ...)
  paper/                the paper pipeline: benchmark runs + the deliverables built from them
    runs.py             CLI: orchestrates every benchmark run into results/paper/runs/
    groupb.py           CLI: Group B OOD-replacement correctors
    rules_variants.py   CLI: random / identity prior-variant writers
    analysis.py         CLI: builds Tables 3, 4, 5, 6, 7, B1, B2
    figures.py          CLI: builds Figures 2 and 3
    merge_rows.py       CLI: replace named rows in a run table from another run
    stats.py            bootstrap CI, win/tie/loss, Wilcoxon, Holm
    config.py           paper-side constants (row lists, bootstrap seed)
    runlog.py           progress log writer (results/paper/log.jsonl)
tests/                  unit tests (pytest)
third_party/
  xtrapolation/         vendored Xtrapolation (MIT); see VENDORED.md
datasets/
  kaggle/               local Kaggle CSVs (34 keys, 32 usable)
  uci/                  UCI download cache (gitignored; populated on first use)
results/
  uci_rules/            frozen elicited prior JSONs, UCI (18)
  kaggle_rules/         frozen elicited prior JSONs, Kaggle (32)
  kaggle_col_types/     frozen LLM column-type schemas, one per catalog key (34); the
                        Kaggle loader consumes the 32 usable ones
  paper/                the pipeline's only output root
    runs/k1/            canonical k=1 benchmark tables (the run of record)
    runs/k3/  runs/k5/  routing-appendix benchmark tables
    runs/<variant>/     ablation tables
    ...                 paper tables, figures, Group B rows, prior variants
```

## Setup

Python 3.13. Kaggle CSVs ship in the repository (~114 MB); a plain clone suffices.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export UCI_CACHE_DIR=datasets/uci     # cache UCI downloads; all paper CLIs default to this path
```

- `requirements.txt` is pinned to the environment used for the reported results.
- Optional, each lazily imported (a missing package drops only its row): `xgboost`, `catboost`,
  `quantile-forest`, `pygam`, `engression`/`torch`, `adaXT`/`pydantic`.
- `boto3`/`python-dotenv` are needed only to re-run LLM elicitation.
- With `torch` installed, `OMP_NUM_THREADS=1` is required in any run that also fits `xgboost` or
  `catboost`. The engression shim and `tests/conftest.py` set it; hand-written drivers must.

## Running

Paper pipeline, in order (1-3 independent; 4 reads 1-3; 5 reads 4):

```bash
python -m experiments.paper.rules_variants                     # 1. prior variants
python -m experiments.paper.runs                               # 2. runs/ (~3 h)
python -m experiments.paper.groupb                             # 3. Group B (~30 min each)
python -m experiments.paper.groupb --k 3 --out results/paper/groupb_rows_k3.csv
python -m experiments.paper.groupb --k 5 --out results/paper/groupb_rows_k5.csv
python -m experiments.paper.analysis                           # 4. all tables
python -m experiments.paper.figures                            # 5. Figures 2, 3
```

`runs.py` drives every benchmark run into `results/paper/runs/<name>/`: the full runs `k1`, `k3`,
`k5` and `one_sided`, and the nine gam-only ablation variants, each spliced onto a copy of the `k1`
table. `one_sided` is available by name but is not among the shipped run dirs, and no paper float
reads it. Step 2 above sweeps everything except `k1` and `k3`, which ship in the repository and are the
tables the other rows are read against; name either one to refit it. Runs are independent, so
several can go in parallel from separate shells.

```bash
python -m experiments.paper.runs --list
python -m experiments.paper.runs --only k1          # refit the canonical 25-row table
python -m experiments.paper.runs --only flat        # one ablation variant
```

Benchmark (`run_benchmark.py`) flags: `--catalog`, `--datasets`, `--k`, `--sides`, `--q-border`,
`--q-ood`, `--n-splits`, `--baselines`, `--add`, `--gam-only`, `--gam-rules`, `--out`.
Any off-protocol flag requires an explicit `--out`; the default `--out` is `results/paper/runs/k1/`
and a full default run overwrites it.

```bash
# default 12 rows: lgbm, ridge, lineartree, 8 routed correctors, gam (TAILOR)  (~47 min)
python -m experiments.method.run_benchmark --catalog all

# splices into an existing table at --out (LightGBM row re-verified against the stored one)
python -m experiments.method.run_benchmark --catalog all --gam-only     # TAILOR row only (~12 min)
python -m experiments.method.run_benchmark --catalog all --add xgboost  # one registry row

# corrector rows: fresh run + merge (--add and --baselines cannot refresh them)
python -m experiments.method.run_benchmark --catalog all --out /tmp/fresh
python -m experiments.paper.merge_rows --into results/paper/runs/k1 --source /tmp/fresh \
    --rows ridge_direct_y_core_border,ridge_direct_y_border_only,ridge_residual_core_border,ridge_residual_border_only,lineartree_direct_y_core_border,lineartree_direct_y_border_only,lineartree_residual_core_border,lineartree_residual_border_only
```

The `one_sided` run holds out one end of each routing axis instead of both. The setting moves the
strata for every model, so read it against its own run's LightGBM row and never cell-to-cell against
the canonical table.

Ablation hooks (unset reproduces canonical behavior byte-identically):

| Hook | Values |
|---|---|
| `TAILOR_ABLATION` | `flat`, `no_veto`, `global_only`, `border_only` |
| `TAILOR_DEPTHS` | e.g. `0.5,1` |
| `TAILOR_INSTRUMENT` | a JSONL path (per-route injection/abstention accounting) |

Re-eliciting the priors (optional; needs AWS Bedrock credentials in a repo-root `.env` with
`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `MODEL_ID`):

```bash
python -m experiments.lib.col_types                           # Kaggle column-type schemas
python -m experiments.method.elicit_rules                     # UCI prior JSONs
python -m experiments.method.elicit_rules --catalog kaggle    # Kaggle prior JSONs
```

Tests:

```bash
python -m pytest tests/ -q
```

## Deliverables

Benchmark run outputs, per run directory under `results/paper/runs/`:

| File | Contents |
|---|---|
| `table_core_border_ood.csv` | per-dataset per-stratum RMSE, one block per row/method |
| `table_core_border_ood_mean.csv` | means across datasets |
| `table_summary.csv` | median ratio, win/tie/loss, Wilcoxon (run-dir tolerance, `abs(ratio-1) <= 1e-3`; the paper tables use `1e-4` on log ratios, so their tie counts differ) |

Paper floats, under `results/paper/`:

| Float | File | Step | Reads |
|---|---|---|---|
| Table 3 (datasets) | `table3_datasets.csv` | 4 | `runs/k1/`, both rules dirs, `instr_canonical.jsonl`, `datasets/` (aux lane width) |
| Table 4 (main, k=1) | `table4_main.csv`, `table4_main_per_dataset.csv` | 4 | `runs/k1/`, `groupb_rows.csv` |
| Table 5 (ablations) | `table5_ablation.csv` | 4 | `runs/k1`, `runs/k3`, `runs/k5` and the eight ablation variant dirs (11 rows; `runs/canonical` carries the instrument only) |
| Table 6 (k=3) | `table_main_k3.csv`, `table_main_k3_per_dataset.csv` | 4 | `runs/k3/`, `groupb_rows_k3.csv` |
| Table 7 (k=5) | `table_main_k5.csv`, `table_main_k5_per_dataset.csv` | 4 | `runs/k5/`, `groupb_rows_k5.csv` |
| Table B1 (per dataset) | `tableB1_per_dataset.csv` | 4 | `runs/k1/`, both rules dirs, `instr_canonical.jsonl` (routing feature), `datasets/` (aux lane width) |
| Table B2 (prior stats) | `tableB2_prior_stats.csv` | 4 | both rules dirs |
| Figure 2 (benchmark) | `fig2_benchmark.pdf`, `fig2_benchmark_{a,b,c}.csv` | 5 | Tables 4 and B1 |
| Figure 3 (case study) | `fig3_case.pdf`, `fig3_case_meta.json` | 5 | `instr_canonical.jsonl`, refits three folds |

Supporting artifacts: `groupb_rows{,_k3,_k5}.csv` (Group B rows per routing setting),
`rules_random/` and `rules_identity/` (prior-variant JSONs), `instr_canonical.jsonl` (per-route
accounting, written under `TAILOR_INSTRUMENT`), `log.jsonl` (gitignored; the pipeline appends to it).

Determinism: the paired dataset bootstrap uses 10,000 resamples under `BOOT_SEED`
(`experiments/paper/config.py`), and the random prior control seeds from a blake2b digest of the
dataset and feature name, so steps 1 and 4 are byte-reproducible. The two figure PDFs are not,
because matplotlib stamps a creation date; their backing CSVs and JSON are.
