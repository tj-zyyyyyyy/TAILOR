# TAILOR: Tailoring Tree Ensembles with LLM-Elicited Tail Priors

Code, frozen LLM-elicited priors, and result artifacts for the anonymous AAAI submission.

TAILOR improves LightGBM's beyond-range (feature-range OOD) predictions by eliciting a
qualitative tail prior per dataset from an LLM, compiling it into a support-preserving smooth
continuation whose magnitude is estimated in-distribution by a gated local-polynomial fit,
generating synthetic tail pairs along a gated conditional transport path, and retraining
LightGBM on real plus synthetic rows. The retrained model serves only the OOD stratum, so all
in-range predictions equal plain LightGBM by construction.

The benchmark covers 50 public regression datasets (18 UCI, 32 Kaggle) and compares TAILOR
against standalone models, routed replacement correctors, and three methods designed for
extrapolation, at three routing dimensions (k = 1, 3, 5). Every table and figure in the paper
ships prebuilt under `results/paper/`, and every command that produced them is below. No LLM
access is needed to reproduce any number: the elicited priors are frozen under `results/`.

## Repository layout

```
experiments/
  lib/                  shared primitives
    config.py           model hyperparameters (LightGBM, specialists, baseline registry)
    data/               dataset access: UCI catalog + loader, Kaggle catalog + local-CSV loader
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
    run_benchmark.py       CLI: the core/border/OOD benchmark
    pipeline.py         merged k-fold -> pooled per-stratum RMSE per dataset
    fold_setup.py       per-fold preparation: preprocessing, routing, train-OOD drop
    minmax_router.py    leak-safe top-k feature selection + min-max strata
    correctors.py       routed correction variants ({ridge, lineartree} x {direct-y, residual})
    elicit_rules.py     CLI: dataset card -> LLM -> prior JSON (offline)
    gam_rules.py        prior schema (support/link + shape rules) + JSON I/O
    gam_generator.py    gated magnitude estimation + synthetic tail generator
    gam_corrector.py    weighted LightGBM refit on real + synthetic; OOD-only deployment
    xtrapolation_corrector.py  Xtrapolation as an OOD-only routed row (opt-in)
    config.py           protocol constants (k, quantiles, depth multipliers, W0, ...)
  paper/                paper-deliverables pipeline (writes results/paper/ only)
    groupb.py           CLI: Group B OOD-replacement correctors (Table 4)
    rules_variants.py   CLI: random / identity prior-variant writers (Table 5)
    ablation.py         CLI: orchestrates all ablation runs into results/paper/runs/
    analysis.py         CLI: builds Tables 3, 4, 5, 6, 7, B1, B2 from stored runs
    figures.py          CLI: builds Figure 2 (benchmark) and Figure 3 (case study)
    merge_rows.py       CLI: replace named rows in a stored table from another run of the same folds
    stats.py            bootstrap CI, win/tie/loss, Wilcoxon, Holm
    config.py           paper-side constants (row lists, bootstrap seed)
    runlog.py           progress log writer (results/paper/log.jsonl, runtime only)
tests/                  unit tests (pytest)
third_party/
  xtrapolation/         vendored Xtrapolation (MIT); see VENDORED.md for the upstream commit
                        and the single edit made to it
datasets/
  kaggle/               local Kaggle CSVs (34 datasets, 32 usable)
  uci/                  UCI download cache (gitignored; populated on first use)
results/
  benchmark_all/           canonical k=1 benchmark table over the 50 datasets
  benchmark_all_k3/        k=3 benchmark table (routing-dimension ablation)
  uci_rules/            frozen elicited prior JSONs, UCI suite (18)
  kaggle_rules/         frozen elicited prior JSONs, Kaggle suite (32)
  kaggle_col_types/     frozen LLM column-type schemas consumed by the Kaggle loader
  paper/                paper deliverables: tables, figures, ablation runs, Group B rows
```

The benchmark suite is 50 datasets: 18 from UCI and 32 from Kaggle. The UCI catalog holds 20
keys, of which `yacht_hydrodynamics` and `bias_correction_tmax` are no longer served by the
provider. The Kaggle catalog holds 34 keys, of which `house_jenil` and `pm25_india` are dropped
at load time because the column-type filter leaves them with no continuous feature.

## Setup

Python 3.13. The Kaggle CSVs ship in the repository (about 114 MB), so a plain clone
suffices. Then:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

UCI datasets download from the UCI repository on first use. To cache them locally
(recommended; all paper CLIs default to this path):

```bash
export UCI_CACHE_DIR=datasets/uci
```

Versions in `requirements.txt` are pinned to the environment used for the reported results.
`xgboost`, `catboost`, `quantile-forest`, `pygam`, `engression`/`torch`, and `adaXT`/`pydantic`
are optional: each baseline row is imported lazily, and a missing package only drops that row.
`boto3`/`python-dotenv` are needed only to re-run the LLM elicitation, never to reproduce the
benchmark.

Installing `torch` (for the `engression` row) makes `OMP_NUM_THREADS=1` necessary in any run that
also fits `xgboost` or `catboost`: the two libraries carry separate OpenMP runtimes and an xgboost
fit segfaults with torch already loaded. The engression shim sets the variable at import and
`tests/conftest.py` sets it for the test session, so only a hand-written driver needs to.

## Reproducing the benchmark

The protocol: 5-fold CV (seed 42); per training fold, the top-k (k=1) LightGBM-important
feature is selected, OOD/border thresholds are frozen at the 0.90 feature quantile, train-OOD
rows are dropped, and every method is evaluated on the same held-out core/border/OOD strata.
All error statistics pool squared errors per stratum across folds.

```bash
# Full 50-dataset benchmark (~47 min on an M-series laptop CPU):
python -m experiments.method.run_benchmark --catalog all

# Add the registry baselines of Table 4 Group A in the same pass:
python -m experiments.method.run_benchmark --catalog all \
    --baselines xgboost,catboost,lasso,elastic_net,poly2,svr_rbf,gp_rbf,quantile_forest,mlp,pygam

# Subset probe (always point --out away from the released tables):
python -m experiments.method.run_benchmark --catalog all --datasets concrete,airfoil --out /tmp/probe
```

A default run writes 12 rows: `lgbm`, the `ridge` and `lineartree` standalone baselines, the eight
routed correctors, and `gam` (TAILOR).

Outputs per run: `table_core_border_ood.csv` (per-dataset rows), `table_core_border_ood_mean.csv`,
`table_summary.csv` (median ratio, win/tie/loss, Wilcoxon). **The default `--out` is
`results/benchmark_all/`, i.e. a full default run overwrites the released canonical table.**

Two splice modes reuse a stored baseline table and refresh only the named rows in place,
verifying the freshly fitted LightGBM row against the stored one (same folds and seed, so any
mismatch flags a stale baseline):

```bash
python -m experiments.method.run_benchmark --catalog all --gam-only        # TAILOR row only (~12 min)
python -m experiments.method.run_benchmark --catalog all --add xgboost     # one registry row
```

`--add` accepts registry baselines and routed rows; `--baselines` takes registry rows only and
applies to a fresh full run. Neither can refresh the eight corrector rows, which a default run
alone produces. Use `experiments.paper.merge_rows` for those, since re-running the default would
otherwise discard the registry rows already spliced into the stored table:

```bash
CORRECTORS="ridge_direct_y_core_border,ridge_direct_y_border_only"
CORRECTORS="$CORRECTORS,ridge_residual_core_border,ridge_residual_border_only"
CORRECTORS="$CORRECTORS,lineartree_direct_y_core_border,lineartree_direct_y_border_only"
CORRECTORS="$CORRECTORS,lineartree_residual_core_border,lineartree_residual_border_only"

python -m experiments.method.run_benchmark --catalog all --out /tmp/fresh
python -m experiments.paper.merge_rows --into results/benchmark_all --source /tmp/fresh \
    --rows "$CORRECTORS"
```

`merge_rows` re-verifies the fresh LightGBM row against the stored one per dataset before
replacing anything, and rebuilds the mean and summary blocks exactly as `run_benchmark` does.

Three published extrapolation-designed methods are opt-in rows: they appear in no default run,
but they are present in the released tables as Table 4 Group X. `rerf` (Zhang, Nettleton and Zhu
2017; Lasso trend plus a random forest on its residual) and `engression` (Shen and Meinshausen
2025) are registry rows. `xtrapolation` (Pfister and Buhlmann; vendored under
`third_party/xtrapolation/`) is a routed row deployed on OOD points only, so its core and border
columns equal LightGBM by construction, in the same slot as TAILOR. Every hyperparameter is
pinned as a fixed constant, with the source of each value recorded in `experiments/lib/config.py`
and `experiments/method/config.py`. They were spliced into the stored tables with:

```bash
python -m experiments.method.run_benchmark --catalog all --add rerf,engression,xtrapolation
```

Xtrapolation is the expensive row: its bounds are evaluated at every held-out beyond-range point
along every routing feature, which takes several hours.

The TAILOR row is included wherever a prior JSON exists in `results/uci_rules/` or
`results/kaggle_rules/`; a dataset whose prior abstains reproduces plain LightGBM exactly.

### The released benchmark tables

`results/benchmark_all/` (k=1) and `results/benchmark_all_k3/` (k=3) each carry 25 rows: the 12
default rows, 10 registry baselines, and the 3 Group X rows. Each was built in two passes:

```bash
# k = 1, the canonical table
python -m experiments.method.run_benchmark --catalog all \
    --baselines xgboost,catboost,lasso,elastic_net,poly2,svr_rbf,gp_rbf,quantile_forest,mlp,pygam
python -m experiments.method.run_benchmark --catalog all --add rerf,engression,xtrapolation

# k = 3
python -m experiments.method.run_benchmark --catalog all --k 3 --out results/benchmark_all_k3 \
    --baselines xgboost,catboost,lasso,elastic_net,poly2,svr_rbf,gp_rbf,quantile_forest,mlp,pygam
python -m experiments.method.run_benchmark --catalog all --k 3 --out results/benchmark_all_k3 \
    --add rerf,engression,xtrapolation
```

## Reproducing the paper tables and figures

`results/paper/` ships with every deliverable already built. Regenerating end-to-end assumes
`results/benchmark_all/` and `results/benchmark_all_k3/` already exist, since every step below
reads them. Steps 1 to 4 are independent of each other; steps 5 and 6 read what they produce.

```bash
# 1. prior-variant JSON dirs (random / identity), seconds
python -m experiments.paper.rules_variants

# 2. ablation runs -> results/paper/runs/ (~2.5 h)
#    Nine gam-only splices plus the k=5 full run. Add --only <variant> to run one at a time.
python -m experiments.paper.ablation

# 3. the k=5 run needs its non-default rows spliced in, matching the k=1 and k=3 tables
python -m experiments.method.run_benchmark --catalog all --k 5 --out results/paper/runs/k5 \
    --add xgboost,catboost,gp_rbf,mlp,poly2,rerf,engression,xtrapolation

# 4. Group B corrector rows, once per routing setting (~30 min each)
python -m experiments.paper.groupb
python -m experiments.paper.groupb --k 3 \
    --out results/paper/groupb_rows_k3.csv \
    --stored results/benchmark_all_k3/table_core_border_ood.csv
python -m experiments.paper.groupb --k 5 \
    --out results/paper/groupb_rows_k5.csv \
    --stored results/paper/runs/k5/table_core_border_ood.csv

# 5. Tables 3, 4, 5, 6, 7, B1, B2 (reads 1-4, seconds)
python -m experiments.paper.analysis

# 6. Figures 2 and 3 (reads 5; Figure 3 refits three folds, a few minutes)
python -m experiments.paper.figures
```

Step 4 must cover all three routing settings. `analysis.py` builds Table 4 from
`groupb_rows.csv`, Table 6 from `groupb_rows_k3.csv`, and Table 7 from `groupb_rows_k5.csv`; a
missing or short file is not an error, it silently emits that table's Group B block as
label-only placeholder rows.

The `--stored` table in step 4 must match `--k`. The train-OOD drop, and therefore the retained
fit, changes with the routing dimension, so the LightGBM fold-identity check only passes against
the k-matched table.

Two notes on exact reproduction. The ablation variant tables inherit whatever rows the canonical
table held when they were spliced, so the shipped ones carry 22 rows rather than 25; Table 5
reads only their `gam` row, so this does not affect any reported number. And the two figure PDFs
never come back byte-identical because matplotlib stamps a creation date into them; their backing
CSVs (`fig2_benchmark_{a,b,c}.csv`) and `fig3_case_meta.json` do.

Each ablation variant is a `--gam-only` splice into a copy of the canonical table, driven by
environment hooks (unset hooks reproduce canonical behavior byte-identically):

| Hook | Values | Effect |
|---|---|---|
| `TAILOR_ABLATION` | `flat`, `no_veto`, `global_only`, `border_only` | one-factor generator/gate ablations (Table 5) |
| `TAILOR_DEPTHS` | e.g. `0.5,1` | replaces the depth-multiplier grid (Table 5 shallow/deep) |
| `TAILOR_INSTRUMENT` | a JSONL path | per-route injection/abstention accounting (canonical run) |

The `k=3` row of Table 5 reads the released `results/benchmark_all_k3/`; `k=5` is a fresh run
(`--k 5`) executed by `ablation.py`.

### What each paper float is built from

| Paper float | File under `results/paper/` | Built by | Reads |
|---|---|---|---|
| Table 3 (datasets) | `table3_datasets.csv` | step 5 | `benchmark_all/`, both rules dirs |
| Table 4 (main, k=1) | `table4_main.csv`, `table4_main_per_dataset.csv` | step 5 | `benchmark_all/`, `groupb_rows.csv` |
| Table 5 (ablations) | `table5_ablation.csv` | step 5 | `benchmark_all/`, `benchmark_all_k3/`, `runs/` |
| Table 6 (k=3) | `table_main_k3.csv`, `table_main_k3_per_dataset.csv` | step 5 | `benchmark_all_k3/`, `groupb_rows_k3.csv` |
| Table 7 (k=5) | `table_main_k5.csv`, `table_main_k5_per_dataset.csv` | step 5 | `runs/k5/`, `groupb_rows_k5.csv` |
| Table B1 (per dataset) | `tableB1_per_dataset.csv` | step 5 | `benchmark_all/`, both rules dirs |
| Table B2 (prior stats) | `tableB2_prior_stats.csv` | step 5 | both rules dirs |
| Figure 2 (benchmark) | `fig2_benchmark.pdf`, `fig2_benchmark_{a,b,c}.csv` | step 6 | Tables 4 and B1 |
| Figure 3 (case study) | `fig3_case.pdf`, `fig3_case_meta.json` | step 6 | `instr_canonical.jsonl`, refits three folds |

`instr_canonical.jsonl` is the per-route injection and abstention accounting. It is written by the
canonical ablation variant in step 2, through the `TAILOR_INSTRUMENT` hook.

Statistics are deterministic: the paired dataset bootstrap uses 10,000 resamples under a fixed
seed (`BOOT_SEED` in `experiments/paper/config.py`), so step 5 is byte-reproducible from unchanged
inputs. So is step 1: the random control seeds each draw from a blake2b digest of the dataset and
feature name, not from Python's salted `hash()`.

## LLM elicitation (offline, frozen)

All elicited artifacts are frozen under `results/`, so no LLM access is needed to reproduce any
number. To re-elicit, put AWS Bedrock credentials in a repo-root `.env`
(`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `MODEL_ID`) and run:

```bash
python -m experiments.lib.col_types                  # Kaggle column-type schemas (preprocessing)
python -m experiments.method.elicit_rules            # UCI prior JSONs
python -m experiments.method.elicit_rules --catalog kaggle   # Kaggle prior JSONs
```

One call per dataset at temperature 0. The elicitation card carries the dataset title, the target
name, the feature names, and, for the UCI suite, the provider's variable descriptions and units.
It carries no data value of any kind: no rows, no summary statistics, no target values, no split.
One prior is reused on every fold, so any summary statistic would be computed over rows that some
fold holds out. The column-type calibration for the Kaggle loader is a separate preprocessing step
and does read per-column describe statistics, which its own frozen JSONs record.

## Tests

```bash
python -m pytest tests/ -q
```
