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
extrapolation. The main comparison uses the canonical routing dimension \(k=1\); TAILOR and the
setting-matched Group A/B rows additionally have \(k=3,5\) ablations. Every table and figure in
the paper ships prebuilt under `results/paper/`, and every command that produced them is below.
No LLM access is needed to reproduce any number: the elicited priors are frozen under `results/`.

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
    specialists/        ridge / linear-tree wrappers + engression and CRAN RegEnRF adapter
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
    xtrapolation_corrector.py  paper-era Xtrapolation midpoint with the fold LGBM pilot
    config.py           protocol constants (k, quantiles, depth multipliers, W0, ...)
  paper/                paper-deliverables pipeline (writes results/paper/ only)
    groupb.py           CLI: Group B OOD-replacement correctors (Table 4)
    groupc.py           CLI: fail-closed clean Engression/RERF/Xtrapolation evaluation
    rules_variants.py   CLI: random / identity prior-variant writers (Table 5)
    ablation.py         CLI: orchestrates all ablation runs into results/paper/runs/
    analysis.py         CLI: builds Tables 3, 4, 5, 6, 7, B1, B2 from stored runs
    figures.py          CLI: builds Figure 2 (benchmark) and Figure 3 (case study)
    merge_rows.py       CLI: replace named rows in a stored table from another run of the same folds
    stats.py            bootstrap CI, win/tie/loss, Wilcoxon, Holm
    config.py           paper-side constants (row lists, bootstrap seed)
    runlog.py           progress log writer (results/paper/log.jsonl, runtime only)
tests/                  unit tests (pytest)
requirements-rerf.R     checksum-pinned isolated R package setup for the RERF row
third_party/
  xtrapolation/         vendored Xtrapolation (MIT); see VENDORED.md for the upstream commit
                        and every host edit/specialization made to it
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
Rscript requirements-rerf.R
```

UCI datasets download from the UCI repository on first use. To cache them locally
(recommended; all paper CLIs default to this path):

```bash
export UCI_CACHE_DIR=datasets/uci
```

Versions in `requirements.txt` are pinned to the environment used for the reported results.
`xgboost`, `catboost`, `quantile-forest`, `pygam`, `engression`/`torch`, and `adaXT`/`pydantic`
are optional to the generic benchmark: each baseline row is imported lazily, and a missing package
only drops that row. The clean Group-C runner is deliberately stricter and requires every one of
its dependencies. The RERF row additionally requires exact `RegEnRF`, `glmnet`, and
`randomForest` releases installed into gitignored `.groupc_r_lib/` by
`requirements-rerf.R`. RegEnRF and glmnet use checksum-pinned CRAN source archives. On the target
R 4.6 arm64 macOS laptop, randomForest uses the checksum-pinned official CRAN binary because its
source build requires an unavailable Fortran compiler; other platforms use the pinned source
archive and must have a working toolchain. Installation is staged and any package-install warning
is fatal, so an older same-version package elsewhere cannot be accepted after a failed build.
Bootstrap dependencies are resolved from compatible CRAN releases rather than falsely described
as archive-pinned. The runner requires all three direct packages to resolve inside the isolated
library, enforces their releases at fit and predict time, and records recursive R package
versions, build fields, DESCRIPTION hashes, library paths, artifact-marker checksum, and
R/BLAS/LAPACK runtime metadata before doing any model work.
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

Three published extrapolation-designed methods form Group C and are evaluated by a dedicated
fail-closed runner:

- `engression` uses the official Python package with a fixed published/default architecture,
  deterministic fit seed, and deterministic Monte-Carlo prediction seed.
- `rerf` calls the independently authored CRAN `RegEnRF` 1.0.0 package directly as a black box;
  Zhang, Nettleton and Zhu did not release author software. The fixed `lambda=0.1`, raw response,
  and underlying `glmnet`/`randomForest` defaults follow the package's documented example
  literally. For a single-feature fold only, the transport adds an exact copy of that feature so
  RegEnRF satisfies its `p>1` requirement without letting a zero dummy corrupt randomForest's
  default feature draws. This is explicitly an independent reference-package row, not the
  paper's CV-tuned RERF or an author implementation.
- `xtrapolation` uses the pinned current author engine with the fold LightGBM as pilot. It
  estimates derivatives over the complete retained outer-training support along the benchmark's
  declared shifted feature (canonical `k=1`), while every continuous feature remains available to
  both forests as conditioning information. It serves the Proposition-1 order-1 bound midpoint on
  every validation row. Its fixed configuration combines two declared paper-era real-data
  settings: 200 derivative trees, `min_samples_leaf=10`, and penalty 0 from the biomass grid, plus
  100 RF-nearest anchors and a 200-tree anchor forest from the abalone speed-up. It is a fixed
  hybrid on the 2026 engine (`adaXT==1.5.1`), not a reproduction of the historical
  `adaXT==1.0.0` forest weights. Rank-deficient local quadratics use the canonical Moore-Penrose
  minimum-norm member of the same unpenalized least-squares argmin; actual fallback and rank counts
  are recorded for every outer fold in checkpoint provenance.

The fixed configuration is intentional: Group A and the LightGBM reference are also fixed and
untuned. No Group-C method performs hyperparameter CV, so no outer-validation target can influence
training. The exact parameters, source commit, dependency versions, and finalized dataset hashes
are recorded in the completion manifest.

Do **not** use `run_benchmark --add` to publish Group C. That generic convenience path can drop a
failed row and preserve its stale stored predecessor. Instead run, from a clean committed tree:

```bash
python -m experiments.paper.groupc
```

The command atomically checkpoints each model/dataset unit under gitignored `.groupc_runs/` and
resumes only when its source/config/dependency/data fingerprint matches. It publishes nothing
until all three methods and a fresh LightGBM consistency twin cover the same 50 datasets. Final
artifacts are `groupc_rows.csv`, `groupc_rows_mean.csv`, `groupc_summary.csv`,
`groupc_fit_provenance.jsonl`, and `groupc_manifest.json` under `results/paper/`.
The manifest also hashes the current relevant implementation tree (`experiments/`,
`third_party/xtrapolation/`, and root `requirements*` files). Paper analysis recomputes that hash:
a result-only commit stays valid, while any later implementation or dependency-specification
change makes the completed run fail closed as stale.

Xtrapolation is the expensive row because it uses full support, full-feature forest conditioning,
and predicts every validation point. On the largest datasets its pinned 200+200 forests can take
hours per dataset on one CPU core. Its penalty-zero local-polynomial and bound calculations use
leaf sufficient statistics, sparse RF-neighbour supports, and exact bounded batches without
changing the current-engine estimator. The runner is resume-safe, and model/dataset shards are
supported:

```bash
python -m experiments.paper.groupc --models engression,rerf
python -m experiments.paper.groupc --models xtrapolation
python -m experiments.paper.groupc --finalize-only
```

The TAILOR row is included wherever a prior JSON exists in `results/uci_rules/` or
`results/kaggle_rules/`; a dataset whose prior abstains reproduces plain LightGBM exactly.

### The released benchmark tables

`results/benchmark_all/` (k=1) and `results/benchmark_all_k3/` (k=3) carry the mixed historical
benchmark rows. Group C in the main paper table is no longer read from that mixed file:
`analysis.py` requires the checksum-verified clean `results/paper/groupc_rows.csv`. Group A/B
inputs remain unchanged. The generic mixed tables can still be rebuilt for diagnostics:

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

Those `--add` commands are explicitly not the publication-quality Group-C workflow.
Accordingly, the `k=3` and `k=5` appendix builders do not read their historical Group-C rows:
those cells remain blank unless a separate, setting-matched clean runner is added. The completed
clean Group-C artifact authorizes only the canonical `k=1` main table.

## Reproducing the paper tables and figures

`results/paper/` ships with every deliverable already built. Regenerating end-to-end assumes
`results/benchmark_all/` and `results/benchmark_all_k3/` already exist, since every step below
reads them. Steps 1 to 5 are independent of each other; steps 6 and 7 read what they produce.

```bash
# 1. prior-variant JSON dirs (random / identity), seconds
python -m experiments.paper.rules_variants

# 2. ablation runs -> results/paper/runs/ (~2.5 h)
#    Nine gam-only splices plus the k=5 full run. Add --only <variant> to run one at a time.
python -m experiments.paper.ablation

# 3. the k=5 run needs its non-default rows spliced in, matching the k=1 and k=3 tables
python -m experiments.method.run_benchmark --catalog all --k 5 --out results/paper/runs/k5 \
    --add xgboost,catboost,gp_rbf,mlp,poly2,rerf,engression,xtrapolation

# 4. Clean Group C for the main k=1 table (resume-safe, potentially long)
python -m experiments.paper.groupc

# 5. Group B corrector rows, once per routing setting (~30 min each)
python -m experiments.paper.groupb
python -m experiments.paper.groupb --k 3 \
    --out results/paper/groupb_rows_k3.csv \
    --stored results/benchmark_all_k3/table_core_border_ood.csv
python -m experiments.paper.groupb --k 5 \
    --out results/paper/groupb_rows_k5.csv \
    --stored results/paper/runs/k5/table_core_border_ood.csv

# 6. Tables 3, 4, 5, 6, 7, B1, B2 (reads 1-5, seconds)
python -m experiments.paper.analysis

# 7. Figures 2 and 3 (reads 6; Figure 3 refits three folds, a few minutes)
python -m experiments.paper.figures
```

Step 5 must cover all three routing settings. `analysis.py` builds Table 4 from
`groupb_rows.csv`, Table 6 from `groupb_rows_k3.csv`, and Table 7 from `groupb_rows_k5.csv`; a
missing or short file is not an error, it silently emits that table's Group B block as
label-only placeholder rows.

The `--stored` table in step 5 must match `--k`. The train-OOD drop, and therefore the retained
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
| Table 3 (datasets) | `table3_datasets.csv` | step 6 | `benchmark_all/`, both rules dirs |
| Table 4 (main, k=1) | `table4_main.csv`, `table4_main_per_dataset.csv` | step 6 | unchanged Group A/TAILOR from `benchmark_all/`, `groupb_rows.csv`, clean `groupc_rows.csv` |
| Table 5 (ablations) | `table5_ablation.csv` | step 6 | `benchmark_all/`, `benchmark_all_k3/`, `runs/` |
| Table 6 (k=3) | `table_main_k3.csv`, `table_main_k3_per_dataset.csv` | step 6 | `benchmark_all_k3/`, `groupb_rows_k3.csv` |
| Table 7 (k=5) | `table_main_k5.csv`, `table_main_k5_per_dataset.csv` | step 6 | `runs/k5/`, `groupb_rows_k5.csv` |
| Table B1 (per dataset) | `tableB1_per_dataset.csv` | step 6 | `benchmark_all/`, both rules dirs |
| Table B2 (prior stats) | `tableB2_prior_stats.csv` | step 6 | both rules dirs |
| Figure 2 (benchmark) | `fig2_benchmark.pdf`, `fig2_benchmark_{a,b,c}.csv` | step 7 | Tables 4 and B1 |
| Figure 3 (case study) | `fig3_case.pdf`, `fig3_case_meta.json` | step 7 | `instr_canonical.jsonl`, refits three folds |

`instr_canonical.jsonl` is the per-route injection and abstention accounting. It is written by the
canonical ablation variant in step 2, through the `TAILOR_INSTRUMENT` hook.

Statistics are deterministic: the paired dataset bootstrap uses 10,000 resamples under a fixed
seed (`BOOT_SEED` in `experiments/paper/config.py`), so step 6 is byte-reproducible from unchanged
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
