"""Pin OpenMP to one thread for the whole test session.

torch (a dependency of the `engression` baseline row) and xgboost each bring their own OpenMP
runtime on macOS; with both loaded, an xgboost fit segfaults inside its numpy marshalling. The
crash is uncatchable and depends on module import order, so `pytest tests/` passing was luck of
alphabetical collection. Constraining OpenMP to one thread resolves it, and it costs nothing
semantically: every model in this benchmark is already pinned single-threaded (LGBM_PARAMS,
XGB_PARAMS, CATBOOST_PARAMS, QRF_PARAMS, and the engression shim's torch.set_num_threads(1)).
Measured: torch-then-xgboost-fit segfaults; the same code under OMP_NUM_THREADS=1 passes.
KMP_DUPLICATE_LIB_OK=TRUE does NOT fix it and is not used.

This is a hard assignment, NOT `os.environ.setdefault`. SLURM and many dev shells export
`OMP_NUM_THREADS` (commonly to the node's core count) before the test process ever starts, so
`setdefault` would honor that inherited value and skip the guard precisely when it is most
needed. Measured: with `OMP_NUM_THREADS` unset the guard works as described above; with
`OMP_NUM_THREADS=8` exported into the environment before collection, the process dies with
`OMP: Error #179: pthread_mutex_init failed` and exit code 139 (SIGSEGV) instead of the intended
single-thread fallback -- `run_xy`'s `except Exception` cannot catch a SIGSEGV, so one row's
crash takes down the whole run. Overriding unconditionally is therefore the only guard that holds
under a hostile (or merely SLURM-provided) inherited value.
"""

import os

os.environ['OMP_NUM_THREADS'] = '1'
