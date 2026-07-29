"""Statistics for the paper tables.

Every statistic takes one model's per-dataset OOD ratio vector: arithmetic mean of ratios,
paired dataset bootstrap 95% CI (one shared index matrix across models, percentile method),
q50/q95 (numpy linear interpolation), W/T/L with tie tolerance 1e-4 on log ratios, two-sided
Wilcoxon signed-rank on log ratios with Pratt zeros, and Holm correction.
"""

import numpy as np
from scipy import stats as sps

from experiments.paper.config import BOOT_B, BOOT_SEED, TIE_TOL_LOG


def bootstrap_indices(n, b=BOOT_B, seed=BOOT_SEED):
    return np.random.default_rng(seed).integers(0, n, size=(b, n))


def mean_ci(r, idx):
    r = np.asarray(r, dtype=float)
    assert not np.isnan(r).any(), 'NaN ratio'
    boots = r[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(r.mean()), float(lo), float(hi)


def wtl(r, tol=TIE_TOL_LOG):
    logr = np.log(np.asarray(r, dtype=float))
    w = int((logr <= -tol).sum())
    t = int((np.abs(logr) < tol).sum())
    losses = int((logr >= tol).sum())
    assert w + t + losses == len(logr)
    return w, t, losses


def wilcoxon_log(r):
    logr = np.log(np.asarray(r, dtype=float))
    if np.all(logr == 0):
        return float('nan')
    return float(sps.wilcoxon(logr, zero_method='pratt', alternative='two-sided',
                              method='auto').pvalue)


def ratio_stats(r, idx) -> dict:
    """The OOD-ratio statistics reported per model row: mean + paired bootstrap CI, q50/q95,
    W/T/L, and the raw Wilcoxon p. ``idx`` is the shared bootstrap index matrix."""
    r = np.asarray(r, dtype=float)
    mean, lo, hi = mean_ci(r, idx)
    w, t, losses = wtl(r)
    return {'ood_mean': mean, 'ood_ci_lo': lo, 'ood_ci_hi': hi,
            'ood_q50': float(np.median(r)), 'ood_q95': float(np.quantile(r, 0.95)),
            'W': w, 'T': t, 'L': losses, 'p_raw': wilcoxon_log(r)}


def holm(pvalues: dict) -> dict:
    """Holm step-down over a {name: raw_p} family (NaN entries pass through)."""
    items = [(k, v) for k, v in pvalues.items() if not np.isnan(v)]
    m = len(items)
    items.sort(key=lambda kv: kv[1])
    adjusted, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[k] = running
    return {k: adjusted.get(k, float('nan')) for k in pvalues}
