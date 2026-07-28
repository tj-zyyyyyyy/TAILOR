"""Figure deliverables: fig2 (benchmark, 3 panels) and fig3 (case study).

fig2 consumes the already-built table CSVs; fig3 reruns visually audited folds
from one winning, one veto/tie, and one losing dataset through the canonical
machinery (env unset), then plots anchor-aligned routing-only ICE ensembles
along the routing axis. PDFs + plot-ready CSVs go to results/paper/.

Usage: python -m experiments.paper.figures [--only fig2|fig3]
"""

import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.paper.config import PAPER_OUT, TABLE4_ROWS
from experiments.paper.runlog import task
from experiments.method.config import REPO_ROOT

os.environ.setdefault('UCI_CACHE_DIR', str(REPO_ROOT / 'datasets' / 'uci'))

# On the OOD stratum the direct-y/global replacement corrector is numerically the
# standalone specialist (recomposition identity), so the corrector curves are read
# from the Group A per-dataset columns.
REPL = ['ridge', 'lineartree', 'poly2', 'mlp']
# Models whose design target is beyond-range behavior. Panel (c) compares every method's mean
# against its upper tail, so these belong there; panel (b) stays at five curves for legibility.
XTRA_ROWS = [model for _, model, group in TABLE4_ROWS if group == 'X']
GROUPB_REPL = [model for _, model, group in TABLE4_ROWS if group == 'B']
ALL_CORRECTORS = list(dict.fromkeys(REPL + GROUPB_REPL))
LABEL = {'gam': 'TAILOR', 'ridge': 'Ridge corr.', 'lineartree': 'Linear-tree corr.',
         'poly2': 'Polynomial corr.', 'mlp': 'MLP corr.', 'lgbm': 'LightGBM'}
ECDF_COLORS = {'ridge': 'tab:blue', 'lineartree': 'tab:orange',
               'poly2': 'tab:green', 'mlp': 'tab:purple'}


def build_fig2():
    b1 = pd.read_csv(PAPER_OUT / 'tableB1_per_dataset.csv')
    per = pd.read_csv(PAPER_OUT / 'table4_main_per_dataset.csv', index_col=0)
    main = pd.read_csv(PAPER_OUT / 'table4_main.csv')

    a = b1[['dataset_key', 'lgbm_ood_over_core']].sort_values('lgbm_ood_over_core')
    a.to_csv(PAPER_OUT / 'fig2_benchmark_a.csv', index=False)
    per[['gam'] + [m for m in REPL if m in per.columns]].to_csv(PAPER_OUT / 'fig2_benchmark_b.csv')
    c = main.dropna(subset=['ood_mean'])[['model', 'row_label', 'ood_mean', 'ood_q95']]
    c.to_csv(PAPER_OUT / 'fig2_benchmark_c.csv', index=False)

    # font sizes and palette shared with Figure 3 for a consistent look
    COLOR = {'gam': '#FF3B30', 'lgbm': '#202833', 'ridge': '#2684FF',
             'lineartree': '#43C978', 'poly2': '#F4B400', 'mlp': '#A56EFF',
             'engression': '#00A3A3', 'rerf': '#C77DFF', 'xtrapolation': '#E8853A'}
    NAME = {'gam': 'TAILOR', 'lgbm': 'LightGBM', 'ridge': 'Ridge',
            'lineartree': 'Linear-tree', 'poly2': 'Polynomial', 'mlp': 'MLP',
            'engression': 'Engression', 'rerf': 'RERF', 'xtrapolation': 'Xtrapolation'}

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
    ax = axes[0]
    ax.bar(range(len(a)), a.lgbm_ood_over_core, width=0.9, color='#5b7fa6')
    ax.axhline(1.0, color='k', lw=0.8)
    med = a.lgbm_ood_over_core.median()
    ax.axhline(med, color='#b0413e', lw=1.0, ls='--', label=f'median {med:.2f}')
    ax.set_yscale('log')
    ax.set_xlabel('Dataset (sorted by ratio)')
    ax.set_ylabel(r'OOD-to-core RMSE ratio')
    ax.legend(frameon=False, fontsize=6)
    ax.set_title('(a) LightGBM degradation')

    ax = axes[1]
    for m in ['gam'] + [m for m in REPL if m in per.columns]:
        vals = np.sort(per[m].to_numpy())
        ax.step(vals, np.arange(1, len(vals) + 1) / len(vals), where='post',
                label=NAME[m], lw=1.8 if m == 'gam' else 1.0, color=COLOR[m])
    ax.axvline(1.0, color='k', lw=0.8)
    ax.set_xscale('log')
    ax.set_xlim(0.25, 20)          # the informative region; extreme baseline
    ax.set_xticks([0.25, 0.5, 1, 2, 5, 10, 20])   # tails continue off-axis
    ax.set_xticklabels(['0.25', '0.5', '1', '2', '5', '10', '20'])
    ax.set_xlabel('OOD RMSE ratio to LightGBM')
    ax.set_ylabel('Cumulative probability')
    ax.legend(frameon=False, fontsize=6, loc='lower right')
    ax.set_title('(b) Empirical CDF')

    ax = axes[2]
    XLIM, YLIM = (0.85, 4.2), (0.9, 12.0)
    show = c[c.model.isin(['lgbm', 'gam'] + REPL + XTRA_ROWS)]
    for _, row in show.iterrows():
        is_ours = row.model == 'gam'
        x = min(row.ood_mean, XLIM[1] * 0.97)
        y = min(row.ood_q95, YLIM[1] * 0.94)
        clipped = (x != row.ood_mean) or (y != row.ood_q95)
        ax.scatter(x, y, s=48 if is_ours else 28, color=COLOR.get(row.model, '#5b7fa6'),
                   marker='D' if is_ours else 'o', zorder=3)
        ax.annotate(NAME.get(row.model, row.row_label), (x, y), fontsize=6,
                    xytext=(-4, -9) if clipped else (5, -2 if row.model == 'lgbm' else 4),
                    textcoords='offset points',
                    ha='right' if clipped else 'left')
    ax.axvline(1.0, color='k', lw=0.6, ls=':')
    ax.axhline(1.0, color='k', lw=0.6, ls=':')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_xticks([0.9, 1, 1.5, 2, 3, 4])
    ax.set_xticklabels(['0.9', '1', '1.5', '2', '3', '4'])
    ax.set_yticks([1, 2, 5, 10])
    ax.set_yticklabels(['1', '2', '5', '10'])
    ax.set_xlabel('Mean OOD RMSE ratio')
    ax.set_ylabel(r'95th percentile of OOD RMSE ratio')
    ax.set_title('(c) Mean–tail risk trade-off')

    for ax in axes:
        ax.title.set_fontsize(8)
        ax.xaxis.label.set_fontsize(7)
        ax.yaxis.label.set_fontsize(7)
        ax.tick_params(labelsize=6.5, color='#64748B', labelcolor='#202833', width=0.65)
        for spine in ax.spines.values():
            spine.set_color('#64748B')
            spine.set_linewidth(0.65)

    fig.tight_layout()
    fig.savefig(PAPER_OUT / 'fig2_benchmark.pdf')
    plt.close(fig)


# Ordered, visually-audited fallbacks for a descriptive mechanism figure.
# W/T/L is defined only over held-out OOD observations inside the displayed
# routing window; it is not a pooled benchmark result or a whole-fold claim.
# The tie pool contains slope-veto cases (never direction=0 / zero-confidence
# abstentions).
CASE_CANDIDATES = {
    'win': (
        ('insurance_usa', 4),
        ('auto_mpg', 0),
        ('tehran_house', 0),
        ('cars_scraped', 0),
        ('real_estate', 0),
    ),
    'tie': (
        ('airfoil', 2),
        ('life_exp', 2),
    ),
    'loss': (
        ('life_exp_wb', 2),
        ('auto_mpg', 1),
        ('life_exp_who', 0),
        ('life_exp_who', 1),
    ),
}
N_CASE_SEEDS = 20
N_SHOWN_CASE_PATHS = 6
N_CASE_GRID = 520
CASE_MEDIAN_LW = 1.05
TAILOR_MEDIAN_LW = 1.20
TAILOR_JUMP_LW = 2.00

CASE_COLORS = {
    'LightGBM': '#202833',
    'TAILOR': '#FF3B30',
    'Ridge corr.': '#2684FF',
    'Linear-tree corr.': '#43C978',
    'Polynomial corr.': '#F4B400',
    'MLP corr.': '#A56EFF',
}
CASE_LINESTYLES = {
    # Line style carries one semantic distinction only: the black dashed
    # reference versus solid colored alternatives.
    'LightGBM': (0, (5, 2.4)),
    'TAILOR': '-',
    'Ridge corr.': '-',
    'Linear-tree corr.': '-',
    'Polynomial corr.': '-',
    'MLP corr.': '-',
}
CASE_DATASET_TITLES = {
    'auto_mpg': 'Auto MPG',
    'airfoil': 'Airfoil',
    'insurance_usa': 'Medical insurance',
    'life_exp_wb': 'Life exp. (WB)',
    'life_exp_who': 'Life exp. (WHO)',
}
CASE_ROUTE_LABELS = {
    'displacement': 'displacement (standardized)',
    'suction-side-displacement-thickness': 'suction-side thickness (standardized)',
    'risk_score': 'risk score (standardized)',
    'Communicable': 'communicable burden (standardized)',
    'Under_five_deaths': 'under-five deaths (standardized)',
}


def _instrument_cause(key, fold_i):
    path = PAPER_OUT / 'instr_canonical.jsonl'
    if not path.exists():
        return None
    recs = [json.loads(line) for line in path.read_text().splitlines()]
    causes = sorted({r['cause'] for r in recs
                     if r['dataset'] == key and int(r['fold']) == int(fold_i)})
    return '+'.join(causes) if causes else None


def _prepare_case(key, kind, fold_i, priors):
    """Fit one source fold and retain every object needed by the ICE mechanism panel."""
    from experiments.lib.base_lgbm import fit_base_lgbm, predict_lgbm
    from experiments.lib.baselines import make_baseline
    from experiments.lib.data import load_raw_features
    from experiments.lib.splits import kfold_indices
    from experiments.method.config import (
        CV_SPLITS,
        GAM_MAX_SYNTH,
        K_DEFAULT,
        Q_BORDER,
        Q_OOD,
        RANDOM_STATE,
    )
    from experiments.method.fold_setup import prepare_fold
    from experiments.method.gam_generator import (
        _fan_gijbels_fit,
        _link_scale_derivative,
        _support_eps,
        _threshold_geometry,
        generate_synthetic_ood,
    )

    X, y = load_raw_features(key)
    splits = list(kfold_indices(X, CV_SPLITS, RANDOM_STATE))
    tr_idx, val_idx = splits[fold_i]
    fold = prepare_fold(X, y, tr_idx, val_idx, K_DEFAULT, Q_BORDER, Q_OOD)
    route = fold.feats[0]
    tau_border, tau_ood, scale = _threshold_geometry(fold, route)

    base = fit_base_lgbm(fold.Z_tr, fold.y_tr)
    prior = priors[key]
    Z_syn, y_syn, w_syn = generate_synthetic_ood(fold, prior.smooths, prior.link, base)
    y_syn = np.asarray(y_syn, dtype=float)
    w_syn = np.asarray(w_syn, dtype=float)

    if len(Z_syn):
        # Match predict_gam: a deterministic cap bounds the retraining mass; predictions unclipped.
        Z_fit, y_fit, w_fit = Z_syn, y_syn, w_syn
        if len(Z_fit) > GAM_MAX_SYNTH:
            sel = np.sort(np.random.default_rng(RANDOM_STATE).choice(
                len(Z_fit), GAM_MAX_SYNTH, replace=False))
            Z_fit = Z_fit.iloc[sel].reset_index(drop=True)
            y_fit, w_fit = y_fit[sel], w_fit[sel]
        X_aug = pd.concat([fold.Z_tr, Z_fit], ignore_index=True)
        y_aug = np.concatenate([np.asarray(fold.y_tr, dtype=float), y_fit])
        w_aug = np.concatenate([np.ones(len(fold.Z_tr)), w_fit])
        aug = fit_base_lgbm(X_aug, pd.Series(y_aug), sample_weight=w_aug)
    else:
        aug = base

    ood_mask = fold.strata_val == 'ood'
    pred_base_val = predict_lgbm(base, fold.Z_val)
    pred_tail_val = predict_lgbm(aug, fold.Z_val)
    pred_tail_val.loc[~ood_mask] = pred_base_val.loc[~ood_mask]

    specialists = {}
    for sp, lab in (('ridge', 'Ridge corr.'), ('lineartree', 'Linear-tree corr.'),
                    ('poly2', 'Polynomial corr.'), ('mlp', 'MLP corr.')):
        try:
            model = make_baseline(sp).fit(fold.Z_tr, fold.y_tr)
            specialists[lab] = model
        except Exception:
            pass

    # Figure 3 is a local mechanism illustration. Its W/T/L labels are defined
    # on the exact routing window shown, not on every OOD observation in this
    # source fold and not on the five-fold pooled benchmark.
    display_hi_data = tau_ood + 3.0 * scale
    if len(Z_syn):
        display_hi_data = max(
            display_hi_data, float(Z_syn[route].max()))
    display_ood_mask = (
        ood_mask
        & (fold.Z_val[route] >= tau_ood)
        & (fold.Z_val[route] <= display_hi_data)
    )
    y_local = fold.y_val[display_ood_mask].to_numpy(dtype=float)
    pred_base_local = pred_base_val[display_ood_mask].to_numpy(dtype=float)
    base_local_rmse = float(np.sqrt(np.mean(
        (y_local - pred_base_local) ** 2)))
    local_ratios = {
        'LightGBM': 1.0,
        'TAILOR': float(np.sqrt(np.mean(
            (y_local - pred_tail_val[display_ood_mask].to_numpy(dtype=float)) ** 2))
            / base_local_rmse),
    }
    for lab, model in specialists.items():
        pred = model.predict(fold.Z_val)[display_ood_mask].to_numpy(dtype=float)
        local_ratios[lab] = float(np.sqrt(np.mean(
            (y_local - pred) ** 2)) / base_local_rmse)

    spec = prior.smooths.get(route)
    slope_evidence = {}
    if spec is not None:
        eps = _support_eps(fold, prior.link)
        for scope in ('global', 'threshold'):
            fit = _fan_gijbels_fit(
                fold.Z_tr[route].to_numpy(dtype=float),
                fold.y_tr.to_numpy(dtype=float),
                tau_border, tau_ood, scale, 1, scope)
            if fit.available:
                link_derivative = _link_scale_derivative(fit, 1, prior.link, eps)
                slope_evidence[scope] = {
                    'link_scale': float(link_derivative),
                    'target_direction': float(
                        link_derivative * prior.link.orientation),
                }
    cause = _instrument_cause(key, fold_i)
    if len(Z_syn):
        cause = 'inject'
    elif (spec is not None and spec.active and spec.confidence > 0
          and {'global', 'threshold'} <= slope_evidence.keys()):
        directed = [
            spec.direction * slope_evidence[scope]['target_direction']
            for scope in ('global', 'threshold')
        ]
        if min(directed) <= 0:
            cause = 'slope_veto'

    return {
        'key': key,
        'kind': kind,
        'fold_i': fold_i,
        'n_features': X.shape[1],
        'fold': fold,
        'route': route,
        'tau_border': tau_border,
        'tau_ood': tau_ood,
        'scale': scale,
        'base': base,
        'aug': aug,
        'specialists': specialists,
        'Z_syn': Z_syn,
        'y_syn': y_syn,
        'w_syn': w_syn,
        'ood_mask': ood_mask,
        'display_ood_mask': display_ood_mask,
        'display_hi_data': display_hi_data,
        'local_ratios': local_ratios,
        'cause': cause,
        'prior_spec': spec,
        'prior_link': prior.link,
        'slope_evidence': slope_evidence,
    }


def _case_is_valid(case):
    """Check the descriptive W/T/L relation inside the exact shown window."""
    kind = case['kind']
    if int(case['display_ood_mask'].sum()) < 10:
        return False
    if kind == 'win':
        displayed = [LABEL[m] for m in REPL]
        local_values = np.asarray(
            [case['local_ratios'].get(lab, np.nan) for lab in displayed],
            dtype=float)
        local_ok = (case['local_ratios']['TAILOR'] < 1.0
                    and np.all(np.isfinite(local_values))
                    and case['local_ratios']['TAILOR']
                    < float(np.min(local_values)))
        synthetic_ok = (len(case['y_syn']) > 0
                        and np.unique(np.round(case['y_syn'], 10)).size > 4)
        return bool(local_ok and synthetic_ok)
    if kind == 'tie':
        return bool(case['cause'] == 'slope_veto'
                    and len(case['y_syn']) == 0
                    and np.isclose(case['local_ratios']['TAILOR'], 1.0))
    displayed = [LABEL[m] for m in REPL]
    local_values = np.asarray(
        [case['local_ratios'].get(lab, np.nan) for lab in displayed],
        dtype=float)
    return bool(case['local_ratios']['TAILOR'] > 1.0
                and np.all(np.isfinite(local_values))
                and case['local_ratios']['TAILOR']
                < float(np.min(local_values))
                and len(case['y_syn']) > 0)


def _select_cases(priors):
    selected = []
    for kind in ('win', 'tie', 'loss'):
        for key, fold_i in CASE_CANDIDATES[kind]:
            case = _prepare_case(key, kind, fold_i, priors)
            if _case_is_valid(case):
                selected.append(case)
                break
        else:
            raise RuntimeError(f'no valid Figure 3 {kind} candidate')
    return selected


def _representative_seeds(fold, route, n=N_CASE_SEEDS):
    """Deterministic, route-stratified real seeds from the frozen border band."""
    seeds = fold.Z_tr[fold.border_bands[route]].sort_values(route)
    if len(seeds) <= n:
        return seeds.copy()
    positions = np.unique(np.rint(np.linspace(0, len(seeds) - 1, n)).astype(int))
    return seeds.iloc[positions].copy()


def _routing_only_ice_predictions(case):
    """Predictions over paired, anchor-aligned routing-only ICE paths.

    Each real border seed is conditionally transported exactly once to depth
    zero. Its resulting auxiliary profile is then frozen over the whole grid;
    only the routing coordinate changes. Thus every column is the same paired
    seed at every depth, and plain LightGBM must be constant beyond tau_ood.
    Returned arrays have shape (n_grid, n_seed).
    """
    from experiments.lib.base_lgbm import predict_lgbm
    from experiments.method.gam_generator import _conditional_slopes, _transport

    fold, route = case['fold'], case['route']
    tau_border, tau_ood, scale = case['tau_border'], case['tau_ood'], case['scale']
    seeds = _representative_seeds(fold, route)
    slopes = _conditional_slopes(fold, route)
    if slopes is None:
        raise RuntimeError(f'{case["key"]}: conditional path unavailable')

    band_width = max(tau_ood - tau_border, 0.25)
    grid_lo = max(float(fold.Z_tr[route].quantile(0.05)),
                  tau_border - 0.75 * band_width)
    grid_hi_data = case['display_hi_data']
    grid_hi = grid_hi_data + 0.025 * (grid_hi_data - grid_lo)
    grid = np.unique(np.concatenate([
        np.linspace(grid_lo, grid_hi, N_CASE_GRID - 2),
        np.asarray([tau_border, tau_ood]),
    ]))
    anchor_profiles = _transport(
        seeds, route, tau_ood, scale, slopes, 0.0)
    blocks = []
    for route_value in grid:
        block = anchor_profiles.copy()
        block[route] = route_value
        blocks.append(block)
    path_frame = pd.concat(blocks, ignore_index=True)
    shape = (len(grid), len(seeds))

    base = predict_lgbm(case['base'], path_frame).to_numpy(dtype=float).reshape(shape)
    aug = predict_lgbm(case['aug'], path_frame).to_numpy(dtype=float).reshape(shape)

    is_ood = grid[:, None] >= tau_ood
    predictions = {
        'LightGBM': base,
        'TAILOR': np.where(is_ood, aug, base),
    }
    for lab, model in case['specialists'].items():
        ext = model.predict(path_frame).to_numpy(dtype=float).reshape(shape)
        # Specialists replace LightGBM only OOD. Their pre-threshold deployment
        # is the base curve already drawn above, so draw this raw surface only
        # from tau_OOD onward.
        predictions[lab] = ext
    return grid, seeds, predictions


def _summaries(predictions):
    return {
        lab: {
            'q10': np.quantile(values, 0.10, axis=1),
            'median': np.median(values, axis=1),
            'q90': np.quantile(values, 0.90, axis=1),
        }
        for lab, values in predictions.items()
    }


def _case_ylim(case, grid, summaries):
    fold, route = case['fold'], case['route']
    in_window = ((fold.Z_tr[route] >= grid[0]) & (fold.Z_tr[route] <= grid[-1]))
    values = [
        fold.y_tr[in_window].to_numpy(dtype=float),
        fold.y_val[case['display_ood_mask']].to_numpy(dtype=float),
    ]
    if len(case['y_syn']):
        values.append(case['y_syn'])
    ood_grid = grid >= case['tau_ood']
    for lab, summary in summaries.items():
        use = (np.ones(len(grid), dtype=bool)
               if lab in ('LightGBM', 'TAILOR') else ood_grid)
        values.extend([
            summary['q10'][use],
            summary['median'][use],
            summary['q90'][use],
        ])
    values = np.concatenate([v[np.isfinite(v)] for v in values if len(v)])
    lo, hi = np.quantile(values, [0.005, 0.995])
    # Held-out OOD observations, canonical synthetic labels, and every drawn
    # 10%-90% summary band are evidence, not decoration: never hide them behind
    # a robust axis crop.
    must_show = [
        fold.y_val[case['display_ood_mask']].to_numpy(dtype=float)]
    if len(case['y_syn']):
        must_show.append(case['y_syn'])
    for lab, summary in summaries.items():
        use = (np.ones(len(grid), dtype=bool)
               if lab in ('LightGBM', 'TAILOR') else ood_grid)
        must_show.extend([summary['q10'][use], summary['q90'][use]])
    must_show = np.concatenate(must_show)
    lo = min(float(lo), float(np.min(must_show)))
    hi = max(float(hi), float(np.max(must_show)))
    if hi <= lo:
        lo, hi = float(np.min(values)), float(np.max(values) + 1.0)
    pad = 0.08 * (hi - lo)
    return lo - pad, hi + pad


def _shown_synthetic_indices(case, seeds):
    """Rows for the selected seeds across every canonical synthetic depth."""
    if not len(case['Z_syn']):
        return np.asarray([], dtype=int)
    original = case['fold'].Z_tr[case['fold'].border_bands[case['route']]]
    positions = original.index.get_indexer(seeds.index)
    if np.any(positions < 0) or len(case['Z_syn']) % len(original):
        return np.arange(len(case['Z_syn']), dtype=int)
    n_blocks = len(case['Z_syn']) // len(original)
    return np.concatenate([
        block * len(original) + positions for block in range(n_blocks)
    ]).astype(int)


def _case_panel(ax, case):
    grid, seeds, predictions = _routing_only_ice_predictions(case)
    summaries = _summaries(predictions)
    fold, route = case['fold'], case['route']
    tau_border, tau_ood = case['tau_border'], case['tau_ood']

    in_window = ((fold.Z_tr[route] >= grid[0]) & (fold.Z_tr[route] <= grid[-1]))
    train = fold.Z_tr.loc[in_window]
    train_y = fold.y_tr.loc[in_window]
    if len(train) > 800:
        keep = np.sort(np.random.default_rng(2027).choice(
            len(train), 800, replace=False))
        train, train_y = train.iloc[keep], train_y.iloc[keep]
    ax.scatter(
        train[route], train_y, s=7,
        facecolor='#F1F5F9', edgecolor='#A8B2C1', linewidths=0.34,
        alpha=0.5, label='train (retained)', zorder=1)
    ood = case['display_ood_mask']
    ax.scatter(
        fold.Z_val.loc[ood, route], fold.y_val.loc[ood], s=9,
        facecolor='#6B7280', edgecolor='#5D6572', linewidth=0.28, alpha=0.5,
        label='held-out OOD', zorder=5)

    if len(case['y_syn']):
        syn = case['Z_syn']
        ids = _shown_synthetic_indices(case, seeds)
        visible = ((syn.iloc[ids][route] >= grid[0])
                   & (syn.iloc[ids][route] <= grid[-1])).to_numpy()
        ids = ids[visible]
        ax.scatter(
            syn.iloc[ids][route], case['y_syn'][ids], s=10,
            marker='D', facecolor='#52D6E2', edgecolor='#167985',
            alpha=0.5, linewidths=0.42,
            label='synthetic', zorder=5)

    order = ['Ridge corr.', 'Linear-tree corr.', 'Polynomial corr.', 'MLP corr.',
             'LightGBM', 'TAILOR']
    for lab in [m for m in order if m in predictions]:
        color = CASE_COLORS[lab]
        step_model = lab in ('LightGBM', 'TAILOR')
        use = (np.ones(len(grid), dtype=bool) if step_model
               else grid >= tau_ood)
        x = grid[use]
        band_alpha = (0.065 if lab == 'TAILOR'
                      else 0.040 if lab == 'LightGBM' else 0.035)
        ax.fill_between(
            x, summaries[lab]['q10'][use], summaries[lab]['q90'][use],
            color=color, alpha=band_alpha,
            step='post' if step_model else None, linewidth=0, zorder=2)
        n_paths = predictions[lab].shape[1]
        shown_paths = np.unique(np.rint(np.linspace(
            0, n_paths - 1, min(N_SHOWN_CASE_PATHS, n_paths))).astype(int))
        for seed_i in shown_paths:
            ax.plot(
                x, predictions[lab][use, seed_i],
                color=color, lw=0.34 if not step_model else 0.38,
                alpha=0.105 if not step_model else 0.080,
                drawstyle='steps-post' if step_model else 'default', zorder=3)
        if step_model:
            median = summaries[lab]['median'][use]
            ax.step(
                x, median, where='post',
                color=color, ls=CASE_LINESTYLES[lab],
                lw=TAILOR_MEDIAN_LW if lab == 'TAILOR' else CASE_MEDIAN_LW,
                solid_capstyle='butt', solid_joinstyle='miter',
                label=lab, zorder=8 if lab == 'TAILOR' else 9)
            if lab == 'TAILOR':
                # ax.step already preserves the exact tree predictions. Reinforce
                # only its genuine OOD jump edges so the staircase survives
                # reduction to the final 7-inch paper width.
                jumps = np.flatnonzero(
                    np.round(median[1:], 10) != np.round(median[:-1], 10))
                jumps = jumps[x[jumps + 1] >= tau_ood]
                if len(jumps):
                    ax.vlines(
                        x[jumps + 1], median[jumps], median[jumps + 1],
                        color=color, lw=TAILOR_JUMP_LW, alpha=1.0, zorder=10)
        else:
            ax.plot(
                x, summaries[lab]['median'][use],
                color=color, ls=CASE_LINESTYLES[lab], lw=CASE_MEDIAN_LW,
                label=lab, zorder=7)

    ax.axvline(tau_border, color='#94A3B8', lw=0.75, ls=':', zorder=4)
    ax.axvline(tau_ood, color='#475569', lw=0.85, ls=':', zorder=4)
    ax.text(tau_border, 0.985, r'$\tau_B$', transform=ax.get_xaxis_transform(),
            ha='right', va='top', fontsize=6, color='#64748B')
    ax.text(tau_ood, 0.985, r'$\tau_{\mathrm{OOD}}$', transform=ax.get_xaxis_transform(),
            ha='left', va='top', fontsize=6, color='#334155')
    ax.set_xlim(grid[0], grid[-1])
    ylim = _case_ylim(case, grid, summaries)
    ax.set_ylim(*ylim)
    panel_name = {
        'win': '(a) Win mechanism',
        'tie': '(b) Veto / tie mechanism',
        'loss': '(c) Loss mechanism',
    }[case['kind']]
    dataset_title = CASE_DATASET_TITLES.get(
        case['key'], case['key'].replace('_', ' '))
    route_label = CASE_ROUTE_LABELS.get(
        route, f'{route.replace("_", " ")} (standardized)')
    ax.set_title(f'{panel_name}: {dataset_title}', fontsize=8)
    ax.set_xlabel(route_label, fontsize=7)
    ax.tick_params(labelsize=6.5, color='#64748B', labelcolor='#202833',
                   width=0.65)
    for spine in ax.spines.values():
        spine.set_color('#64748B')
        spine.set_linewidth(0.65)

    ratio = case['local_ratios']['TAILOR']
    displayed_corrector_ratios = [
        case['local_ratios'][LABEL[name]]
        for name in REPL if LABEL[name] in case['local_ratios']]
    best_corrector_ratio = min(displayed_corrector_ratios)
    if case['kind'] == 'tie':
        note = 'TAILOR 1.00 = LGBM 1.00'
    elif case['kind'] == 'win':
        note = (f'TAILOR {ratio:.2f} < best corr. '
                f'{best_corrector_ratio:.2f} < LGBM 1.00')
    else:
        note = (f'LGBM 1.00 < TAILOR {ratio:.2f} < best corr. '
                f'{best_corrector_ratio:.2f}')
    ax.text(0.5, 0.012, note, transform=ax.transAxes, fontsize=5.15,
            ha='center', va='bottom',
            bbox=dict(boxstyle='round,pad=0.16', facecolor='white',
                      edgecolor='#BBBBBB', alpha=0.96),
            zorder=20)

    ood_grid = grid >= tau_ood
    drawn_curve_values = []
    tree_levels = {}
    for lab, summary in summaries.items():
        use = (np.ones(len(grid), dtype=bool)
               if lab in ('LightGBM', 'TAILOR') else ood_grid)
        drawn_curve_values.extend([
            summary['q10'][use],
            summary['median'][use],
            summary['q90'][use],
        ])
        if lab in ('LightGBM', 'TAILOR'):
            tree_levels[lab] = int(np.unique(np.round(
                summary['median'][ood_grid], 8)).size)
    drawn_curve_values = np.concatenate(drawn_curve_values)
    route_ood = fold.Z_val.loc[
        case['display_ood_mask'], route].to_numpy(dtype=float)
    y_ood = fold.y_val.loc[
        case['display_ood_mask']].to_numpy(dtype=float)
    qa = {
        'n_border_seeds': int(case['fold'].border_bands[route].sum()),
        'n_shown_routing_only_ice_paths_per_model': int(min(
            N_SHOWN_CASE_PATHS, len(seeds))),
        'lgbm_max_ood_range_across_ice_paths': float(np.max(
            np.ptp(predictions['LightGBM'][ood_grid], axis=0))),
        'lgbm_ood_median_range': float(np.ptp(
            summaries['LightGBM']['median'][ood_grid])),
        'lgbm_ood_q10_range': float(np.ptp(
            summaries['LightGBM']['q10'][ood_grid])),
        'lgbm_ood_q90_range': float(np.ptp(
            summaries['LightGBM']['q90'][ood_grid])),
        'n_shown_synthetic': int(len(ids)) if len(case['y_syn']) else 0,
        'tree_median_levels_ood': tree_levels,
        'n_curve_summary_values_outside_y_axis': int(np.sum(
            (drawn_curve_values < ylim[0])
            | (drawn_curve_values > ylim[1]))),
        'n_ood_points_outside_axes': int(np.sum(
            (route_ood < grid[0]) | (route_ood > grid[-1])
            | (y_ood < ylim[0]) | (y_ood > ylim[1]))),
    }
    return grid, seeds, summaries, qa


def build_fig3():
    from experiments.method.run_benchmark import _load_priors

    priors, _ = _load_priors(['uci', 'kaggle'])
    cases = _select_cases(priors)
    # Match the AAAI figure* print width (0.96 * 7 in) so typography is
    # evaluated at its final physical size rather than shrunk by about 50%.
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.55))
    meta = {}
    for ax, case in zip(axes, cases):
        _, seeds, _, qa = _case_panel(ax, case)
        spec = case['prior_spec']
        meta[case['kind']] = {
            'dataset': case['key'],
            'source_fold': case['fold_i'],
            'mechanism_only': True,
            'shown_window_outcome': case['kind'],
            'shown_window_definition': {
                'lower': 'tau_ood',
                'upper': 'max(tau_ood + 3 * retained_scale, max_synthetic_route)',
                'route_upper_value': case['display_hi_data'],
                'n_held_out_ood': int(case['display_ood_mask'].sum()),
            },
            'route': case['route'],
            'n_features': case['n_features'],
            'n_fold_ood': int(case['ood_mask'].sum()),
            'ice_design': 'anchor_aligned_routing_only',
            'n_ice_seeds': len(seeds),
            'n_synthetic': len(case['y_syn']),
            'n_unique_synthetic_x': int(
                case['Z_syn'].round(10).drop_duplicates().shape[0]),
            'n_unique_synthetic_y': int(np.unique(np.round(case['y_syn'], 10)).size),
            'cause': case['cause'],
            'prior': {
                'direction': spec.direction if spec is not None else None,
                'regime': spec.regime if spec is not None else None,
                'confidence': spec.confidence if spec is not None else None,
                'support': case['prior_link'].support,
            },
            'slope_evidence': case['slope_evidence'],
            'shown_window_ratios': case['local_ratios'],
            'visual_qa': qa,
        }
    axes[0].set_ylabel('target', fontsize=7)
    handles, labels = axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    data_labels = ['train (retained)', 'held-out OOD', 'synthetic']
    model_labels = ['LightGBM', 'TAILOR', 'Ridge corr.', 'Linear-tree corr.',
                    'Polynomial corr.', 'MLP corr.']
    fig.legend([by_label[x] for x in data_labels if x in by_label],
               [x for x in data_labels if x in by_label],
               loc='lower center', bbox_to_anchor=(0.5, 0.098),
               ncol=3, frameon=False, fontsize=6, columnspacing=1.2,
               handlelength=1.8)
    fig.legend([by_label[x] for x in model_labels if x in by_label],
               [x for x in model_labels if x in by_label],
               loc='lower center', bbox_to_anchor=(0.5, 0.004),
               ncol=3, frameon=False, fontsize=6, columnspacing=1.0,
               handlelength=2.5)
    fig.tight_layout(rect=(0, 0.19, 1, 1))
    fig.savefig(PAPER_OUT / 'fig3_case.pdf')
    plt.close(fig)
    (PAPER_OUT / 'fig3_case_meta.json').write_text(json.dumps(meta, indent=2) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None)
    args = ap.parse_args()
    if args.only in (None, 'fig2'):
        with task('figures', fig='fig2'):
            build_fig2()
    if args.only in (None, 'fig3'):
        with task('figures', fig='fig3'):
            build_fig3()


if __name__ == '__main__':
    main()
