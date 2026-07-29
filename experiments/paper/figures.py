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
from matplotlib.text import Text
import numpy as np
import pandas as pd

from experiments.lib.evaluation.aggregation import safe_ratio
from experiments.lib.evaluation.metrics import rmse_from_pooled_sq, squared_errors
from experiments.paper.config import GROUPB_SPECIALISTS, INSTR_JSONL, PAPER_OUT, TABLE4_ROWS
from experiments.paper.runlog import task
from experiments.method.config import REPO_ROOT

os.environ.setdefault('UCI_CACHE_DIR', str(REPO_ROOT / 'datasets' / 'uci'))

# On the OOD stratum the direct-y/global replacement corrector equals the standalone specialist
# (recomposition identity), so the corrector curves come from the Group A per-dataset columns.
# XTRA_ROWS holds the beyond-range-designed models, drawn beside the Group A replacements.
XTRA_ROWS = [model for _, model, group in TABLE4_ROWS if group == 'X']
REPL = list(GROUPB_SPECIALISTS)
FIG2B_ROWS = ['gam'] + REPL + XTRA_ROWS


def _fmt_ratio(value):
    """Ratios printed inside a figure: one decimal until they are large enough not to need it."""
    return f'{value:.0f}' if value >= 10 else f'{value:.1f}'


# Both figures are drawn at 7 in and included at \columnwidth (239.39 pt), so the page shows
# them at 0.475 scale and every size below is a drawn size that the reader sees at 0.475 of it.
# The floor is therefore set on the printed size: 12 pt drawn is the smallest thing allowed
# anywhere, and the body sizes sit well above it.
FIG_MIN_PT = 15.0       # tick labels, axis labels, legends  -> 7.1 pt printed
FIG_TITLE_PT = 17.0     # panel titles                       -> 8.1 pt printed
FIG_NOTE_PT = 13.0      # in-panel annotations and callouts  -> 6.2 pt printed
# Mathtext renders sub- and superscripts at 0.7 of the surrounding size, so a threshold marker
# has to be drawn larger for its subscript to clear the floor: 18 * 0.7 = 12.6 pt.
FIG_TAU_PT = 18.0


def build_fig2():
    b1 = pd.read_csv(PAPER_OUT / 'tableB1_per_dataset.csv')
    per = pd.read_csv(PAPER_OUT / 'table4_main_per_dataset.csv', index_col=0)
    main = pd.read_csv(PAPER_OUT / 'table4_main.csv')

    a = b1[['dataset_key', 'lgbm_ood_over_core']].sort_values('lgbm_ood_over_core')
    a.to_csv(PAPER_OUT / 'fig2_benchmark_a.csv', index=False)
    per[[m for m in FIG2B_ROWS if m in per.columns]].to_csv(PAPER_OUT / 'fig2_benchmark_b.csv')
    c = main.dropna(subset=['ood_mean'])[['model', 'row_label', 'ood_mean',
                                          'ood_ci_lo', 'ood_ci_hi', 'ood_q95']]
    c.to_csv(PAPER_OUT / 'fig2_benchmark_c.csv', index=False)

    # font sizes and palette shared with Figure 3 for a consistent look
    COLOR = {'gam': '#FF3B30', 'lgbm': '#202833', 'ridge': '#2684FF',
             'lineartree': '#43C978', 'poly2': '#F4B400', 'mlp': '#A56EFF',
             'engression': '#0F766E', 'rerf': '#B5179E', 'xtrapolation': '#8B5E3C'}
    NAME = {'gam': 'TAILOR', 'lgbm': 'LightGBM', 'ridge': 'Ridge',
            'lineartree': 'Linear-tree', 'poly2': 'Polynomial', 'mlp': 'MLP',
            'engression': 'Engression', 'rerf': 'RERF', 'xtrapolation': 'Xtrapolation'}

    # Panel (c) carries seven in-frame callouts and a two-row off-scale strip, so it takes the
    # width those need; (a) and (b) read from their shapes and stay narrow.
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.6),
                         gridspec_kw={'width_ratios': [1.0, 1.0, 2.3]})
    ax = axes[0]
    ax.bar(range(len(a)), a.lgbm_ood_over_core, width=0.9, color='#5b7fa6')
    ax.axhline(1.0, color='k', lw=0.8)
    med = a.lgbm_ood_over_core.median()
    ax.axhline(med, color='#b0413e', lw=1.0, ls='--')
    ax.set_yscale('log')
    # Decade labels would put the exponent digit at 0.7 of the tick size, under the floor, so
    # the ticks are written out; the reference line keeps its value beside it instead of in a key.
    ax.set_yticks([1, 2, 5, 10, 20])
    ax.set_yticklabels(['1', '2', '5', '10', '20'])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, integer=True))
    ax.text(0.04, med, f'median\n{med:.2f}', transform=ax.get_yaxis_transform(),
            color='#b0413e', fontsize=FIG_NOTE_PT, ha='left', va='bottom', linespacing=1.05)
    ax.set_xlabel('Dataset (sorted)')
    ax.set_ylabel('OOR / core RMSE')
    ax.set_title('(a) Degradation')

    ax = axes[1]
    for m in [m for m in FIG2B_ROWS if m in per.columns]:
        vals = np.sort(per[m].to_numpy())
        ax.step(vals, np.arange(1, len(vals) + 1) / len(vals), where='post',
                label=NAME[m], lw=1.8 if m == 'gam' else 1.0, color=COLOR[m])
    ax.axvline(1.0, color='k', lw=0.8)
    ax.set_xscale('log')
    ax.set_xlim(0.25, 20)          # informative region; extreme baseline tails run off-axis
    ax.set_xticks([0.25, 0.5, 1, 2, 5, 10, 20])
    # Adjacent ticks crowd on a log axis at this label size, so only every other one is written,
    # and the lower limit uses the leading-zero-free form the tables use.
    ax.set_xticklabels(['.25', '', '1', '', '5', '', '20'])
    ax.set_xlabel('OOR RMSE / LGBM')
    ax.set_ylabel('Cumulative prob.')
    # The curves fill this panel, so the model key goes in a figure-level legend under all
    # three panels rather than on top of the data.
    cdf_handles, cdf_labels = ax.get_legend_handles_labels()
    ax.set_title('(b) Error CDF')

    ax = axes[2]
    # The window follows the near-one cluster, which is where the rows differ from one another by
    # amounts a reader is meant to compare. Rows that land far outside it go in the broken-off strip
    # across the top instead of compressing everything else against the left edge. The top of the
    # axis is what sets the strip's share of the height, and it is set to give the strip the three
    # lines of type it holds; which rows land in it is decided by XLIM and Y_BAND alone.
    XLIM, YLIM = (0.72, 1.55), (0.90, 2.80)
    # Where the y-axis breaks: true scale below Y_BAND, off-scale strip above it.
    Y_BAND = 1.85
    BAND_F = float((np.log10(Y_BAND) - np.log10(YLIM[0]))
                   / (np.log10(YLIM[1]) - np.log10(YLIM[0])))
    # Per-row callout offsets in points from the row's own marker, hand-placed so that no two
    # callouts, and no callout and marker, overlap at the drawn panel size. dy shifts the vertical
    # centre, so dy == 0 sets the callout level with its marker.
    OFFSET = {'gam': (-6, 12), 'lgbm': (7, 9), 'engression': (4, 0), 'rerf': (-10, 1),
              'mlp': (-6, 4), 'lineartree': (-10, 22), 'ridge': (3, 0)}
    # Engression sits almost directly under RERF, and MLP under the linear-leaf ensemble, so a
    # callout beside any of them could be read as its neighbour's. Those three keep a leader to
    # their own marker, and each is set level with the marker it names.
    LEADER = {'rerf', 'mlp', 'lineartree'}
    show = c[c.model.isin(['lgbm', 'gam'] + REPL + XTRA_ROWS)]
    in_axes = show[(show.ood_mean <= XLIM[1]) & (show.ood_ci_hi <= Y_BAND)]
    for _, row in in_axes.iterrows():
        is_ours = row.model == 'gam'
        dx, dy = OFFSET.get(row.model, (5, 4))
        ax.scatter(row.ood_mean, row.ood_ci_hi, s=48 if is_ours else 28,
                   color=COLOR.get(row.model, '#5b7fa6'),
                   marker='D' if is_ours else 'o', zorder=3)
        ax.annotate(NAME.get(row.model, row.row_label), (row.ood_mean, row.ood_ci_hi),
                    fontsize=FIG_NOTE_PT, xytext=(dx, dy), textcoords='offset points',
                    ha='right' if dx < 0 else 'left', va='center',
                    arrowprops=(dict(arrowstyle='-', lw=0.4, color='#94A3B8',
                                     shrinkA=0.5, shrinkB=2.5)
                                if row.model in LEADER else None))
    # The strip: shaded, cut off from the true scale by break slashes on both spines, and holding
    # the rows that overshoot the window as triangles aimed out of the panel, worst mean first. Their
    # true (mean, CI upper bound) is printed, so the distance is stated rather than drawn. The three
    # lines are spread over the strip in its own units, so they stay evenly set inside it.
    ax.axhspan(Y_BAND, YLIM[1], facecolor='#EEF2F7', edgecolor='none', zorder=0)
    for edge in (0.0, 1.0):
        for base in (BAND_F - 0.030, BAND_F - 0.008):
            ax.plot([edge - 0.020, edge + 0.020], [base, base + 0.032],
                    transform=ax.transAxes, color='#64748B', lw=0.65,
                    clip_on=False, zorder=6)

    def _band_y(fraction):
        return BAND_F + (1.0 - BAND_F) * fraction

    ax.text(0.025, _band_y(0.845), 'off scale', transform=ax.transAxes, fontsize=FIG_NOTE_PT,
            style='italic', color='#64748B', ha='left', va='center')
    off = show[~show.model.isin(in_axes.model)].sort_values('ood_mean', ascending=False)
    for slot, (_, row) in enumerate(off.iterrows()):
        pos = (0.97, _band_y(0.52 - 0.325 * slot))
        ax.scatter(*pos, transform=ax.transAxes, s=30, marker=(3, 0, -45), clip_on=False,
                   color=COLOR.get(row.model, '#5b7fa6'), zorder=6)
        ax.annotate(f'{NAME.get(row.model, row.row_label)} '
                    f'({_fmt_ratio(row.ood_mean)}, {_fmt_ratio(row.ood_ci_hi)})', pos,
                    xycoords=ax.transAxes, fontsize=FIG_NOTE_PT, xytext=(-8, 0),
                    textcoords='offset points', ha='right', va='center')
    ax.axvline(1.0, color='k', lw=0.6, ls=':')
    ax.axhline(1.0, color='k', lw=0.6, ls=':')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_xticks([0.8, 0.9, 1, 1.2, 1.4])
    ax.set_xticklabels(['0.8', '', '1', '1.2', '1.4'])
    ax.set_yticks([1, 1.25, 1.5, 1.75])
    ax.set_yticklabels(['1', '1.25', '1.5', '1.75'])
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel('Mean OOR ratio')
    ax.set_ylabel('Upper 95% CI')
    ax.set_title('(c) Mean and CI')

    for ax in axes:
        ax.title.set_fontsize(FIG_TITLE_PT)
        ax.xaxis.label.set_fontsize(FIG_MIN_PT)
        ax.yaxis.label.set_fontsize(FIG_MIN_PT)
        ax.tick_params(labelsize=FIG_MIN_PT, color='#64748B', labelcolor='#202833', width=0.65)
        for spine in ax.spines.values():
            spine.set_color('#64748B')
            spine.set_linewidth(0.65)

    fig.legend(cdf_handles, cdf_labels, loc='lower center', bbox_to_anchor=(0.5, 0.004),
               ncol=4, frameon=False, fontsize=FIG_MIN_PT, columnspacing=0.8,
               handlelength=1.6, handletextpad=0.45, labelspacing=0.30)
    fig.tight_layout(rect=(0, 0.175, 1, 1), pad=0.35)
    fig.savefig(PAPER_OUT / 'fig2_benchmark.pdf')
    plt.close(fig)


# Ordered, visually audited fallbacks for a descriptive mechanism figure. W/T/L here is defined
# only over held-out OOD observations inside the displayed routing window, not over the whole fold
# or the pooled benchmark. The tie pool holds slope-veto cases, never direction=0 or
# zero-confidence abstentions. The win pool holds folds where the correction moves the tail the way
# the held-out targets do and stops short of them; the loss pool holds direction-opposed folds, where
# the correction and most alternatives push one way while the targets turn the other way.
# The side is a constant of this figure rather than a knob: the candidates below were audited on
# upper-side folds, and this constant feeds every route-keyed lookup in the module.
CASE_SIDE = 'upper'
CASE_SIDES = (CASE_SIDE,)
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
# Smallest displacement, in window target SDs, that counts as a direction rather than as noise.
CASE_MIN_MOVE = 0.05
N_SHOWN_CASE_PATHS = 6
N_CASE_GRID = 520
CASE_MEDIAN_LW = 1.05
TAILOR_MEDIAN_LW = 1.20
TAILOR_JUMP_LW = 2.00
# Tag carried by the tau_border marker so the post-layout nudge can find it again.
TAU_GID = 'tau_border_marker'

# Alternatives drawn in every panel: the four replacement specialists and the three
# extrapolation-designed rows of the main table. Engression and RERF are pure fits from the
# baseline registry; Xtrapolation wraps the fold's own LightGBM.
CASE_SPECIALISTS = (('ridge', 'Ridge corr.'), ('lineartree', 'Linear-tree corr.'),
                    ('poly2', 'Polynomial corr.'), ('mlp', 'MLP corr.'),
                    ('engression', 'Engression'), ('rerf', 'RERF'))
XTRAP_LABEL = 'Xtrapolation'
CASE_ALT_LABELS = [lab for _, lab in CASE_SPECIALISTS] + [XTRAP_LABEL]
# Drawn but allowed to leave the frame: the y-axis follows the mechanism curves and the
# observations, which a far-departing baseline would otherwise flatten.
SOFT_CLIP_LABELS = ('Engression', 'RERF', XTRAP_LABEL)

CASE_COLORS = {
    'LightGBM': '#202833',
    'TAILOR': '#FF3B30',
    'Ridge corr.': '#2684FF',
    'Linear-tree corr.': '#43C978',
    'Polynomial corr.': '#F4B400',
    'MLP corr.': '#A56EFF',
    'Engression': '#0F766E',
    'RERF': '#B5179E',
    XTRAP_LABEL: '#8B5E3C',
}
CASE_LINESTYLES = {
    # Line style marks one distinction only: dashed black reference, solid colored alternatives.
    'LightGBM': (0, (5, 2.4)),
    'TAILOR': '-',
    'Ridge corr.': '-',
    'Linear-tree corr.': '-',
    'Polynomial corr.': '-',
    'MLP corr.': '-',
    'Engression': '-',
    'RERF': '-',
    XTRAP_LABEL: '-',
}
CASE_DATASET_TITLES = {
    'auto_mpg': 'Auto MPG',
    'airfoil': 'Airfoil',
    'insurance_usa': 'Medical insurance',
    'life_exp_wb': 'Life exp. (WB)',
    'life_exp_who': 'Life exp. (WHO)',
}
# Two lines each, broken so that three of them stand side by side without meeting: the routing
# coordinate is standardized, which '(std.)' says in the width the panel has.
CASE_ROUTE_LABELS = {
    'displacement': 'displacement\n(std.)',
    'suction-side-displacement-thickness': 'suction-side\nthickness (std.)',
    'risk_score': 'risk score\n(std.)',
    'Communicable': 'communicable\nburden (std.)',
    'Under_five_deaths': 'under-five\ndeaths (std.)',
}


def _instrument_cause(key, fold_i):
    path = INSTR_JSONL
    if not path.exists():
        return None
    recs = [json.loads(line) for line in path.read_text().splitlines()]
    causes = sorted({r['cause'] for r in recs
                     if r['dataset'] == key and int(r['fold']) == int(fold_i)})
    return '+'.join(causes) if causes else None


def _window_moves(val_preds, pred_base_val, y_local, display_ood_mask):
    """Signed mean displacement from LightGBM inside the shown window, scaled by the target spread.

    One entry per drawn model plus ``'truth'`` for the held-out OOR targets themselves. LightGBM is
    the flat tail every entry is measured against, so its own entry is zero by construction.
    """
    ref = float(pred_base_val[display_ood_mask].mean())
    scale = float(np.std(y_local.to_numpy(dtype=float)))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    moves = {lab: (float(pred[display_ood_mask].mean()) - ref) / scale
             for lab, pred in val_preds.items()}
    moves['truth'] = (float(y_local.mean()) - ref) / scale
    return moves


def _prepare_case(key, kind, fold_i, priors):
    """Fit one source fold and retain every object needed by the ICE mechanism panel."""
    from experiments.lib.base_lgbm import fit_base_lgbm, predict_lgbm
    from experiments.lib.baselines import make_baseline
    from experiments.lib.data import load_raw_numeric
    from experiments.lib.splits import kfold_indices
    from experiments.method.config import CV_SPLITS, K_DEFAULT, Q_BORDER, Q_OOD, RANDOM_STATE
    from experiments.method.fold_setup import prepare_fold
    from experiments.method.gam_corrector import fit_augmented
    from experiments.method.xtrapolation_corrector import predict_xtrapolation
    from experiments.method.gam_generator import (
        _fan_gijbels_fit,
        _link_scale_derivative,
        _support_eps,
        _threshold_geometry,
    )

    X, y, continuous = load_raw_numeric(key)
    splits = list(kfold_indices(X, CV_SPLITS, RANDOM_STATE))
    tr_idx, val_idx = splits[fold_i]
    # CASE_SIDES, not SIDES_DEFAULT: the audited folds are upper-side, and the same end keys every
    # route-keyed lookup below.
    fold = prepare_fold(X, y, tr_idx, val_idx, K_DEFAULT, Q_BORDER, Q_OOD, sides=CASE_SIDES,
                        continuous=continuous)
    route = fold.feats[0]
    route_key = (route, CASE_SIDE)
    tau_border, tau_ood, side_sign = _threshold_geometry(fold, route, CASE_SIDE)

    base = fit_base_lgbm(fold.Z_tr, fold.y_tr)
    prior = priors[key]
    aug, Z_syn, y_syn = fit_augmented(fold, prior.smooths, prior.link, base)
    if aug is None:
        aug = base

    is_ood = fold.strata_val == 'ood'
    pred_base_val = predict_lgbm(base, fold.Z_val)
    pred_tail_val = predict_lgbm(aug, fold.Z_val)
    pred_tail_val.loc[~is_ood] = pred_base_val.loc[~is_ood]

    specialists = {}
    for sp, lab in CASE_SPECIALISTS:
        try:
            model = make_baseline(sp).fit(fold.Z_tr, fold.y_tr)
            specialists[lab] = model
        except Exception:
            pass
    pred_xtrap_val = predict_xtrapolation(fold, pred_base_val, base)

    # The ratios below are local to the routing window drawn, not the whole fold or the
    # five-fold pooled benchmark.
    display_hi_data = tau_ood + 3.0        # Z is standardized: 3 retained SDs past the frontier
    if len(Z_syn):
        display_hi_data = max(
            display_hi_data, float(Z_syn[route].max()))
    display_ood_mask = (
        is_ood
        & (fold.Z_val[route] >= tau_ood)
        & (fold.Z_val[route] <= display_hi_data)
    )
    y_local = fold.y_val[display_ood_mask]

    def local_rmse(pred):
        return rmse_from_pooled_sq(squared_errors(y_local, pred[display_ood_mask]))

    val_preds = {'LightGBM': pred_base_val, 'TAILOR': pred_tail_val}
    for lab, model in specialists.items():
        val_preds[lab] = model.predict(fold.Z_val)
    val_preds[XTRAP_LABEL] = pred_xtrap_val

    base_local_rmse = local_rmse(pred_base_val)
    local_ratios = {lab: safe_ratio(local_rmse(pred), base_local_rmse)
                    for lab, pred in val_preds.items()}
    local_ratios['LightGBM'] = 1.0

    # Which side of the flat LightGBM tail each curve, and the held-out OOD target, sits on inside
    # the shown window, in units of the window's target spread. Sign is what the loss panel is
    # told in; magnitude keeps a sign that is numerical noise from counting as a direction.
    window_moves = _window_moves(val_preds, pred_base_val, y_local, display_ood_mask)

    spec = prior.smooth_for(route, CASE_SIDE)   # the end this figure draws
    slope_evidence = {}
    if spec is not None:
        eps = _support_eps(fold, prior.link)
        for scope in ('global', 'threshold'):
            fit = _fan_gijbels_fit(
                fold.Z_tr[route].to_numpy(dtype=float),
                fold.y_tr.to_numpy(dtype=float),
                tau_border, tau_ood, 1, scope, side_sign)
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
        'route_key': route_key,       # (feature, side): the key fold.thr / fold.border_bands take
        'side': CASE_SIDE,
        'side_sign': side_sign,
        'tau_border': tau_border,
        'tau_ood': tau_ood,
        'base': base,
        'aug': aug,
        'specialists': specialists,
        'Z_syn': Z_syn,
        'y_syn': y_syn,
        'is_ood': is_ood,
        'display_ood_mask': display_ood_mask,
        'display_hi_data': display_hi_data,
        'local_ratios': local_ratios,
        'window_moves': window_moves,
        'cause': cause,
        'prior_spec': spec,
        'prior_link': prior.link,
        'slope_evidence': slope_evidence,
    }


def _case_is_valid(case):
    """Check the descriptive W/T/L relation inside the exact shown window.

    Both directional panels are read against LightGBM's flat tail: which side of it the correction
    moves to, and which side the held-out OOD targets are on. Neither one asks the correction to beat
    every alternative, since the mechanism the panel illustrates is the direction, not the ranking.
    """
    kind = case['kind']
    if int(case['display_ood_mask'].sum()) < 10:
        return False
    moves = case['window_moves']
    if not all(np.isfinite(moves.get(lab, np.nan)) for lab in CASE_ALT_LABELS):
        return False        # every alternative in the legend has to have fitted
    tailor_move, truth_move = moves['TAILOR'], moves['truth']
    directional = (abs(tailor_move) >= CASE_MIN_MOVE
                   and abs(truth_move) >= CASE_MIN_MOVE)
    if kind == 'win':
        synthetic_ok = (len(case['y_syn']) > 0
                        and np.unique(np.round(case['y_syn'], 10)).size > 4)
        # Reading the tail's direction and stopping short of it: the correction earns its RMSE gain
        # by moving the right way and staying inside the movement the targets actually show.
        return bool(case['local_ratios']['TAILOR'] < 1.0
                    and synthetic_ok
                    and directional
                    and np.sign(tailor_move) == np.sign(truth_move)
                    and abs(tailor_move) <= abs(truth_move))
    if kind == 'tie':
        return bool(case['cause'] == 'slope_veto'
                    and len(case['y_syn']) == 0
                    and np.isclose(case['local_ratios']['TAILOR'], 1.0))
    # The failure mode a directional prior is exposed to: the correction moves the tail one way, most
    # alternatives read the same direction out of the same training data, and the held-out targets
    # sit on the other side of LightGBM.
    agreeing = sum(1 for lab in CASE_ALT_LABELS
                   if np.sign(moves[lab]) == np.sign(tailor_move))
    return bool(case['local_ratios']['TAILOR'] > 1.0
                and len(case['y_syn']) > 0
                and directional
                and np.sign(truth_move) == -np.sign(tailor_move)
                and 2 * agreeing > len(CASE_ALT_LABELS))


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


def _representative_seeds(fold, route_key, n=N_CASE_SEEDS):
    """Deterministic, route-stratified real seeds from the frozen border band.

    ``route_key`` is the ``(feature, side)`` pair ``fold.border_bands`` is keyed by."""
    route = route_key[0]
    seeds = fold.Z_tr[fold.border_bands[route_key]].sort_values(route)
    if len(seeds) <= n:
        return seeds.copy()
    positions = np.unique(np.rint(np.linspace(0, len(seeds) - 1, n)).astype(int))
    return seeds.iloc[positions].copy()


def _xtrapolation_ice(case, path_frame, base_flat):
    """Order-1 bound midpoints on the beyond-threshold rows of the ICE frame.

    Same code path as ``predict_xtrapolation``: the same capped retained-row support, the same base
    LightGBM fitted values, and extrapolation along the routing axis only. In range the row is
    plain LightGBM, as on the val fold.
    """
    from experiments.method.xtrapolation_corrector import bound_midpoints, fit_xtrapolation

    fold = case['fold']
    fitted = fit_xtrapolation(fold, case['base'])
    rows = np.flatnonzero(path_frame[case['route']].to_numpy(dtype=float) >= case['tau_ood'])
    x0 = path_frame.iloc[rows][list(fold.Z_tr.columns)].to_numpy(dtype=float)
    out = base_flat.copy()
    out[rows] = bound_midpoints(*fitted, x0)
    return out


def _routing_only_ice_predictions(case):
    """Predictions over paired, anchor-aligned routing-only ICE paths.

    Each real border seed is conditionally transported once to depth zero and its auxiliary profile
    is then frozen over the whole grid, so only the routing coordinate changes. Every column is
    therefore the same paired seed at every depth, and plain LightGBM is constant beyond tau_ood.
    Returned arrays have shape (n_grid, n_seed).
    """
    from experiments.lib.base_lgbm import predict_lgbm
    from experiments.method.gam_generator import _conditional_slopes, _transport

    fold, route = case['fold'], case['route']
    tau_border, tau_ood = case['tau_border'], case['tau_ood']
    seeds = _representative_seeds(fold, case['route_key'])
    slopes = _conditional_slopes(fold, route, case['side'])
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
    anchor_profiles = _transport(seeds, route, tau_ood, slopes, 0.0, case['side_sign'])
    # One block of anchor profiles per grid value, stacked grid-major: row (i, j) is seed j at
    # grid[i], so a prediction vector reshapes straight into (n_grid, n_seed).
    path_frame = pd.DataFrame(np.tile(anchor_profiles.to_numpy(dtype=float), (len(grid), 1)),
                              columns=anchor_profiles.columns)
    path_frame[route] = np.repeat(grid, len(seeds))
    shape = (len(grid), len(seeds))

    base_flat = predict_lgbm(case['base'], path_frame).to_numpy(dtype=float)
    base = base_flat.reshape(shape)
    aug = predict_lgbm(case['aug'], path_frame).to_numpy(dtype=float).reshape(shape)

    is_ood = grid[:, None] >= tau_ood
    predictions = {
        'LightGBM': base,
        'TAILOR': np.where(is_ood, aug, base),
    }
    for lab, model in case['specialists'].items():
        ext = model.predict(path_frame).to_numpy(dtype=float).reshape(shape)
        # Specialists replace LightGBM only OOD, so this raw surface is drawn from tau_OOD
        # onward; in range the deployed curve is the base one.
        predictions[lab] = ext
    predictions[XTRAP_LABEL] = _xtrapolation_ice(case, path_frame, base_flat).reshape(shape)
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
    # Held-out OOR observations, synthetic labels and every drawn 10%-90% band stay inside the
    # axis; the quantile crop below only trims the rest.
    must_show = [fold.y_val[case['display_ood_mask']].to_numpy(dtype=float)]
    if len(case['y_syn']):
        must_show.append(case['y_syn'])
    ood_grid = grid >= case['tau_ood']
    for lab, summary in summaries.items():
        if lab in SOFT_CLIP_LABELS:
            continue
        use = (np.ones(len(grid), dtype=bool)
               if lab in ('LightGBM', 'TAILOR') else ood_grid)
        must_show.extend([summary['q10'][use], summary['q90'][use]])
        values.extend([summary['q10'][use], summary['median'][use], summary['q90'][use]])
    values = np.concatenate([v[np.isfinite(v)] for v in values if len(v)])
    lo, hi = np.quantile(values, [0.005, 0.995])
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
    original = case['fold'].Z_tr[case['fold'].border_bands[case['route_key']]]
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
        label='held-out OOR', zorder=5)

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

    order = CASE_ALT_LABELS + ['LightGBM', 'TAILOR']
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
                # ax.step already draws the exact tree predictions; the genuine OOD jump
                # edges are redrawn so the staircase survives the 7-inch paper width.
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
    # Each marker sits beside its own line, splayed outward from the pair. The border marker is
    # tagged because a border line close to the left spine leaves less room than the label needs,
    # and build_fig3 slides those back inside once the panel width is settled.
    ax.annotate(r'$\tau_B$', xy=(tau_border, 0.988), xycoords=('data', 'axes fraction'),
                xytext=(-2, 0), textcoords='offset points', ha='right', va='top',
                fontsize=FIG_TAU_PT, color='#64748B').set_gid(TAU_GID)
    ax.annotate(r'$\tau_{\mathrm{OOR}}$', xy=(tau_ood, 0.988),
                xycoords=('data', 'axes fraction'),
                xytext=(2, 0), textcoords='offset points', ha='left', va='top',
                fontsize=FIG_TAU_PT, color='#334155')
    ax.set_xlim(grid[0], grid[-1])
    ylim = _case_ylim(case, grid, summaries)
    ax.set_ylim(*ylim)
    panel_name = {
        'win': '(a) Win',
        'tie': '(b) Veto / tie',
        'loss': '(c) Loss',
    }[case['kind']]
    dataset_title = CASE_DATASET_TITLES.get(
        case['key'], case['key'].replace('_', ' '))
    route_label = CASE_ROUTE_LABELS.get(
        route, f'{route.replace("_", " ")}\n(std.)')
    ax.set_title(f'{panel_name}\n{dataset_title}', fontsize=FIG_TITLE_PT, linespacing=1.10)
    ax.set_xlabel(route_label, fontsize=FIG_MIN_PT, linespacing=1.10)
    ax.tick_params(labelsize=FIG_MIN_PT, color='#64748B', labelcolor='#202833',
                   width=0.65)
    for spine in ax.spines.values():
        spine.set_color('#64748B')
        spine.set_linewidth(0.65)

    ratio = case['local_ratios']['TAILOR']
    # Two lines, TAILOR first in all three panels: the relation is what the panel is about, and one
    # line of it is wider than the panel at this type size.
    relation = {'tie': '=', 'win': '<'}.get(case['kind'], '>')
    note = f'TAILOR {ratio:.2f}\n{relation} LGBM 1.00'
    ax.text(0.5, 0.010, note, transform=ax.transAxes, fontsize=FIG_NOTE_PT,
            ha='center', va='bottom', linespacing=1.05,
            bbox=dict(boxstyle='round,pad=0.20', facecolor='white',
                      edgecolor='#BBBBBB', alpha=0.96),
            zorder=20)

    ood_grid = grid >= tau_ood
    drawn_curve_values = []
    soft_clipped = {}
    tree_levels = {}
    for lab, summary in summaries.items():
        use = (np.ones(len(grid), dtype=bool)
               if lab in ('LightGBM', 'TAILOR') else ood_grid)
        summary_values = np.concatenate([
            summary['q10'][use],
            summary['median'][use],
            summary['q90'][use],
        ])
        if lab in SOFT_CLIP_LABELS:
            # Allowed off-frame by design; recorded so the crop stays auditable.
            soft_clipped[lab] = int(np.sum(
                (summary_values < ylim[0]) | (summary_values > ylim[1])))
        else:
            drawn_curve_values.append(summary_values)
        if lab in ('LightGBM', 'TAILOR'):
            tree_levels[lab] = int(np.unique(np.round(
                summary['median'][ood_grid], 8)).size)
    drawn_curve_values = np.concatenate(drawn_curve_values)
    route_ood = fold.Z_val.loc[
        case['display_ood_mask'], route].to_numpy(dtype=float)
    y_ood = fold.y_val.loc[
        case['display_ood_mask']].to_numpy(dtype=float)
    qa = {
        'n_border_seeds': int(case['fold'].border_bands[case['route_key']].sum()),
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
        'n_soft_clipped_summary_values_outside_y_axis': soft_clipped,
        'n_ood_points_outside_axes': int(np.sum(
            (route_ood < grid[0]) | (route_ood > grid[-1])
            | (y_ood < ylim[0]) | (y_ood > ylim[1]))),
    }
    return grid, seeds, summaries, qa


def _nudge_tau_markers(fig):
    """Slide any tau_border marker that overhangs its own left spine back inside the panel.

    The border threshold can sit a few points from the left spine, which is less room than the
    marker needs, and the panel width is only known once the layout has run. Nothing else moves.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px_per_pt = fig.dpi / 72.0
    for ax in fig.axes:
        frame = ax.get_window_extent(renderer)
        for text in ax.texts:
            if text.get_gid() != TAU_GID:
                continue
            box = Text.get_window_extent(text, renderer)
            short = (frame.x0 + 1.5 * px_per_pt) - box.x0
            if short > 0:
                dx, dy = text.xyann
                text.xyann = (dx + short / px_per_pt, dy)


def build_fig3():
    from experiments.method.run_benchmark import _load_priors

    priors, _ = _load_priors(['uci', 'kaggle'])
    cases = _select_cases(priors)
    # AAAI figure* print width (0.96 * 7 in), so typography is sized at its final scale.
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 4.55))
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
                'upper': 'max(tau_ood + 3, max_synthetic_route)',
                'route_upper_value': case['display_hi_data'],
                'n_held_out_ood': int(case['display_ood_mask'].sum()),
            },
            'route': case['route'],
            'n_features': case['n_features'],
            'n_fold_ood': int(case['is_ood'].sum()),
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
            'shown_window_moves': case['window_moves'],
            'visual_qa': qa,
        }
    axes[0].set_ylabel('target', fontsize=FIG_MIN_PT, labelpad=2.0)
    handles, labels = axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    data_labels = ['train (retained)', 'held-out OOR', 'synthetic']
    model_labels = ['LightGBM', 'TAILOR'] + CASE_ALT_LABELS
    # One legend under all three panels, four columns of three: the corrector labels are long, so
    # the handles and the column gaps are the part that gives.
    order = [x for x in data_labels + model_labels if x in by_label]
    fig.legend([by_label[x] for x in order], order,
               loc='lower center', bbox_to_anchor=(0.5, 0.004),
               ncol=4, frameon=False, fontsize=FIG_NOTE_PT, columnspacing=0.7,
               handlelength=1.5, handletextpad=0.4, labelspacing=0.30)
    fig.tight_layout(rect=(0, 0.205, 1, 1), pad=0.35)
    _nudge_tau_markers(fig)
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
