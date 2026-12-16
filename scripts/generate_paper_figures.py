import glob
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(r'D:\research\BatteryAgent')
EXP_ROOT = ROOT / 'experiment'
DOCS_ROOT = ROOT / 'docs'
FIG_DIR = DOCS_ROOT / 'figures'
COMPILED_PATH = DOCS_ROOT / 'paper_results_compiled.json'

sys.path.insert(0, str(ROOT / 'Battery-Sim-Agent' / 'battery_agent'))

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 8.5,
    'axes.titlesize': 9.5,
    'axes.titleweight': 'bold',
    'axes.labelsize': 8.5,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'legend.fontsize': 7.2,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.08,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

C_OURS_MED = '#0072B2'
C_OURS_MAX = '#56B4E9'
C_BARE = '#E69F00'
C_PAPER = '#D55E00'
C_OSS = '#009E73'
C_PURE = '#CC79A7'
C_NH = '#8C564B'
C_GRAY = '#555555'
C_DARK = '#1F2937'


def save_fig(fig, stem: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f'{stem}.png', dpi=300)
    fig.savefig(FIG_DIR / f'{stem}.pdf')
    plt.close(fig)


def panel_tag(ax, label: str, x=-0.12, y=1.09):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left', color=C_DARK)


def load_case_mapes(dirname: str):
    out = {}
    run_dir = EXP_ROOT / dirname
    for cdir in sorted(run_dir.iterdir()):
        if not cdir.is_dir() or '__case_' not in cdir.name:
            continue
        ev_p = cdir / 'evaluation.json'
        if not ev_p.exists():
            continue
        ev = json.loads(ev_p.read_text(encoding='utf-8'))
        s = ev.get('summary', {})
        fm = s.get('final_total_mape')
        if fm is not None:
            out[cdir.name] = {
                'mape': float(fm),
                'rmse': float(s['final_total_rmse']) if s.get('final_total_rmse') is not None else None,
                'param_name': s.get('param_name'),
                'dataset': cdir.name.split('__case_', 1)[0],
            }
    return out


def make_fig1():
    fig, ax = plt.subplots(figsize=(9.2, 4.7))
    ax.set_xlim(0, 118)
    ax.set_ylim(0, 64)
    ax.axis('off')

    def draw_box(x, y, w, h, title, body, fc, ec, title_color=C_DARK, lw=1.3, ls='-'):
        box = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.5,rounding_size=1.4', facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 1.5, title, ha='center', va='top', fontsize=7.1, fontweight='bold', color=title_color, zorder=3)
        ax.text(x + w / 2, y + (h - 4.6) / 2, body, ha='center', va='center', fontsize=6.5, color='#222222', linespacing=1.48, zorder=3)

    def draw_arrow(p1, p2, label='', lpos=(0, 0), color=C_GRAY, ls='-', rad=0.0, ha='center'):
        arr = FancyArrowPatch(p1, p2, connectionstyle=f'arc3,rad={rad}', arrowstyle='-|>,head_length=5,head_width=3', color=color, linewidth=1.3, linestyle=ls, zorder=4)
        ax.add_patch(arr)
        if label:
            ax.text(lpos[0], lpos[1], label, fontsize=6.5, color=color, fontweight='bold', ha=ha, va='center', bbox=dict(boxstyle='round,pad=0.18', facecolor='white', edgecolor='none', alpha=0.95), zorder=5)

    draw_box(
        2, 50.0, 114, 11.5,
        'Doubly Constrained Inverse Calibration in Scale-Invariant Log-Ratio Space',
        r'$z_i = \log(\theta_i / \theta_{i,0}),\quad z^\star = \arg\min_{z \in \mathcal{C} \cap \Omega_{\mathrm{DAE}}}\; \mathcal{L}(z)$   where   $\mathcal{L}(z) = \mathrm{MAPE}_Q + \mathrm{MAPE}_I + \mathrm{MAPE}_V$,   $y(z) = \log(1 + \mathcal{L}(z))$',
        '#F3F4F6', '#9CA3AF', lw=1.0,
    )

    draw_box(
        2.0, 22.0, 27.5, 22.0,
        'LLM Physical Reasoner',
        '• Residual causal attribution\n'
        '• Active subspace $S_t$ ($|S_t|\\leq 3$)\n'
        '• Confounded-pair resolution\n'
        '• Branch escape & termination',
        '#EBF5FF', C_OURS_MED, title_color=C_OURS_MED, lw=1.6,
    )

    draw_box(
        43.5, 27.5, 31.0, 18.5,
        'Operator 3: Trust-Region Refiner',
        '• Subspace LM ($\\mu \\in \\{0.05, 0.5\\}$)\n'
        '• Direct log-MAPE surrogate\n'
        '• Full-dim LM + Branch Restart\n'
        '• Crash bisection (Theorem 2)',
        '#EFFAF6', C_OSS, title_color='#006B4E', lw=1.5,
    )

    draw_box(
        88.5, 24.0, 27.5, 22.0,
        'Operator 1: Feasibility Gate',
        '• Box proj. $\\Pi_{\\mathcal{C}}(z)$ (Prop. 1)\n'
        '• PyBaMM DFN ($B \\leq 100$ cap)\n'
        '• 9D $\\Phi(Y)$ / 22D $\\Phi_{\\mathrm{deg}}$\n'
        '• No-Harm $z_t^{\\mathrm{best}}$ lock (Thm. 1)',
        '#FFF6EB', C_BARE, title_color='#9A5B00', lw=1.5,
    )

    draw_box(
        42.5, 2.5, 33.0, 18.5,
        'Operator 2: Empirical Jacobian & FIM',
        '• Weighted ridge Jacobian $\\hat{J}_t$\n'
        '• Local FIM $F_t = \\hat{J}_t^\\top \\hat{J}_t$\n'
        '• SVD rank & condition no. $\\kappa$\n'
        '• Collinearity ($|\\cos|\\geq 0.88$)',
        '#F5F3FF', '#6D28D9', title_color='#5B21B6', lw=1.5,
    )

    draw_box(
        88.0, 2.0, 28.5, 16.0,
        'Operator 4: Active Protocol',
        '• In-silico $\\hat{J}^{(p)}$ ($d+1$ evals)\n'
        '• $\\max_p \\log\\det(F_t + \\Delta F_p + \\epsilon I)$\n'
        '• $(1 - 1/e)$ gain (Theorem 3)',
        '#FDF2F8', C_PURE, title_color='#9D174D', lw=1.3, ls='--',
    )

    draw_arrow((30.1, 36.2), (42.9, 36.2), 'Select $S_t$, mode', (36.5, 39.0), color=C_OURS_MED)
    draw_arrow((75.1, 36.2), (87.9, 36.2), 'Projected $z_{\\mathrm{cand}}$', (81.5, 39.0), color='#006B4E')
    draw_arrow((100.0, 23.4), (76.1, 17.5), 'Ledger $\\mathcal{D}_t, r_t$', (89.5, 22.4), color='#9A5B00', rad=-0.08)
    draw_arrow((41.9, 11.2), (15.8, 21.4), 'Diagnostic report', (25.5, 13.0), color='#5B21B6', rad=-0.18)
    draw_arrow((59.0, 21.6), (59.0, 26.9), '$\\hat{J}_t, r_t^{\\mathrm{best}}$', (63.4, 24.2), color='#5B21B6')
    draw_arrow((76.1, 9.5), (87.4, 9.5), '$F_t$', (81.8, 11.8), color=C_PURE, ls='--')

    save_fig(fig, 'fig1_framework')


def make_fig2(compiled):
    p_map = load_case_mapes('paper_agent_full200_merged')
    m_map = load_case_mapes('skill_v21_medium_full200_100e')
    o_map = load_case_mapes('oss_full200_100e')
    cma_map = load_case_mapes('bbo_cmaes_full200_100e')
    de_map = load_case_mapes('bbo_de_full200_100e')
    gp_map = load_case_mapes('bbo_gpbo_full200_100e')
    trf_map = load_case_mapes('bbo_trf_full200_100e')
    keys = sorted(m_map.keys())
    ov = compiled['table1_main_200']['overall_200']

    fig = plt.figure(figsize=(7.8, 6.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.05], hspace=0.38, wspace=0.28)

    ax1 = fig.add_subplot(gs[0, 0])
    labels_a = ['SciPy\nTRF', 'Paper\n(med)', 'DE\n(0-Tok)', 'GP-BO\n(0-Tok)', 'CMA-ES\n(0-Tok)', 'Ours\n(med)']
    colors_a = [C_PURE, C_PAPER, C_BARE, '#8B5CF6', C_NH, C_OURS_MED]
    arrays_a = [
        [max(trf_map[k]['mape'], 1e-3) for k in keys],
        [max(p_map[k]['mape'], 1e-3) for k in keys],
        [max(de_map[k]['mape'], 1e-3) for k in keys],
        [max(gp_map[k]['mape'], 1e-3) for k in keys],
        [max(cma_map[k]['mape'], 1e-3) for k in keys],
        [max(m_map[k]['mape'], 1e-3) for k in keys],
    ]
    raw_means = [
        ov['bbo_trf']['mean_mape'],
        ov['paper_flash_med']['mean_mape'],
        ov['bbo_de']['mean_mape'],
        ov['bbo_gpbo']['mean_mape'],
        ov['bbo_cmaes']['mean_mape'],
        ov['ours_flash_med']['mean_mape'],
    ]
    gt50 = [
        ov['bbo_trf']['gt_50_pct'],
        ov['paper_flash_med']['gt_50_pct'],
        ov['bbo_de']['gt_50_pct'],
        ov['bbo_gpbo']['gt_50_pct'],
        ov['bbo_cmaes']['gt_50_pct'],
        0,
    ]
    rng = np.random.default_rng(7)
    pos = [1, 2, 3, 4, 5, 6]
    bp = ax1.boxplot(arrays_a, positions=pos, widths=0.52, patch_artist=True, showfliers=False, medianprops=dict(color=C_DARK, linewidth=1.3), whiskerprops=dict(color=C_GRAY, linewidth=0.8), capprops=dict(color=C_GRAY, linewidth=0.8))
    for patch, col in zip(bp['boxes'], colors_a):
        patch.set_facecolor(col)
        patch.set_alpha(0.30)
        patch.set_edgecolor(col)
        patch.set_linewidth(1.0)
    for idx, (arr, col, mn, n50) in enumerate(zip(arrays_a, colors_a, raw_means, gt50), 1):
        xs = rng.normal(idx, 0.08, size=len(arr))
        ax1.scatter(xs, arr, s=4.5, color=col, alpha=0.32, linewidths=0)
        ax1.scatter([idx], [mn], marker='D', s=24, color=col, edgecolor='white', linewidth=0.6, zorder=6)
        ax1.text(idx, 1700, f'{mn:.1f}%\n({n50})' if mn >= 10 else f'{mn:.2f}%\n({n50})', ha='center', va='top', fontsize=5.6, fontweight='bold', color=col)
    ax1.axhline(50, color='#991B1B', linestyle=':', linewidth=0.9, alpha=0.65)
    ax1.set_yscale('log')
    ax1.set_ylim(8e-4, 2800)
    ax1.set_xticks(pos)
    ax1.set_xticklabels(labels_a, fontsize=6.1)
    ax1.set_ylabel('Total MAPE (%) [log scale]')
    ax1.set_title('200-Case Error (Mean & >50% Count)', pad=8)
    ax1.grid(axis='y', linestyle='--', alpha=0.25)
    panel_tag(ax1, '(a)', x=-0.18, y=1.06)

    ax2 = fig.add_subplot(gs[0, 1])
    reg_x = [max(p_map[k]['mape'], 1e-3) for k in keys if k.startswith('multi')]
    reg_y = [max(m_map[k]['mape'], 1e-3) for k in keys if k.startswith('multi')]
    ext_x = [max(p_map[k]['mape'], 1e-3) for k in keys if k.startswith('single')]
    ext_y = [max(m_map[k]['mape'], 1e-3) for k in keys if k.startswith('single')]
    lims = [8e-4, 1000]
    ax2.fill_between(lims, [lims[0], lims[0]], lims, color='#EBF5FF', alpha=0.55, zorder=0)
    ax2.plot(lims, lims, '--', color=C_GRAY, linewidth=1.0, zorder=1, label='Parity ($y = x$)')
    ax2.scatter(reg_x, reg_y, s=16, color=C_OURS_MED, alpha=0.72, edgecolor='white', linewidth=0.3, label='Regular (9-param, n=100)', zorder=3)
    ax2.scatter(ext_x, ext_y, s=18, marker='^', color=C_OSS, alpha=0.78, edgecolor='white', linewidth=0.3, label='Extreme (single, n=100)', zorder=4)
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.set_xlabel('Paper Agent (flash, med) MAPE (%)')
    ax2.set_ylabel('Ours (flash, med) MAPE (%)')
    ax2.set_title('Paired Case-by-Case Comparison', pad=8)
    ax2.text(0.97, 0.065, 'Ours wins: 175/200 (87.5%)\nWilcoxon p = 5.24e-27', transform=ax2.transAxes, ha='right', va='bottom', fontsize=5.5, fontweight='bold', color=C_OURS_MED, bbox=dict(boxstyle='round,pad=0.20', facecolor='white', edgecolor=C_OURS_MED, alpha=0.94, lw=0.7), zorder=7)
    ax2.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#E5E7EB', fontsize=6.8)
    ax2.grid(True, which='major', linestyle='--', alpha=0.25)
    panel_tag(ax2, '(b)', x=-0.18, y=1.06)

    ax3 = fig.add_subplot(gs[1, :])
    chems = ['Chen2020', 'ORegan2022', 'Ecker2015', 'Prada2013', 'Marquis2019']
    cell_labels, paper_fl, cma_vals, ours_oss, ours_med = [], [], [], [], []
    for mode in ('Regular', 'Extreme'):
        for chem in chems:
            c = compiled['table1_main_200']['cells'][mode][chem]
            short_c = chem[:5] if chem != 'ORegan2022' else 'OReg'
            cell_labels.append(f'{mode[:3]}\n{short_c}')
            paper_fl.append(c['paper_flash_med']['mean_mape'])
            cma_vals.append(c['bbo_cmaes']['mean_mape'])
            ours_oss.append(c['ours_oss_med']['mean_mape'])
            ours_med.append(c['ours_flash_med']['mean_mape'])
    x = np.arange(len(cell_labels))
    w = 0.20
    ax3.bar(x - 1.5 * w, paper_fl, w, color=C_PAPER, label='Paper (flash, med)', edgecolor='white', linewidth=0.4)
    ax3.bar(x - 0.5 * w, cma_vals, w, color=C_NH, label='CMA-ES (0-Tok)', edgecolor='white', linewidth=0.4)
    ax3.bar(x + 0.5 * w, ours_oss, w, color=C_OSS, label='Ours (gpt-oss-120b, med)', edgecolor='white', linewidth=0.4)
    bars_m = ax3.bar(x + 1.5 * w, ours_med, w, color=C_OURS_MED, label='Ours (flash, med)', edgecolor='white', linewidth=0.4)
    for b, val in zip(bars_m, ours_med):
        ax3.text(b.get_x() + b.get_width() / 2, val * 1.15, f'{val:.2f}' if val < 10 else f'{val:.1f}', ha='center', va='bottom', fontsize=6.0, fontweight='bold', color=C_OURS_MED, rotation=90)
    ax3.axvline(4.5, color=C_GRAY, linestyle='--', linewidth=0.9, alpha=0.7)
    ax3.set_yscale('log')
    ax3.set_ylim(0.15, 290)
    ax3.set_xticks(x)
    ax3.set_xticklabels(cell_labels, fontsize=7.2)
    ax3.set_ylabel('Mean MAPE (%) [log scale]')
    ax3.set_title('Breakdown Across All 10 Chemistry × Mode Subsets (n = 20 per cell)', pad=8)
    ax3.legend(loc='upper right', ncol=4, frameon=True, facecolor='white', edgecolor='#E5E7EB', fontsize=6.6)
    ax3.grid(axis='y', linestyle='--', alpha=0.25)
    panel_tag(ax3, '(c)', x=-0.08, y=1.06)

    save_fig(fig, 'fig2_main_200_benchmark')


def make_fig3(compiled):
    fig = plt.figure(figsize=(8.0, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.04], hspace=0.42, wspace=0.30)

    ax1 = fig.add_subplot(gs[0, 0])
    t4o = compiled['table4_oregan20']
    arm_order = [
        ('Full (med)', 'Full\n(med)', C_OURS_MED),
        ('w/o Safety Gate', 'w/o\nSafe', C_OSS),
        ('w/o Trust-Region', 'w/o\nTR', '#60A5FA'),
        ('Bare Agent (med)', 'Bare\n(med)', C_BARE),
        ('w/o Jacobian/FIM', 'w/o\nJac.', C_PAPER),
    ]
    means_1 = [t4o[k]['mean_mape'] for k, _, _ in arm_order]
    maxs_1 = [t4o[k]['max_mape'] for k, _, _ in arm_order]
    gt30_1 = [t4o[k]['gt_30_pct'] for k, _, _ in arm_order]
    cols_1 = [c for _, _, c in arm_order]
    lbls_1 = [l for _, l, _ in arm_order]
    x1 = np.arange(len(arm_order))
    b1 = ax1.bar(x1 - 0.18, means_1, 0.35, color=cols_1, edgecolor='white', linewidth=0.5, label='Mean MAPE')
    b2 = ax1.bar(x1 + 0.18, maxs_1, 0.35, color=cols_1, alpha=0.38, hatch='///', edgecolor=cols_1, linewidth=0.7, label='Max MAPE')
    for br, val, g30 in zip(b1, means_1, gt30_1):
        ax1.text(br.get_x() + br.get_width() / 2, val * 1.14, f'{val:.2f}', ha='center', va='bottom', fontsize=6.2, fontweight='bold', color=C_DARK)
    for idx_m, (val_m, g30) in enumerate(zip(maxs_1, gt30_1)):
        tag = f'>30%: {g30}' if idx_m != 4 else '>30%: 5*'
        ax1.text(idx_m + 0.18, val_m * 1.14, tag, ha='center', va='bottom', fontsize=5.6, color='#991B1B' if g30 > 0 else C_GRAY, fontweight='bold' if idx_m == 4 else 'normal')
    ax1.set_yscale('log')
    ax1.set_ylim(2.0, 950)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(lbls_1, fontsize=7.0)
    ax1.set_ylabel('MAPE (%) [log scale]')
    ax1.set_title('Stiff ORegan20 Ablation (*Fisher p=0.047)', pad=10, fontsize=8.8)
    ax1.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#E5E7EB', fontsize=6.4, ncol=2)
    ax1.grid(axis='y', linestyle='--', alpha=0.25)
    panel_tag(ax1, '(a)', x=-0.22, y=1.07)

    ax2 = fig.add_subplot(gs[0, 1])
    regimes = compiled['table4b_scaling_law']['regimes']
    reg_names = ['1D Single\n(n=10)', '3D SEI\n(c3, n=1)', '9D Chen\n(n=20)', '9D NMC\n(n=40*)', '9D OReg\n(n=20*)', '10D Real\n(Med, n=9)']
    bare_vals = [
        regimes['1D_Single_10']['bare_med']['mean_mape'],
        regimes['3D_SEI_Case3']['bare_med']['final_mape'],
        regimes['9D_Chen2020_20']['bare_med']['mean_mape'],
        regimes['9D_NMC811_40']['bare_med']['mean_mape'],
        regimes['9D_ORegan2022_20']['bare_med']['mean_mape'],
        regimes['10D_Real_World_9']['bare_med']['median_mape'],
    ]
    full_vals = [
        regimes['1D_Single_10']['full_med']['mean_mape'],
        regimes['3D_SEI_Case3']['full_med']['final_mape'],
        regimes['9D_Chen2020_20']['full_med']['mean_mape'],
        regimes['9D_NMC811_40']['full_med']['mean_mape'],
        regimes['9D_ORegan2022_20']['full_med']['mean_mape'],
        regimes['10D_Real_World_9']['full_med']['median_mape'],
    ]
    x2 = np.arange(len(reg_names))
    ax2.plot(x2, bare_vals, '-o', color=C_BARE, linewidth=1.8, markersize=5.5, label='Bare Agent (med, B=100)')
    ax2.plot(x2, full_vals, '-s', color=C_OURS_MED, linewidth=1.8, markersize=5.5, label='Full Ours (med, B=100)')
    ratios = ['', '2.8x', '1.6x', '2.3x*', '2.6x*', '2.1x']
    for xi, bv, fv, rt in zip(x2, bare_vals, full_vals, ratios):
        ax2.text(xi, bv * (1.45 if bv >= fv else 0.54), f'{bv:.2f}%' if bv < 10 else f'{bv:.1f}%', ha='center', va='bottom' if bv >= fv else 'top', fontsize=5.8, color='#B45309', fontweight='bold')
        ax2.text(xi, fv * (0.54 if bv >= fv else 1.45), f'{fv:.2f}%' if fv < 10 else f'{fv:.1f}%', ha='center', va='top' if bv >= fv else 'bottom', fontsize=5.8, color=C_OURS_MED, fontweight='bold')
        if rt:
            mid_y = np.sqrt(bv * fv)
            ax2.text(xi, mid_y, rt, ha='center', va='center', fontsize=5.6, fontweight='bold', color=C_DARK, bbox=dict(boxstyle='round,pad=0.12', facecolor='white', edgecolor='none', alpha=0.88))
    ax2.set_yscale('log')
    ax2.set_xlim(-0.45, 5.45)
    ax2.set_ylim(0.010, 320)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(reg_names, fontsize=6.4)
    ax2.set_ylabel('MAPE (%) [log scale]')
    ax2.set_title('Regime Boundary (*p=0.0044 / 0.0032)', pad=10, fontsize=8.8)
    ax2.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#E5E7EB', fontsize=6.4)
    ax2.grid(True, axis='y', linestyle='--', alpha=0.25)
    panel_tag(ax2, '(b)', x=-0.18, y=1.07)

    ax3 = fig.add_subplot(gs[1, :])
    ocases = compiled['table4b_scaling_law']['oregan20_cases']
    okeys = sorted(ocases.keys(), key=lambda s: int(s.split('__case_')[1]))
    olabels = [f"c{k.split('__case_')[1]}" for k in okeys] + ['Mean\n(n=20)']
    ob = [ocases[k]['bare_med']['final_mape'] for k in okeys] + [regimes['9D_ORegan2022_20']['bare_med']['mean_mape']]
    ofm = [ocases[k]['full_med']['final_mape'] for k in okeys] + [regimes['9D_ORegan2022_20']['full_med']['mean_mape']]
    x3 = np.arange(len(olabels))
    w = 0.36
    ax3.bar(x3 - w / 2, ob, w, color=C_BARE, label='Bare Coding Agent (med)', edgecolor='white', linewidth=0.4)
    ax3.bar(x3 + w / 2, ofm, w, color=C_OURS_MED, label='Full Ours (med)', edgecolor='white', linewidth=0.4)
    ax3.axhline(50, color='#991B1B', linestyle=':', linewidth=0.8, alpha=0.6)
    ax3.axvline(19.5, color=C_GRAY, linestyle='--', linewidth=0.9, alpha=0.7)
    ax3.text(20 - w / 2, ob[-1] * 1.15, f'{ob[-1]:.2f}', ha='center', va='bottom', fontsize=6.2, fontweight='bold', color='#B45309', rotation=90)
    ax3.text(20 + w / 2, ofm[-1] * 1.15, f'{ofm[-1]:.2f}', ha='center', va='bottom', fontsize=6.2, fontweight='bold', color=C_OURS_MED, rotation=90)
    ax3.set_yscale('log')
    ax3.set_ylim(0.18, 180)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(olabels, fontsize=6.5)
    ax3.set_ylabel('Total MAPE (%) [log scale]')
    ax3.set_title('ORegan2022 Full Population (n=20: Full wins 15/20, p=0.0032; 0 vs 3 >50% Collapses)', pad=10, fontsize=8.8)
    ax3.legend(loc='upper left', ncol=2, frameon=True, facecolor='white', edgecolor='#E5E7EB', fontsize=6.8)
    ax3.grid(axis='y', linestyle='--', alpha=0.25)
    panel_tag(ax3, '(c)', x=-0.08, y=1.07)

    save_fig(fig, 'fig3_ablation_and_scaling')


def get_real_world_curves():
    cache_path = FIG_DIR / 'real_world_curves_cache.json'
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding='utf-8'))
    import pybamm
    from utils.data import make_cccv
    selected = [
        ('real_world__case_calce_CS2_35', 'CALCE CS2_35'),
        ('real_world__case_nasa_B0006', 'NASA B0006'),
        ('real_world__case_oxford_Cell2', 'Oxford Cell2'),
    ]
    out = {}
    for dir_name, title in selected:
        cdir = EXP_ROOT / 'real_world_v21_medium_m2_all9_100e' / dir_name
        spec = json.loads((cdir / 'task_spec.json').read_text(encoding='utf-8'))
        ev = json.loads((cdir / 'evaluation.json').read_text(encoding='utf-8'))
        final_params = json.loads((cdir / 'final_params.json').read_text(encoding='utf-8'))
        obs = np.loadtxt(cdir / 'target.csv', delimiter=',', skiprows=1)
        t_obs = (obs[:, 0] - obs[0, 0]).tolist()
        v_obs = obs[:, 2].tolist()
        param_set = spec['simulator']['parameter_set']
        model_options = spec['simulator'].get('options', {'SEI': 'reaction limited', 'SEI film resistance': 'distributed'})
        v_max_fallback = None
        curves = {'title': title, 't_obs': t_obs, 'v_obs': v_obs, 'v_mape': ev['final']['loss']['V_mape'], 'base_v_mape': ev['baseline']['loss']['V_mape']}
        for tag, p_upd in [('base', {}), ('cal', final_params)]:
            model = pybamm.lithium_ion.DFN(options=model_options)
            param = pybamm.ParameterValues(param_set)
            if p_upd:
                param.update(p_upd)
            v_min = float(param['Lower voltage cut-off [V]'])
            v_max = float(param['Upper voltage cut-off [V]'])
            exp_obj = make_cccv(charge_c_rate=float(spec['charge_c_rate']), charge_v_cut=v_max, discharge_c_rate=float(spec['discharge_c_rate']), discharge_v_cut=v_min, cycle_len=2)
            sim = pybamm.Simulation(model, parameter_values=param, experiment=exp_obj)
            sol = sim.solve(solver=pybamm.CasadiSolver(mode='safe', dt_max=60))
            cyc = sol.cycles[1]
            t_sim = cyc['Time [s]'].entries
            t_sim = (t_sim - t_sim[0]).tolist()
            v_sim = cyc['Terminal voltage [V]'].entries.tolist()
            curves[f't_{tag}'] = t_sim
            curves[f'v_{tag}'] = v_sim
        out[dir_name] = curves
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out), encoding='utf-8')
    return out


def make_fig4(compiled):
    curves = get_real_world_curves()
    fig = plt.figure(figsize=(7.6, 6.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.92], hspace=0.46)
    gs_top = gs[0].subgridspec(1, 2, width_ratios=[0.95, 1.35], wspace=0.28)
    gs_bot = gs[1].subgridspec(1, 3, wspace=0.26)

    ax1 = fig.add_subplot(gs_top[0, 0])
    t2 = compiled['table2_sei_5']
    cnames = ['case_0', 'case_1', 'case_2', 'case_3', 'case_4']
    lbls_s = ['c0\n(1D)', 'c1\n(1D)', 'c2\n(deg)', 'c3\n(3D)', 'c4\n(1D)', 'Mean']
    sb = [t2['cases'][f'sei_degradation__{c}']['bare_med']['final_mape'] for c in cnames] + [t2['summary']['bare_med']['mean_mape']]
    sm = [t2['cases'][f'sei_degradation__{c}']['ours_med']['final_mape'] for c in cnames] + [t2['summary']['ours_med']['mean_mape']]
    sx = [t2['cases'][f'sei_degradation__{c}']['ours_max']['final_mape'] for c in cnames] + [t2['summary']['ours_max']['mean_mape']]
    x1 = np.arange(len(lbls_s))
    w = 0.26
    ax1.bar(x1 - w, sb, w, color=C_BARE, label='Bare (med)')
    ax1.bar(x1, sm, w, color=C_OURS_MED, label='Ours (med)')
    ax1.bar(x1 + w, sx, w, color=C_OURS_MAX, label='Ours (max)')
    ax1.axhline(1.37, color=C_OSS, linestyle='--', linewidth=1.0, label='Paper OSS (1.37%)')
    ax1.axhline(1.77, color=C_PAPER, linestyle=':', linewidth=1.1, label='Paper GPT-o3 (1.77%)')
    ax1.axvline(4.5, color=C_GRAY, linestyle='--', linewidth=0.8, alpha=0.7)
    ax1.text(3 - w, sb[3] + 0.05, f'{sb[3]:.2f}', ha='center', va='bottom', fontsize=6.0, fontweight='bold', color='#B45309')
    ax1.text(3, sm[3] + 0.05, f'{sm[3]:.2f}', ha='center', va='bottom', fontsize=6.0, fontweight='bold', color=C_OURS_MED)
    ax1.text(5, sm[5] + 0.05, f'{sm[5]:.2f}', ha='center', va='bottom', fontsize=6.2, fontweight='bold', color=C_OURS_MED)
    ax1.set_ylim(0, 2.55)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(lbls_s, fontsize=6.8)
    ax1.set_ylabel('Total MAPE (%)')
    ax1.set_title('200-Cycle SEI Degradation', pad=10)
    ax1.legend(loc='upper center', bbox_to_anchor=(0.5, 0.99), fontsize=6.0, frameon=True, facecolor='white', edgecolor='#E5E7EB', ncol=2)
    ax1.grid(axis='y', linestyle='--', alpha=0.25)
    panel_tag(ax1, '(a)', x=-0.18, y=1.08)

    ax2 = fig.add_subplot(gs_top[0, 1])
    t3 = compiled['table3_real_world_9']['cases']
    rw_order = [
        ('real_world__case_calce_CS2_33', 'CS2_33'),
        ('real_world__case_calce_CS2_35', 'CS2_35'),
        ('real_world__case_calce_CX2_16', 'CX2_16'),
        ('real_world__case_nasa_B0005', 'B0005'),
        ('real_world__case_nasa_B0006', 'B0006'),
        ('real_world__case_nasa_B0007', 'B0007'),
        ('real_world__case_nasa_B0018', 'B0018'),
        ('real_world__case_oxford_Cell1', 'Ox1'),
        ('real_world__case_oxford_Cell2', 'Ox2'),
    ]
    r_lbls = [l for _, l in rw_order]
    r_base = [t3[k]['baseline_mape'] for k, _ in rw_order]
    r_bare = [t3[k]['bare_med']['final_mape'] for k, _ in rw_order]
    r_med = [t3[k]['ours_med']['final_mape'] for k, _ in rw_order]
    x2 = np.arange(len(r_lbls))
    w2 = 0.27
    ax2.bar(x2 - w2, r_base, w2, color='#9CA3AF', label='Prior Baseline')
    ax2.bar(x2, r_bare, w2, color=C_BARE, label='Bare (med, Med 54.7%)')
    ax2.bar(x2 + w2, r_med, w2, color=C_OURS_MED, label='Ours (med, Med 26.5%)')
    ax2.axvline(2.5, color=C_GRAY, linestyle='--', linewidth=0.8, alpha=0.6)
    ax2.axvline(6.5, color=C_GRAY, linestyle='--', linewidth=0.8, alpha=0.6)
    ax2.text(1.0, 760, 'CALCE', ha='center', fontsize=6.8, fontweight='bold', color=C_GRAY)
    ax2.text(4.5, 760, 'NASA', ha='center', fontsize=6.8, fontweight='bold', color=C_GRAY)
    ax2.text(7.5, 760, 'Oxford', ha='center', fontsize=6.8, fontweight='bold', color=C_GRAY)
    ax2.set_yscale('log')
    ax2.set_ylim(10, 4800)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(r_lbls, fontsize=6.7, rotation=20)
    ax2.set_ylabel('Total MAPE (%) [log scale]')
    ax2.set_title('Real Cells (n=9; 73.8 vs 99.9 Evals)', pad=10)
    ax2.legend(loc='upper center', bbox_to_anchor=(0.5, 0.99), fontsize=6.0, frameon=True, facecolor='white', edgecolor='#E5E7EB', ncol=2)
    ax2.grid(axis='y', linestyle='--', alpha=0.25)
    panel_tag(ax2, '(b)', x=-0.12, y=1.08)

    sel_keys = [
        ('real_world__case_calce_CS2_35', '(c1) CALCE CS2_35'),
        ('real_world__case_nasa_B0006', '(c2) NASA B0006'),
        ('real_world__case_oxford_Cell2', '(c3) Oxford Cell2'),
    ]
    shared_handles, shared_labels = None, None
    for idx, (k, ttl) in enumerate(sel_keys):
        ax = fig.add_subplot(gs_bot[0, idx])
        cd = curves[k]
        t_obs = np.asarray(cd['t_obs']) / 3600.0
        t_base = np.asarray(cd['t_base']) / 3600.0
        t_cal = np.asarray(cd['t_cal']) / 3600.0
        ax.plot(t_obs, cd['v_obs'], color=C_DARK, linewidth=1.8, label='Measured')
        ax.plot(t_base, cd['v_base'], color='#9CA3AF', linestyle=':', linewidth=1.2, label='Prior Baseline')
        ax.plot(t_cal, cd['v_cal'], color=C_OURS_MED, linestyle='--', linewidth=1.5, label='Ours (med)')
        if idx == 0:
            shared_handles, shared_labels = ax.get_legend_handles_labels()
        ax.set_xlabel('Time (h)')
        if idx == 0:
            ax.set_ylabel('Terminal Voltage (V)')
        ax.set_title(f"{ttl}\n$V_{{MAPE}}$: {cd['base_v_mape']:.1f}% $\\rightarrow$ {cd['v_mape']:.2f}%", fontsize=7.6, pad=5)
        ax.grid(True, linestyle='--', alpha=0.25)
        if idx == 0:
            panel_tag(ax, '(c)', x=-0.22, y=1.14)

    if shared_handles:
        fig.legend(shared_handles, shared_labels, loc='lower center', bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=True, facecolor='white', edgecolor='#E5E7EB', fontsize=7.0)

    save_fig(fig, 'fig4_sei_and_real_world')


def make_fig5(compiled):
    t5 = compiled['table5_operator4_20']
    cases = t5['cases']
    keys = list(cases.keys())
    s5 = t5['summary']
    fig = plt.figure(figsize=(8.0, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.06, 0.94], hspace=0.48, wspace=0.30)

    ax1 = fig.add_subplot(gs[0, :])
    lbls = [f"c{cases[k]['case_id']}" for k in keys] + ['Mean', 'Med.']
    us = [cases[k]['unseen_mape']['single'] for k in keys] + [s5['single_protocol']['mean_unseen_mape'], s5['single_protocol']['median_unseen_mape']]
    ur = [cases[k]['unseen_mape']['random'] for k in keys] + [s5['random_2nd']['mean_unseen_mape'], s5['random_2nd']['median_unseen_mape']]
    ud = [cases[k]['unseen_mape']['dopt'] for k in keys] + [s5['fisher_d_optimal']['mean_unseen_mape'], s5['fisher_d_optimal']['median_unseen_mape']]
    x = np.arange(len(lbls))
    w = 0.27
    ax1.bar(x - w, us, w, color='#9CA3AF', label='Single 0.2C Protocol')
    ax1.bar(x, ur, w, color=C_BARE, label='Random 2nd Protocol')
    ax1.bar(x + w, ud, w, color=C_OURS_MED, label='Fisher D-Optimal 2nd (Operator 4)')
    for div in (3.5, 7.5, 11.5, 15.5):
        ax1.axvline(div, color='#E5E7EB', linestyle='-', linewidth=0.7)
    ax1.axvline(19.5, color=C_GRAY, linestyle='--', linewidth=0.9, alpha=0.75)
    for cname, xpos in [('Chen2020', 1.5), ('ORegan2022', 5.5), ('Prada2013', 9.5), ('Ecker2015', 13.5), ('Marquis2019', 17.5)]:
        ax1.text(xpos, 320, cname, ha='center', va='top', fontsize=6.4, fontweight='bold', color=C_GRAY)
    for pos in (20, 21):
        ax1.text(pos - w, us[pos] * 1.12, f'{us[pos]:.1f}', ha='center', va='bottom', fontsize=5.8, color=C_GRAY, fontweight='bold', rotation=90)
        ax1.text(pos, ur[pos] * 1.12, f'{ur[pos]:.1f}', ha='center', va='bottom', fontsize=5.8, color='#B45309', fontweight='bold', rotation=90)
        ax1.text(pos + w, ud[pos] * 1.12, f'{ud[pos]:.1f}', ha='center', va='bottom', fontsize=6.0, color=C_OURS_MED, fontweight='bold', rotation=90)
    ax1.set_yscale('log')
    ax1.set_ylim(0.18, 650)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=6.3)
    ax1.set_ylabel('Unseen MAPE (%) [log]')
    ax1.set_title('Held-Out Extrapolation (n=20: D-Opt < Single 15/20 p=0.0152; < Random 14/20 p=0.0333)', pad=24, fontsize=8.8)
    ax1.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, facecolor='white', edgecolor='#E5E7EB', fontsize=6.6)
    ax1.grid(axis='y', linestyle='--', alpha=0.25)
    panel_tag(ax1, '(a)', x=-0.08, y=1.15)

    ax2 = fig.add_subplot(gs[1, 0])
    chems = ['Chen2020', 'ORegan2022', 'Prada2013', 'Ecker2015', 'Marquis2019']
    c_short = ['Chen\n(n=4)', 'ORegan\n(n=4)', 'Prada\n(n=4)', 'Ecker\n(n=4)', 'Marquis\n(n=4)']
    bc = t5['by_chemistry']
    cs = [bc[c]['single_mean'] for c in chems]
    cr = [bc[c]['random_mean'] for c in chems]
    cd = [bc[c]['dopt_mean'] for c in chems]
    xc = np.arange(len(chems))
    wc = 0.25
    ax2.bar(xc - wc, cs, wc, color='#9CA3AF', label='Single 0.2C')
    ax2.bar(xc, cr, wc, color=C_BARE, label='Random 2nd')
    bd = ax2.bar(xc + wc, cd, wc, color=C_OURS_MED, label='Fisher D-Opt')
    for br, val in zip(bd, cd):
        ax2.text(br.get_x() + br.get_width() * 0.55, val * 1.18, f'{val:.1f}' if val >= 5 else f'{val:.2f}', ha='center', va='bottom', fontsize=6.2, fontweight='bold', color=C_OURS_MED)
    ax2.set_yscale('log')
    ax2.set_ylim(0.5, 420)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(c_short, fontsize=6.8)
    ax2.set_ylabel('Mean Unseen MAPE (%) [log]')
    ax2.set_title('Per-Chemistry Mean (5/5 Won)', pad=8, fontsize=8.8)
    ax2.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#E5E7EB', fontsize=6.4)
    ax2.grid(axis='y', linestyle='--', alpha=0.25)
    panel_tag(ax2, '(b)', x=-0.20, y=1.08)

    ax3 = fig.add_subplot(gs[1, 1])
    chem_colors = {'Chen2020': C_OURS_MED, 'ORegan2022': C_PAPER, 'Prada2013': C_OSS, 'Ecker2015': C_PURE, 'Marquis2019': C_BARE}
    y_pos = np.arange(len(chems))
    mean_gains = [bc[c]['mean_gain'] for c in chems]
    ax3.barh(y_pos, mean_gains, height=0.56, color=[chem_colors[c] for c in chems], alpha=0.82, edgecolor='white')
    for yp, c in enumerate(chems):
        pts_g = [cases[k]['op4_d_opt_gain'] for k in keys if cases[k]['param_name'] == c]
        ax3.scatter(pts_g, np.full(len(pts_g), yp), color=C_DARK, s=16, zorder=5, alpha=0.85)
        ax3.text(2.0, yp, f'+{bc[c]["mean_gain"]:.1f}', va='center', ha='left', fontsize=6.6, fontweight='bold', color='white', zorder=6)
    ov_g = s5['fisher_d_optimal']['mean_d_opt_gain']
    ax3.axvline(ov_g, color=C_DARK, linestyle='--', linewidth=1.0)
    ax3.text(ov_g + 0.8, -0.58, f'Overall mean: +{ov_g:.1f}', ha='left', va='center', fontsize=6.4, fontweight='bold', color=C_DARK)
    ax3.set_xlim(0, 60)
    ax3.set_ylim(4.65, -0.90)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(chems, fontsize=7.0)
    ax3.set_xlabel(r'Fisher Information Gain $\Delta \log\det(F_t + \epsilon I)$')
    ax3.set_title('Fisher Gain Across 20 Cases', pad=8, fontsize=8.8)
    ax3.grid(axis='x', linestyle='--', alpha=0.25)
    panel_tag(ax3, '(c)', x=-0.24, y=1.08)

    save_fig(fig, 'fig5_operator4_active_protocol')


def get_convergence_curves():
    cache_path = FIG_DIR / 'convergence_curves_cache.json'
    if cache_path.exists():
        cc = json.loads(cache_path.read_text(encoding='utf-8'))
        t_cmaes = next((i + 1 for i, v in enumerate(cc['ours_med']['median']) if v < cc['cmaes']['median'][-1]), None)
        t_paper = next((i + 1 for i, v in enumerate(cc['ours_med']['median']) if v < cc['paper']['median'][-1]), None)
        print(f'CONVERGENCE_CROSS: ours_med < cmaes_final({cc["cmaes"]["median"][-1]:.2f}%) at t={t_cmaes}; ours_med < paper_final({cc["paper"]["median"][-1]:.2f}%) at t={t_paper}')
        return cc

    ledger_runs = {
        'ours_med': 'skill_v21_medium_full200_100e',
        'ours_max': 'skill_v21_full200_100e',
        'ours_oss': 'oss_full200_100e',
        'cmaes': 'bbo_cmaes_full200_100e',
        'gpbo': 'bbo_gpbo_full200_100e',
        'de': 'bbo_de_full200_100e',
        'trf': 'bbo_trf_full200_100e',
    }
    out = {}

    for key, run_dir in ledger_runs.items():
        curves, finals, eval_counts = [], [], []
        for ev_path in sorted(glob.glob(str(EXP_ROOT / run_dir / '*' / 'evaluation.json'))):
            cdir = Path(ev_path).parent
            ev = json.loads(Path(ev_path).read_text(encoding='utf-8'))
            fin = float(ev['final']['total_mape'])
            base_m = float(ev['baseline']['total_mape'])
            led = cdir / 'ledger.jsonl'
            best = float('inf')
            arr = np.full(100, np.nan)
            n_ev = 0
            if led.exists():
                with led.open(encoding='utf-8') as f:
                    for line in f:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        n_ev += 1
                        m = row.get('total_mape')
                        if m is not None and np.isfinite(m) and float(m) < best:
                            best = float(m)
                        if n_ev <= 100 and np.isfinite(best):
                            arr[n_ev - 1] = best
            for i in range(100):
                if np.isnan(arr[i]):
                    arr[i] = arr[i - 1] if i > 0 else (base_m if np.isfinite(base_m) else fin)
            curves.append(arr)
            finals.append(fin)
            eval_counts.append(n_ev)
        mat = np.asarray(curves)
        out[key] = {
            'n': int(len(curves)),
            'mean_evals': float(np.mean(eval_counts)),
            'final_median': float(np.median(finals)),
            'median': np.median(mat, axis=0).tolist(),
            'p25': np.percentile(mat, 25, axis=0).tolist(),
            'p75': np.percentile(mat, 75, axis=0).tolist(),
            'mean': np.mean(mat, axis=0).tolist(),
        }

    pat_q = re.compile(r'Q_mape:\s*([0-9.eE+-]+)')
    pat_i = re.compile(r'I_mape:\s*([0-9.eE+-]+)')
    pat_v = re.compile(r'V_mape:\s*([0-9.eE+-]+)')
    p_curves, p_finals, p_evals = [], [], []
    for ev_path in sorted(glob.glob(str(EXP_ROOT / 'paper_agent_full200_merged' / '*' / 'evaluation.json'))):
        cdir = Path(ev_path).parent
        ev = json.loads(Path(ev_path).read_text(encoding='utf-8'))
        fin = float(ev['final']['total_mape'])
        base_m = float(ev['baseline']['total_mape'])
        vals = []
        wpath = cdir / 'warmup.jsonl'
        if wpath.exists():
            with wpath.open(encoding='utf-8') as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    lo = r.get('loss') or {}
                    if all(k in lo and lo[k] is not None for k in ('Q_mape', 'I_mape', 'V_mape')):
                        vals.append(float(lo['Q_mape']) + float(lo['I_mape']) + float(lo['V_mape']))
                    else:
                        vals.append(np.nan)
        mpath = cdir / 'memory.jsonl'
        if mpath.exists():
            mem = json.loads(mpath.read_text(encoding='utf-8'))
            for msg in mem:
                if msg.get('role') != 'user':
                    continue
                txt = msg.get('content', '')
                if 'Here are the results:' not in txt:
                    continue
                mq, mi, mv = pat_q.search(txt), pat_i.search(txt), pat_v.search(txt)
                if mq and mi and mv:
                    vals.append(float(mq.group(1)) + float(mi.group(1)) + float(mv.group(1)))
                else:
                    vals.append(np.nan)
        arr = np.full(100, np.nan)
        best = float('inf')
        for idx, v in enumerate(vals[:100]):
            if np.isfinite(v) and v < best:
                best = v
            if np.isfinite(best):
                arr[idx] = best
        for i in range(100):
            if np.isnan(arr[i]):
                arr[i] = arr[i - 1] if i > 0 else (base_m if np.isfinite(base_m) else fin)
        p_curves.append(arr)
        p_finals.append(fin)
        p_evals.append(len(vals))
    pmat = np.asarray(p_curves)
    out['paper'] = {
        'n': int(len(p_curves)),
        'mean_evals': float(np.mean(p_evals)),
        'final_median': float(np.median(p_finals)),
        'median': np.median(pmat, axis=0).tolist(),
        'p25': np.percentile(pmat, 25, axis=0).tolist(),
        'p75': np.percentile(pmat, 75, axis=0).tolist(),
        'mean': np.mean(pmat, axis=0).tolist(),
    }

    cache_path.write_text(json.dumps(out), encoding='utf-8')
    t_cmaes = next((i + 1 for i, v in enumerate(out['ours_med']['median']) if v < out['cmaes']['median'][-1]), None)
    t_paper = next((i + 1 for i, v in enumerate(out['ours_med']['median']) if v < out['paper']['median'][-1]), None)
    print(f'CONVERGENCE_CROSS: ours_med < cmaes_final({out["cmaes"]["median"][-1]:.2f}%) at t={t_cmaes}; ours_med < paper_final({out["paper"]["median"][-1]:.2f}%) at t={t_paper}')
    return out


def make_fig6(compiled):
    cc = get_convergence_curves()
    t6 = compiled['table6_compute_and_tokens']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.7), gridspec_kw={'wspace': 0.32})

    t = np.arange(1, 101)
    ax1.axvspan(1, 20, color='#F3F4F6', alpha=0.85, zorder=0)
    ax1.axvline(20, color='#9CA3AF', linestyle=':', linewidth=0.9, zorder=1)
    ax1.text(10.5, 0.20, 'Warm-up\n' + r'($t \leq 20$)', ha='center', va='center', fontsize=6.0, style='italic', color=C_GRAY, zorder=2)

    p25 = np.clip(np.asarray(cc['ours_med']['p25']), 0.05, None)
    p75 = np.asarray(cc['ours_med']['p75'])
    ax1.fill_between(t, p25, p75, color=C_OURS_MED, alpha=0.14, zorder=2, label='Ours IQR (25–75%)')

    lines_cfg = [
        ('trf', 'SciPy TRF (0-Tok)', C_PURE, 1.2, '-', 0.85, 3),
        ('de', 'DE (0-Tok)', C_BARE, 1.25, '--', 0.90, 3),
        ('gpbo', 'GP-BO (0-Tok)', '#8B5CF6', 1.30, ':', 0.95, 3),
        ('cmaes', 'CMA-ES (0-Tok)', C_NH, 1.35, '-.', 0.95, 3),
        ('ours_oss', 'Ours (oss-120b)', C_OSS, 1.40, '--', 0.95, 4),
        ('paper', 'Paper (flash, med)', C_PAPER, 1.55, '-', 0.95, 4),
        ('ours_med', 'Ours (flash, med)', C_OURS_MED, 2.20, '-', 1.0, 5),
    ]
    for key, lbl, col, lw, ls, alp, zd in lines_cfg:
        y = np.asarray(cc[key]['median'])
        ax1.plot(t, y, color=col, linewidth=lw, linestyle=ls, alpha=alp, label=lbl, zorder=zd)

    oss_x = cc['ours_oss']['mean_evals']
    oss_y = float(np.interp(oss_x, t, cc['ours_oss']['median']))
    ax1.scatter([oss_x], [oss_y], color=C_OSS, marker='^', s=44, edgecolor='white', linewidth=0.6, zorder=6)

    med_x = cc['ours_med']['mean_evals']
    med_y = float(np.interp(med_x, t, cc['ours_med']['median']))
    ax1.scatter([med_x], [med_y], color=C_OURS_MED, marker='*', s=95, edgecolor='white', linewidth=0.6, zorder=6)

    ax1.set_yscale('log')
    ax1.set_xlim(1, 102)
    ax1.set_ylim(0.08, 450)
    ax1.set_xlabel('PyBaMM Evaluations (Budget Cap = 100)')
    ax1.set_ylabel('Median Best-So-Far MAPE (%) [log]')
    ax1.set_title('200-Case Anytime Convergence (n = 200)', pad=10)
    ax1.legend(loc='upper right', ncol=2, fontsize=5.7, frameon=True, facecolor='white', edgecolor='#E5E7EB', handlelength=1.8, columnspacing=0.9)
    ax1.grid(True, linestyle='--', alpha=0.25)
    panel_tag(ax1, '(a)', x=-0.16, y=1.08)

    dom_labels = ['Main 200\n(÷1)', 'Real-World 9\n(÷25)', 'SEI 5\n(×5)']
    scales = [1.0, 1.0 / 25.0, 5.0]
    med_mapes = [
        t6['Main 200: Ours (flash, med)']['mean_mape'] * scales[0],
        t6['Real-World 9: Ours (med)']['mean_mape'] * scales[1],
        t6['SEI 5: Ours (med)']['mean_mape'] * scales[2],
    ]
    max_mapes = [
        t6['Main 200: Ours (flash, max)']['mean_mape'] * scales[0],
        t6['Real-World 9: Ours (max)']['mean_mape'] * scales[1],
        t6['SEI 5: Ours (max)']['mean_mape'] * scales[2],
    ]
    med_raw = [t6['Main 200: Ours (flash, med)']['mean_mape'], t6['Real-World 9: Ours (med)']['mean_mape'], t6['SEI 5: Ours (med)']['mean_mape']]
    max_raw = [t6['Main 200: Ours (flash, max)']['mean_mape'], t6['Real-World 9: Ours (max)']['mean_mape'], t6['SEI 5: Ours (max)']['mean_mape']]
    med_tok = [t6['Main 200: Ours (flash, med)']['mean_output_tokens'] / 1e3, t6['Real-World 9: Ours (med)']['mean_output_tokens'] / 1e3, t6['SEI 5: Ours (med)']['mean_output_tokens'] / 1e3]
    max_tok = [t6['Main 200: Ours (flash, max)']['mean_output_tokens'] / 1e3, t6['Real-World 9: Ours (max)']['mean_output_tokens'] / 1e3, t6['SEI 5: Ours (max)']['mean_output_tokens'] / 1e3]

    x2 = np.arange(3)
    w = 0.34
    b_m = ax2.bar(x2 - w / 2, med_mapes, w, color=C_OURS_MED, label='Effort = medium')
    b_x = ax2.bar(x2 + w / 2, max_mapes, w, color=C_OURS_MAX, label='Effort = max')
    for bm, bx, rm, rx, tm, tx in zip(b_m, b_x, med_raw, max_raw, med_tok, max_tok):
        ax2.text(bm.get_x() + bm.get_width() / 2, bm.get_height() + 0.08, f'{rm:.2f}%\n({tm:.0f}k)', ha='center', va='bottom', fontsize=6.1, fontweight='bold', color=C_OURS_MED)
        ax2.text(bx.get_x() + bx.get_width() / 2, bx.get_height() + 0.08, f'{rx:.2f}%\n({tx:.0f}k)', ha='center', va='bottom', fontsize=6.1, fontweight='bold', color='#0369A1')
    ax2.set_ylim(0, 3.05)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(dom_labels, fontsize=7.5)
    ax2.set_ylabel('Scaled MAPE (labels show true MAPE & out-tok)')
    ax2.set_title('Effort Sensitivity (p = 0.561 on 200)', pad=10)
    ax2.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#E5E7EB', fontsize=7.0)
    ax2.grid(axis='y', linestyle='--', alpha=0.25)
    panel_tag(ax2, '(b)', x=-0.16, y=1.08)

    save_fig(fig, 'fig6_efficiency_and_effort')


def main():
    compiled = json.loads(COMPILED_PATH.read_text(encoding='utf-8'))
    make_fig2(compiled)
    make_fig3(compiled)
    make_fig4(compiled)
    make_fig5(compiled)
    make_fig6(compiled)
    files = sorted(p.name for p in FIG_DIR.iterdir())
    print('GENERATED:', files)


if __name__ == '__main__':
    main()
