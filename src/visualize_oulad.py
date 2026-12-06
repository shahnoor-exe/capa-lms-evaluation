"""
visualize_oulad.py
Plots empirical OULAD Track A benchmark results across decision weeks (2, 4, 6, 8)
and label budgets (5%, 20%, 100%) at 600 DPI PNG + SVG.
Renames 'SSL-proxy' legends to 'Proxy encoder'.
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def plot_oulad_track_a():
    oulad_summary_path = 'results/oulad/trackA_summary.csv'
    if not os.path.exists(oulad_summary_path):
        print(f"File not found: {oulad_summary_path}")
        return

    df_sum = pd.read_csv(oulad_summary_path)
    os.makedirs('figures/publication', exist_ok=True)

    plt.rcParams.update({
        'font.sans-serif': 'DejaVu Sans',
        'font.family': 'sans-serif',
        'mathtext.fontset': 'dejavusans',
        'figure.dpi': 600,
        'savefig.dpi': 600,
        'svg.fonttype': 'none'
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=600, sharey=True)

    budgets = [0.05, 0.20, 1.00]
    budget_titles = ['5% Label Budget (Real OULAD)', '20% Label Budget (Real OULAD)', '100% Full Labels (Real OULAD)']

    models = [
        ('LR', 'Logistic regression', '#C53030', 's', '--'),
        ('RF', 'Random forest', '#166534', '^', '-.'),
        ('SSL-proxy+LR (frozen)', 'Proxy encoder + LR (frozen)', '#1E4E8C', 'o', '-'),
        ('SSL-proxy (fine-tuned)', 'Proxy encoder (fine-tuned)', '#D97706', 'v', ':'),
        ('Supervised Encoder', 'Supervised encoder', '#64748B', 'd', '-')
    ]

    for idx, (b, title) in enumerate(zip(budgets, budget_titles)):
        ax = axes[idx]
        b_df = df_sum[df_sum['budget'] == b]

        for raw_m, disp_m, col, mkr, ls in models:
            m_df = b_df[b_df['model'] == raw_m].sort_values('week')
            if len(m_df) == 0:
                continue
            ax.plot(
                m_df['week'], m_df['auprc_mean'],
                label=disp_m, color=col, marker=mkr, linestyle=ls,
                linewidth=2.1, markersize=6
            )
            ax.fill_between(
                m_df['week'],
                m_df['auprc_mean'] - m_df['auprc_std'],
                m_df['auprc_mean'] + m_df['auprc_std'],
                color=col, alpha=0.14
            )

        ax.set_title(title, fontsize=11, fontweight='bold', pad=8)
        ax.set_xlabel("Decision Week ($t$)", fontsize=10.5, fontweight='bold')
        if idx == 0:
            ax.set_ylabel("AUPRC (Mean ± 1 SD, 10 Seeds)", fontsize=10.5, fontweight='bold')
        ax.set_xticks([2, 4, 6, 8])
        ax.set_ylim(0.56, 0.76)
        ax.grid(True, linestyle='--', alpha=0.55)
        ax.legend(loc='upper left', frameon=True, fontsize=8.3)

    plt.tight_layout()
    out_png = 'figures/publication/fig4_oulad_trackA_curves.png'
    out_svg = 'figures/publication/fig4_oulad_trackA_curves.svg'
    plt.savefig(out_png, dpi=600, bbox_inches='tight', pad_inches=0.1)
    plt.savefig(out_svg, bbox_inches='tight', pad_inches=0.1)
    plt.close()
    print(f"[+] Saved empirical OULAD Track A curves (600 DPI PNG + SVG) to: {out_png}")


if __name__ == '__main__':
    plot_oulad_track_a()
