"""
visualize.py
Generates 600 DPI PNG and Vector SVG Publication-Grade Figures for the CAPA Framework Paper.
Implements Figures 1, 2, 3, 4, 5, and 6 cleanly with zero clipped labels, exact Table 2
subscripts, Table 4 Configurations 5 & 6 highlighted, 'Proxy encoder' legend naming,
and strict "Simulation, not evidence" markers on synthetic outputs.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def set_pub_style():
    """Sets publication aesthetic style."""
    plt.rcParams.update({
        'font.sans-serif': 'DejaVu Sans',
        'font.family': 'sans-serif',
        'mathtext.fontset': 'dejavusans',
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.titlesize': 11.5,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 8.5,
        'figure.titlesize': 12.5,
        'figure.dpi': 600,
        'savefig.dpi': 600,
        'savefig.bbox': 'tight',
        'svg.fonttype': 'none'
    })


def save_both(fig, png_path: str):
    """Saves both 600 DPI PNG and SVG vector versions."""
    svg_path = os.path.splitext(png_path)[0] + '.svg'
    fig.savefig(png_path, dpi=600, bbox_inches='tight', pad_inches=0.12)
    fig.savefig(svg_path, bbox_inches='tight', pad_inches=0.12)


def generate_figure_1_framework(output_path: str = 'figures/publication/fig1_capa_framework.png'):
    """
    Figure 1: Proposed Architecture of the Causal Self-Supervised CAPA Framework.
    Includes all 7 stages cleanly unclipped, Module A/B/C tier boxes (fixing v3 comment),
    proper math symbols (tau, lambda_c, B_t, h), and insufficient-evidence fallback branch.
    """
    fig, ax = plt.subplots(figsize=(15.5, 6.2), dpi=600)
    ax.set_xlim(-0.2, 15.8)
    ax.set_ylim(-0.3, 5.4)
    ax.axis('off')

    stages = [
        ("1. Windowed\nLMS Data", "Time-ordered logs\n& quality checks", '#EBF4FF', '#1E4E8C'),
        ("2. Sequence\nEncoder", "Contrastive + temporal\npre-training " + r"$f_\theta$", '#EBF4FF', '#1E4E8C'),
        ("3. Embeddings\n& State", "Latent " + r"$h_{i,t}$" + " & expert-\nchecked summaries " + r"$B_t$", '#EBF4FF', '#1E4E8C'),
        ("4. Causal\nLayer", "DAG, AIPW & CATE\nwith pre-action " + r"$Z_t$", '#FFFBEB', '#B45309'),
        ("5. Scenario\nAnalysis", "Potential outcomes\n& uncertainty ranges", '#FFFBEB', '#B45309'),
        ("6. Action\nScoring", r"$\mathrm{score}(a|Z_t) =$" + "\n" + r"$\hat{\tau}_a(Z_t) - \lambda_c c_a$", '#ECFDF5', '#166534'),
        ("7. CAPA &\nReview", "Corrective / preventive\nlabel + sign-off", '#ECFDF5', '#166534'),
    ]

    bw = 1.94
    bh = 1.72
    gap = 0.28
    y_top = 4.05

    centers_x = []
    for i, (title, desc, bg, border) in enumerate(stages):
        cx = 1.0 + i * (bw + gap)
        centers_x.append(cx)
        rect = patches.FancyBboxPatch(
            (cx - bw/2, y_top - bh/2), bw, bh,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=bg, edgecolor=border, linewidth=1.8
        )
        ax.add_patch(rect)
        ax.text(cx, y_top + 0.40, title, ha='center', va='center', fontsize=9.0, fontweight='bold', color='#1A202C', linespacing=1.18)
        ax.text(cx, y_top - 0.34, desc, ha='center', va='center', fontsize=8.0, color='#2D3748', linespacing=1.28)

    # Arrows between Stages 1..7
    for i in range(len(stages) - 1):
        x1 = centers_x[i] + bw/2 + 0.06
        x2 = centers_x[i+1] - bw/2 - 0.06
        arrow = patches.FancyArrowPatch(
            (x1, y_top), (x2, y_top),
            arrowstyle='-|>,head_length=5.5,head_width=3.5',
            color='#2D3748', linewidth=1.7
        )
        ax.add_patch(arrow)

    # Module A, B, C brackets/boxes (Middle Tier) - addressing v3 comment explicitly!
    mod_y = 2.05
    mod_h = 0.92
    modules = [
        (centers_x[0] - bw/2, centers_x[2] + bw/2, "Module A: Representation Learning\n(Stages 1–3; Label-Free Pre-training)", '#DBEAFE', '#1E4E8C'),
        (centers_x[3] - bw/2, centers_x[4] + bw/2, "Module B: Causal Modelling & Scenarios\n(Stages 4–5; Identification & Effects)", '#FEF3C7', '#B45309'),
        (centers_x[5] - bw/2, centers_x[6] + bw/2, "Module C: CAPA Decision Support\n(Stages 6–7; Ranked Actions + Review)", '#D1FAE5', '#166534'),
    ]

    for x_left, x_right, m_label, bg, border in modules:
        w = x_right - x_left
        rect = patches.FancyBboxPatch(
            (x_left, mod_y - mod_h/2), w, mod_h,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            facecolor=bg, edgecolor=border, linewidth=1.6
        )
        ax.add_patch(rect)
        ax.text((x_left + x_right)/2, mod_y, m_label, ha='center', va='center',
                fontsize=8.8, fontweight='bold', color='#1A202C', linespacing=1.3)

    # Vertical dashed connectors from stages down to modules
    for cx in [centers_x[1], (centers_x[3] + centers_x[4])/2, (centers_x[5] + centers_x[6])/2]:
        ax.plot([cx, cx], [y_top - bh/2 - 0.06, mod_y + mod_h/2 + 0.05], color='#718096', linestyle=':', linewidth=1.4)

    # Insufficient Causal Evidence Safeguard Box (Bottom Tier under Module B)
    fb_x = (centers_x[3] + centers_x[4]) / 2
    fb_y = 0.55
    fb_w = 7.4
    fb_h = 0.94
    fb_rect = patches.FancyBboxPatch(
        (fb_x - fb_w/2, fb_y - fb_h/2), fb_w, fb_h,
        boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor='#FEF2F2', edgecolor='#C53030', linewidth=1.8, linestyle='--'
    )
    ax.add_patch(fb_rect)
    ax.text(fb_x, fb_y,
            "Safeguard: Overlap / Identification Check Fails\n" + r"$\rightarrow$ Output risk & representation only; human review (no causal claim)",
            ha='center', va='center', fontsize=8.7, fontweight='bold', color='#9B2C2C', linespacing=1.35)

    # Arrow from Module B down to Safeguard
    safeguard_arrow = patches.FancyArrowPatch(
        (fb_x, mod_y - mod_h/2 - 0.06), (fb_x, fb_y + fb_h/2 + 0.06),
        arrowstyle='-|>,head_length=5.5,head_width=3.5',
        color='#C53030', linewidth=1.8
    )
    ax.add_patch(safeguard_arrow)

    save_both(fig, output_path)
    plt.close(fig)
    print(f"[+] Saved Figure 1 (600 DPI PNG + SVG) to: {output_path}")


def generate_figure_2_causal_graph(output_path: str = 'figures/publication/fig2_causal_graph.png'):
    """
    Figure 2: Time-Ordered Causal Structural DAG matching Table 2 notation exactly:
    C (Baseline covariates), X_{1:t} (LMS logs) -> B_t (Pre-action behavioural summary),
    A_t (Support action), M_{t+1} (Subsequent behaviour mediator), Y (Final outcome),
    U (Unmeasured circumstances).
    """
    fig, ax = plt.subplots(figsize=(11.5, 6.4), dpi=600)
    ax.set_xlim(0.2, 11.4)
    ax.set_ylim(0.1, 6.5)
    ax.axis('off')

    # Nodes (x, y, width, height, symbol, desc, bg, border, dashed)
    nodes = {
        'X': (1.4, 1.4, 2.0, 1.1, r"$X_{1:t}$", "Windowed LMS\nClickstreams", '#F7FAFC', '#4A5568', False),
        'B': (1.4, 3.5, 2.1, 1.15, r"$B_t$", "Pre-action Behaviour\n(Before decision)", '#EBF8FF', '#2B6CB0', False),
        'C': (4.2, 1.4, 2.3, 1.15, r"$C$", "Baseline Covariates\n& Prior Attainment", '#EBF8FF', '#2B6CB0', False),
        'A': (4.8, 4.5, 2.3, 1.15, r"$A_t$", "Support Action\n(Decision week " + r"$t$" + ")", '#ECFDF5', '#2F855A', False),
        'M': (7.8, 4.5, 2.4, 1.15, r"$M_{t+1}$", "Subsequent Behaviour\n(Post-action mediator)", '#FFFBEB', '#B45309', False),
        'Y': (7.8, 1.4, 2.2, 1.15, r"$Y$", "Final Academic\nOutcome (" + r"$Y \in \{0,1\}$" + ")", '#FAF5FF', '#6B46C1', False),
        'U': (10.0, 3.0, 2.2, 1.15, r"$U$", "Unmeasured Factors\n(Motivation, workload)", '#FFF5F5', '#C53030', True),
    }

    for k, (x, y, w, h, sym, desc, bg, border, is_dashed) in nodes.items():
        rect = patches.FancyBboxPatch(
            (x - w/2, y - h/2), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=bg, edgecolor=border, linewidth=2.0,
            linestyle='--' if is_dashed else '-'
        )
        ax.add_patch(rect)
        ax.text(x, y + 0.22, sym, ha='center', va='center', fontsize=13.5, fontweight='bold', color='#1A202C')
        ax.text(x, y - 0.24, desc, ha='center', va='center', fontsize=8.3, color='#4A5568', linespacing=1.25)

    def draw_edge(k1, k2, style='-', color='#2D3748', curve=0.0, label=None, label_offset=(0, 0)):
        x1, y1, w1, h1 = nodes[k1][:4]
        x2, y2, w2, h2 = nodes[k2][:4]
        dx, dy = x2 - x1, y2 - y1
        # Parametric intersection with padded rectangle
        sx_scale = (w1/2 + 0.08) / max(abs(dx), 1e-6)
        sy_scale = (h1/2 + 0.08) / max(abs(dy), 1e-6)
        s_t = min(sx_scale, sy_scale)
        ex_scale = (w2/2 + 0.08) / max(abs(dx), 1e-6)
        ey_scale = (h2/2 + 0.08) / max(abs(dy), 1e-6)
        e_t = min(ex_scale, ey_scale)
        sx, sy = x1 + dx * s_t, y1 + dy * s_t
        ex, ey = x2 - dx * e_t, y2 - dy * e_t

        arrow = patches.FancyArrowPatch(
            (sx, sy), (ex, ey),
            arrowstyle='-|>,head_length=6.0,head_width=3.8',
            connectionstyle=f"arc3,rad={curve}",
            color=color, linewidth=1.8, linestyle=style
        )
        ax.add_patch(arrow)
        if label:
            mx = (sx + ex)/2 + label_offset[0]
            my = (sy + ey)/2 + label_offset[1]
            ax.text(mx, my, label, ha='center', va='center', fontsize=8.3, fontweight='bold', color=color,
                    bbox=dict(boxstyle='round,pad=0.18', facecolor='white', edgecolor='none', alpha=0.85))

    # Solid observed causal edges
    draw_edge('X', 'B', color='#2B6CB0')
    draw_edge('C', 'B', color='#2B6CB0', curve=-0.12)
    draw_edge('C', 'A', color='#2B6CB0', curve=0.05)
    draw_edge('C', 'Y', color='#2D3748', label='Direct / baseline', label_offset=(0, -0.22))
    draw_edge('B', 'A', color='#2B6CB0', label=r'Adjustment $Z_t=(C,B_t)$', label_offset=(0.15, -0.35))
    draw_edge('B', 'Y', color='#2D3748', curve=-0.15)
    # Draw B_t -> M_{t+1} cleanly arcing above A_t
    bx, by, bw_b, bh_b = nodes['B'][:4]
    mx, my, mw_m, mh_m = nodes['M'][:4]
    bm_arrow = patches.FancyArrowPatch(
        (bx + 0.15, by + bh_b/2 + 0.08),
        (mx - 0.15, my + mh_m/2 + 0.08),
        arrowstyle='-|>,head_length=6.0,head_width=3.8',
        connectionstyle="arc3,rad=-0.38",
        color='#4A5568', linewidth=1.8
    )
    ax.add_patch(bm_arrow)
    draw_edge('A', 'M', color='#2F855A', label='Mediated', label_offset=(0, 0.22))
    draw_edge('A', 'Y', color='#2F855A', label='Direct effect', label_offset=(-0.55, 0.15))
    draw_edge('M', 'Y', color='#B45309')

    # Unmeasured confounding dotted paths
    draw_edge('U', 'A', style='--', color='#C53030', curve=-0.26, label=r'Confounding ($\gamma$)', label_offset=(0.70, -0.22))
    draw_edge('U', 'Y', style='--', color='#C53030', curve=-0.18, label=r'Bias ($\delta$)', label_offset=(0.45, -0.22))

    # Legend note at bottom
    ax.text(5.8, 0.35,
            r"Dotted red paths denote possible unmeasured confounding via $U$; adjustment set $Z_t = (C, B_t)$ excludes post-treatment mediator $M_{t+1}$.",
            ha='center', va='center', fontsize=8.5, style='italic', color='#4A5568')

    save_both(fig, output_path)
    plt.close(fig)
    print(f"[+] Saved Figure 2 (600 DPI PNG + SVG) to: {output_path}")


def generate_figure_3_evaluation_protocol(output_path: str = 'figures/publication/fig3_evaluation_protocol.png'):
    """
    Figure 3: Proposed Evaluation Design in Three Clear Columns (Track A, Track B, Track C).
    Explicitly highlights Table 4 Configurations 5 and 6 as the proposed models.
    """
    fig, ax = plt.subplots(figsize=(13.5, 6.8), dpi=600)
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 7.2)
    ax.axis('off')

    columns = [
        {
            'x': 2.1, 'title': 'Track A: Predictive Evaluation',
            'sub': 'OULAD Benchmark & Synthetic Cohort',
            'bg': '#EBF3FA', 'border': '#1E4E8C',
            'bullets': [
                r"$\bullet$ Student-disjoint 70/30 split:",
                r"   OULAD ($N_{\mathrm{test}}=9,724$); Synthetic ($N_{\mathrm{test}}=1,800$)",
                r"$\bullet$ Decision epochs: weeks $t \in \{2, 4, 6, 8\}$",
                r"$\bullet$ Label budgets: 5%, 20%, 100% of train labels",
                r"$\bullet$ Proposed models (Table 4):",
                r"   Config. 5 (frozen encoder + LR head)",
                r"   Config. 6 (fine-tuned SSL encoder)",
                r"$\bullet$ Baselines: Configs. 1–4 (LR, RF, LSTM/GRU,",
                r"   Transformer) & Config. 7 (supervised scratch)",
                r"$\bullet$ Metrics: AUPRC, Recall@$P\geq 0.70$, Brier,",
                r"   ECE, weekly $F_1$, EPG (10 random seeds)"
            ]
        },
        {
            'x': 6.3, 'title': 'Track B: Causal & Policy Study',
            'sub': 'Semi-Synthetic Ground-Truth Recovery',
            'bg': '#ECFDF5', 'border': '#166534',
            'bullets': [
                r"$\bullet$ Known DGP Eq. (12) on fixed covariates",
                r"$\bullet$ Unmeasured confounding $\gamma \in \{0,0.5,1,1.5,2\}$",
                r"$\bullet$ Risk–effect divergence ($r \approx -0.02$)",
                r"   for balanced testing of H3",
                r"$\bullet$ Estimators: Naive, Outcome Regression,",
                r"   IPW, 3-fold cross-fitted AIPW, Oracle PS",
                r"$\bullet$ Causal metrics: ATE error, CATE RMSE,",
                r"   95% CI coverage, E-value sensitivity",
                r"$\bullet$ Action policies (30% budget): None, Random,",
                r"   Rule-based, Risk-only, Effect-based",
                r"   ($\lambda_c \in \{0, 0.01, 0.03\}$), and Oracle"
            ]
        },
        {
            'x': 10.5, 'title': 'Track C: Interpretability Study',
            'sub': 'Planned Educator Evaluation & Checks',
            'bg': '#FAF5FF', 'border': '#5B21B6',
            'bullets': [
                r"$\bullet$ Sample size: $\geq 24$ university teachers",
                r"   (80% power for SMD $\approx 0.65$, two-sided 5%)",
                r"$\bullet$ Crossover design: 6 student cases rated",
                r"   twice in counterbalanced order",
                r"$\bullet$ Comparison: Causal scenario explanations",
                r"   versus SHAP-only feature attributions",
                r"$\bullet$ 5-point Likert ratings: clarity,",
                r"   actionability, perceived usefulness",
                r"$\bullet$ Hypothesis test: Wilcoxon signed-rank",
                r"   on teacher means + mixed-effects check",
                r"$\bullet$ Algorithmic checks: seed stability &",
                r"   driver-perturbation faithfulness"
            ]
        }
    ]

    col_w, col_h = 3.85, 6.45
    y_center = 3.55
    for col in columns:
        x = col['x']
        rect = patches.FancyBboxPatch(
            (x - col_w/2, y_center - col_h/2), col_w, col_h,
            boxstyle="round,pad=0.08,rounding_size=0.18",
            facecolor=col['bg'], edgecolor=col['border'], linewidth=2.0
        )
        ax.add_patch(rect)

        header_h = 0.92
        header_rect = patches.FancyBboxPatch(
            (x - col_w/2, y_center + col_h/2 - header_h), col_w, header_h,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=col['border'], edgecolor=col['border']
        )
        ax.add_patch(header_rect)
        ax.text(x, y_center + col_h/2 - 0.30, col['title'], ha='center', va='center',
                fontsize=10.2, fontweight='bold', color='#FFFFFF')
        ax.text(x, y_center + col_h/2 - 0.66, col['sub'], ha='center', va='center',
                fontsize=8.5, color='#E2E8F0')

        by_start = y_center + col_h/2 - header_h - 0.35
        step = 0.44
        for i, bullet in enumerate(col['bullets']):
            ax.text(x - col_w/2 + 0.16, by_start - i * step, bullet,
                    ha='left', va='center', fontsize=8.3, color='#1A202C')

    save_both(fig, output_path)
    plt.close(fig)
    print(f"[+] Saved Figure 3 (600 DPI PNG + SVG) to: {output_path}")


def generate_figure_4_trackA_curves(
    results_path: str = 'results/synthetic/trackA_results.csv',
    output_path: str = 'figures/publication/fig4_trackA_curves.png'
):
    """Figure 4: Track A Synthetic Data Curves with 'Proxy encoder' legend naming."""
    df = pd.read_csv(results_path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.7), dpi=600, sharey=True)

    models = [
        ('SSL-proxy+LR (frozen)', 'Proxy encoder + LR (frozen)', '#1E4E8C', 'o', '-'),
        ('LR', 'Logistic regression', '#C53030', 's', '--'),
        ('RF', 'Random forest', '#166534', '^', '-.'),
        ('SSL-proxy (fine-tuned)', 'Proxy encoder (fine-tuned)', '#D97706', 'v', ':'),
        ('Supervised Encoder', 'Supervised encoder', '#64748B', 'd', '-')
    ]

    weeks = [2, 4, 6, 8]

    for ax, budget_val, panel_title in [
        (ax1, 0.05, "5% Training Label Budget\n(Simulation, not evidence)"),
        (ax2, 1.00, "100% Training Label Budget\n(Simulation, not evidence)")
    ]:
        bdf = df[df['budget'] == budget_val]
        for raw_name, disp_name, col, mkr, ls in models:
            sub = bdf[bdf['model'] == raw_name]
            means = [sub[sub['week'] == w]['auprc'].mean() for w in weeks]
            stds = [sub[sub['week'] == w]['auprc'].std() for w in weeks]
            ax.plot(weeks, means, label=disp_name, color=col, marker=mkr, linestyle=ls, linewidth=2.1, markersize=6)
            ax.fill_between(weeks, np.array(means) - np.array(stds), np.array(means) + np.array(stds),
                            color=col, alpha=0.14)
        ax.set_title(panel_title, fontsize=10.5, fontweight='bold')
        ax.set_xlabel("Decision Week ($t$)", fontsize=10)
        ax.set_xticks(weeks)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='lower left' if budget_val == 0.05 else 'lower right', frameon=True, fontsize=8.3)

    ax1.set_ylabel("Area Under Precision–Recall Curve (AUPRC)", fontsize=10)
    ax1.set_ylim(0.65, 0.755)
    plt.tight_layout()
    save_both(fig, output_path)
    plt.close(fig)
    print(f"[+] Saved Figure 4 (600 DPI PNG + SVG) to: {output_path}")


def generate_figure_5_trackB_bias_policy(
    track_b_path: str = 'results/synthetic/trackB_results.csv',
    policy_path: str = 'results/synthetic/policy_results.csv',
    output_path: str = 'figures/publication/fig5_trackB_bias_policy.png'
):
    """Figure 5: Track B Estimator ATE Error across Gamma (left) and Policy Value in pp (right)."""
    df_b = pd.read_csv(track_b_path)
    df_pol = pd.read_csv(policy_path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9), dpi=600)

    gammas = sorted(df_b['gamma'].unique())
    estimators = [
        ('Naive', 'Naive', '#C53030', 's', '--'),
        ('Outcome regression', 'Outcome regression', '#2B6CB0', 'o', '-.'),
        ('IPW', 'IPW', '#D97706', '^', ':'),
        ('AIPW', 'AIPW (3-fold CF)', '#166534', 'D', '-'),
        ('AIPW (Oracle PS)', 'AIPW (Oracle PS check)', '#1A202C', '*', '--')
    ]

    for est_name, disp_name, col, mkr, ls in estimators:
        sub = df_b[df_b['est'] == est_name]
        if len(sub) == 0:
            continue
        means = [sub[sub['gamma'] == g]['err'].mean() for g in gammas]
        stds = [sub[sub['gamma'] == g]['err'].std() for g in gammas]
        ax1.plot(gammas, means, label=disp_name, color=col, marker=mkr, linestyle=ls, linewidth=2.0, markersize=6)
        if est_name != 'AIPW (Oracle PS)':
            ax1.fill_between(gammas, np.array(means) - np.array(stds), np.array(means) + np.array(stds),
                             color=col, alpha=0.11)

    ax1.axhline(0, color='#4A5568', linestyle='-', linewidth=1.2, alpha=0.7)
    ax1.set_title("Estimator Mean Error vs Confounding ($\\gamma$)\n(Simulation, not evidence)", fontsize=10.5, fontweight='bold')
    ax1.set_xlabel(r"Hidden Confounding Strength ($\gamma$)", fontsize=10)
    ax1.set_ylabel(r"ATE Estimation Error ($\hat{\tau} - \tau^*$)", fontsize=10)
    ax1.set_xticks(gammas)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(loc='upper left', frameon=True, fontsize=8.0)

    # Right Panel: Policy Value in percentage points (mean across all 30 runs at lambda_c=0)
    sub_pol0 = df_pol[df_pol['lambda_c'] == 0.0]
    p_rules = ['random', 'rule_based', 'risk_only', 'effect_based', 'oracle']
    rule_labels = ['Random', 'Rule-based', 'Risk-only', 'Effect-based', 'Oracle']
    means = [sub_pol0[r].mean() * 100.0 for r in p_rules]
    stds = [sub_pol0[r].std() * 100.0 for r in p_rules]

    colors = ['#94A3B8', '#ED8936', '#E53E3E', '#2F855A', '#6B46C1']
    x_pos = np.arange(len(rule_labels))

    bars = ax2.bar(x_pos, means, yerr=stds, capsize=4, color=colors, edgecolor='#1A202C', linewidth=1.1, alpha=0.88)
    for bar, m, s in zip(bars, means, stds):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + s + 0.06, f"{m:.2f}",
                 ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    ax2.set_title("Policy Value by Selection Rule ($\\lambda_c=0$, 30 runs)\n(Top 30% Budget; Simulation, not evidence)",
                  fontsize=10.5, fontweight='bold')
    ax2.set_ylabel("Population Success Gain (percentage points)", fontsize=10)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(rule_labels, rotation=12, ha='right', fontsize=9.2)
    ax2.set_ylim(0, max(means) * 1.24)
    ax2.grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    save_both(fig, output_path)
    plt.close(fig)
    print(f"[+] Saved Figure 5 (600 DPI PNG + SVG) to: {output_path}")


def generate_figure_6_pipeline(output_path: str = 'figures/publication/fig6_pipeline_architecture.png'):
    """Figure 6: Reproducible Implementation Pipeline Architecture (no overflowing boxes, uses h_{i,t} and Proxy Encoder)."""
    fig, ax = plt.subplots(figsize=(13.2, 4.8), dpi=600)
    ax.set_xlim(0, 13.4)
    ax.set_ylim(0, 4.8)
    ax.axis('off')

    stages = [
        ("1. Data Prep & Loading",
         "Synthetic (N=6,000, 8% gaps)\n& OULAD (N=32,593 enrolments)\n70/30 student-disjoint splits",
         1.65, 3.1, '#EBF4FF', '#1E4E8C'),
        ("2. Proxy Encoder Layer",
         "Next-step activity MLP +\nPCA sequence summary " + r"$h_{i,t}$" + "\nTrack A benchmarks (10 seeds)",
         4.95, 3.1, '#EBF8FF', '#2B6CB0'),
        ("3. Causal Engine",
         "3-fold cross-fitted AIPW &\nOracle PS check; confounding\nsweep " + r"$\gamma \in [0, 2.0]$",
         8.25, 3.1, '#ECFDF5', '#166534'),
        ("4. Policy Ranking",
         "Net uplift " + r"$\hat{\tau}_i - \lambda_c c_a$" + "\nDivergence scenario & cost\npenalties (30% budget)",
         11.55, 3.1, '#FAF5FF', '#5B21B6')
    ]

    bw, bh = 2.75, 1.95
    for title, desc, x, y, bg, border in stages:
        rect = patches.FancyBboxPatch(
            (x - bw/2, y - bh/2), bw, bh,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=bg, edgecolor=border, linewidth=1.9
        )
        ax.add_patch(rect)
        ax.text(x, y + 0.56, title, ha='center', va='center', fontsize=9.8, fontweight='bold', color='#1A202C')
        ax.text(x, y - 0.22, desc, ha='center', va='center', fontsize=8.3, color='#2D3748', linespacing=1.35)

    for i in range(len(stages) - 1):
        x1 = stages[i][2] + bw/2 + 0.08
        x2 = stages[i+1][2] - bw/2 - 0.08
        arrow = patches.FancyArrowPatch(
            (x1, 3.1), (x2, 3.1),
            arrowstyle='-|>,head_length=5.5,head_width=3.5',
            color='#2D3748', linewidth=1.8
        )
        ax.add_patch(arrow)

    note_rect = patches.FancyBboxPatch(
        (0.3, 0.35), 12.6, 1.05,
        boxstyle="round,pad=0.08,rounding_size=0.12",
        facecolor='#F1F5F9', edgecolor='#94A3B8', linewidth=1.4
    )
    ax.add_patch(note_rect)
    ax.text(6.6, 1.04, "Reproducible Code Pipeline (Sections 4.1–4.8)",
            ha='center', va='center', fontsize=9.5, fontweight='bold', color='#1A202C')
    ax.text(6.6, 0.65,
            "generate_data.py / oulad_loader.py  ->  track_a.py / run_oulad_track_a.py  ->  bootstrap_oulad.py  ->  track_b.py  ->  visualize.py / visualize_oulad.py",
            ha='center', va='center', fontsize=8.0, color='#334155')

    save_both(fig, output_path)
    plt.close(fig)
    print(f"[+] Saved Figure 6 (600 DPI PNG + SVG) to: {output_path}")


def generate_all_figures():
    """Generates all publication-ready figures at 600 DPI PNG + SVG."""
    set_pub_style()
    os.makedirs('figures/publication', exist_ok=True)
    generate_figure_1_framework()
    generate_figure_2_causal_graph()
    generate_figure_3_evaluation_protocol()
    generate_figure_4_trackA_curves()
    generate_figure_5_trackB_bias_policy()
    generate_figure_6_pipeline()
    print("\n[+] All 6 figures generated successfully at 600 DPI PNG + SVG.\n")


if __name__ == '__main__':
    generate_all_figures()
