"""
track_b.py
Track B: Causal Estimation, Unmeasured Confounding Sensitivity, and Policy Allocation
Implements Section 4.2, Section 4.4, Section 4.5, and Section 4.8.3 of the CAPA Proposal Manuscript.

FIXED ESTIMATOR & ORACLE PROPENSITY CHECK:
- Previously, prob_y1 was mistakenly computed from the binary realization Y_0 rather than the
  latent baseline probability prob_success_y0, clipping uplift to zero when Y_0=1 and halving
  the effective ATE (~0.027 vs 0.056).
- Corrected to sample potential outcomes Y(0) ~ Bernoulli(prob_y0) and Y(1) ~ Bernoulli(clip(prob_y0 + tau(Z), 0, 1)),
  using standardized interaction features [A, Z_s, A * Z_s] for outcome modeling, and comparing
  against an explicit AIPW (Oracle PS) check.

CRITICAL NOTICE:
SIMULATION, NOT EVIDENCE.
Causal results reflect estimator behavior under known generative assumptions.
They do not demonstrate real-world intervention efficacy.
"""

import os
import argparse
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold


def compute_e_value(risk_diff: float, baseline_risk: float) -> float:
    """
    Computes the E-value for a risk difference, converting first to risk ratio scale.
    E-value = RR + sqrt(RR * (RR - 1)) if RR >= 1.
    """
    p0 = max(baseline_risk, 0.01)
    p1 = np.clip(p0 + risk_diff, 0.001, 0.999)
    rr = p1 / p0
    if rr < 1.0:
        rr = 1.0 / max(rr, 1e-4)
    if rr <= 1.0:
        return 1.0
    return float(rr + np.sqrt(rr * (rr - 1.0)))


def run_track_b(
    data_path: str = 'data/synthetic/full_synthetic_dataset.csv',
    students_path: str = 'data/synthetic/students_synthetic.csv',
    output_dir: str = 'results/synthetic',
    gammas: list[float] = None,
    n_reps: int = 6,
    base_seed: int = 101,
    budget_fraction: float = 0.30,
    cost_penalties: list[float] = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Runs Track B semi-synthetic intervention experiment across gamma confounding sweep.
    Evaluates:
    - Estimators: Naive, Outcome Regression, IPW, AIPW (3-fold cross-fitting),
      and AIPW (Oracle PS) diagnostic check
    - Metrics: ATE error, 95% CI coverage, CATE RMSE, E-value
    - Policies: None, Random, Rule-based, Risk-only, Effect-based, Oracle
      under cost penalties lambda_c in {0, 0.01, 0.03}
    - Tests Hypothesis H3 fairly under risk-effect divergence scenario.
    """
    if gammas is None:
        gammas = [0.0, 0.5, 1.0, 1.5, 2.0]
    if cost_penalties is None:
        cost_penalties = [0.0, 0.01, 0.03]

    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(data_path)
    df_st = pd.read_csv(students_path)
    df = df.merge(df_st[['student_id', 'prob_success_y0']], on='student_id', how='left')
    N = len(df)
    K = int(budget_fraction * N)

    # Measured adjustment set Z (strictly excluding hidden U)
    Z_cols = [
        'prior_attainment', 'previous_attempts', 'disability',
        'clicks_w4', 'late_w4', 'cum_clicks_w4'
    ]
    Z = df[Z_cols].values
    Z_s = (Z - np.mean(Z, axis=0)) / (np.std(Z, axis=0) + 1e-8)
    U = df['hidden_confounder_U'].values

    prob_y0 = df['prob_success_y0'].values
    nominal_cate = df['true_cate'].values
    prob_y1 = np.clip(prob_y0 + nominal_cate, 0.0, 1.0)
    true_cate = prob_y1 - prob_y0
    true_ate = float(np.mean(true_cate))

    # Standardize continuous features for assignment generator
    z_clicks_norm = (Z[:, 3] - np.mean(Z[:, 3])) / (np.std(Z[:, 3]) + 1e-5)
    z_prior_norm = (Z[:, 0] - 55.0) / 12.0

    # Risk vs Effect correlation check
    risk_0 = 1.0 - prob_y0
    corr_risk_eff = float(np.corrcoef(risk_0, true_cate)[0, 1])

    print("=" * 84)
    print("  RUNNING TRACK B: CAUSAL ESTIMATION & POLICY ALLOCATION (FIXED DGP + ORACLE CHECK)")
    print(f"  True Population ATE (tau*): {true_ate:.4f} | Corr(Baseline Risk, Effect): {corr_risk_eff:.4f}")
    print(f"  Confounding sweep (gamma): {gammas} | Replications per gamma: {n_reps}")
    print("  Estimators: Naive, Outcome Regression, IPW, AIPW (3-fold CF), AIPW (Oracle PS)")
    print(f"  Policy budget capacity: {budget_fraction * 100:.0f}% ({K} students)")
    print("  NOTICE: SIMULATION, NOT EVIDENCE")
    print("=" * 84 + "\n")

    track_b_records = []
    policy_records = []

    X_1 = np.hstack([np.ones((N, 1)), Z_s, Z_s])
    X_0 = np.hstack([np.zeros((N, 1)), Z_s, np.zeros_like(Z_s)])

    for gamma in gammas:
        print(f"--> Evaluating Confounding Level gamma = {gamma:.2f}...")

        for rep in range(n_reps):
            rep_seed = base_seed + int(gamma * 100) + rep
            rng = np.random.RandomState(rep_seed)

            # 1. Action Assignment Mechanism with Confounding gamma * U
            logit_e = -0.45 - 0.40 * z_clicks_norm + 0.35 * Z[:, 4] - 0.25 * z_prior_norm + gamma * U
            e_true = expit(logit_e)
            A = rng.binomial(1, e_true)

            # 2. Potential Outcomes Realization (from probabilities prob_y0 and prob_y1)
            Y0_sim = rng.binomial(1, prob_y0)
            Y1_sim = rng.binomial(1, prob_y1)
            Y = np.where(A == 1, Y1_sim, Y0_sim)
            baseline_risk = float(np.mean(1.0 - Y0_sim))

            # -------------------------------------------------------------
            # ESTIMATOR 1: NAIVE MEAN DIFFERENCE
            # -------------------------------------------------------------
            n1 = np.sum(A == 1)
            n0 = np.sum(A == 0)
            if n1 > 0 and n0 > 0:
                tau_naive = float(np.mean(Y[A == 1]) - np.mean(Y[A == 0]))
            else:
                tau_naive = 0.0
            err_naive = tau_naive - true_ate

            # -------------------------------------------------------------
            # ESTIMATOR 2: OUTCOME REGRESSION (G-COMPUTATION WITH INTERACTIONS)
            # -------------------------------------------------------------
            A_col = A.reshape(-1, 1)
            X_or = np.hstack([A_col, Z_s, A_col * Z_s])
            clf_or = LogisticRegression(max_iter=500, random_state=rep_seed)
            clf_or.fit(X_or, Y)

            mu1_hat = clf_or.predict_proba(X_1)[:, 1]
            mu0_hat = clf_or.predict_proba(X_0)[:, 1]
            cate_or = mu1_hat - mu0_hat
            tau_or = float(np.mean(cate_or))
            err_or = tau_or - true_ate
            cate_rmse_or = float(np.sqrt(np.mean((cate_or - true_cate) ** 2)))

            # -------------------------------------------------------------
            # ESTIMATOR 3: INVERSE PROBABILITY WEIGHTING (IPW)
            # -------------------------------------------------------------
            clf_ps = LogisticRegression(max_iter=500, random_state=rep_seed)
            clf_ps.fit(Z_s, A)
            e_hat = np.clip(clf_ps.predict_proba(Z_s)[:, 1], 0.05, 0.95)
            tau_ipw = float(np.mean((A * Y) / e_hat - ((1.0 - A) * Y) / (1.0 - e_hat)))
            err_ipw = tau_ipw - true_ate

            # -------------------------------------------------------------
            # ESTIMATOR 4: AIPW (DOUBLY ROBUST WITH 3-FOLD CROSS-FITTING)
            # + DIAGNOSTIC CHECK: AIPW WITH ORACLE PROPENSITY SCORE (e_true)
            # -------------------------------------------------------------
            kf = KFold(n_splits=3, shuffle=True, random_state=rep_seed)
            gamma_dr = np.zeros(N)
            gamma_dr_orc = np.zeros(N)
            cate_cf = np.zeros(N)
            mu0_cf = np.zeros(N)

            for tr_idx, te_idx in kf.split(Z_s):
                clf_or_k = LogisticRegression(max_iter=500, random_state=rep_seed)
                clf_or_k.fit(X_or[tr_idx], Y[tr_idx])

                clf_ps_k = LogisticRegression(max_iter=500, random_state=rep_seed)
                clf_ps_k.fit(Z_s[tr_idx], A[tr_idx])

                m1_k = clf_or_k.predict_proba(X_1[te_idx])[:, 1]
                m0_k = clf_or_k.predict_proba(X_0[te_idx])[:, 1]
                e_k = np.clip(clf_ps_k.predict_proba(Z_s[te_idx])[:, 1], 0.05, 0.95)
                e_o = np.clip(e_true[te_idx], 0.02, 0.98)

                y_k = Y[te_idx]
                a_k = A[te_idx]
                gamma_dr[te_idx] = m1_k - m0_k + (a_k * (y_k - m1_k)) / e_k - ((1.0 - a_k) * (y_k - m0_k)) / (1.0 - e_k)
                gamma_dr_orc[te_idx] = m1_k - m0_k + (a_k * (y_k - m1_k)) / e_o - ((1.0 - a_k) * (y_k - m0_k)) / (1.0 - e_o)
                cate_cf[te_idx] = m1_k - m0_k
                mu0_cf[te_idx] = m0_k

            tau_aipw = float(np.mean(gamma_dr))
            err_aipw = tau_aipw - true_ate
            se_aipw = float(np.std(gamma_dr, ddof=1) / np.sqrt(N))
            ci_lower = tau_aipw - 1.96 * se_aipw
            ci_upper = tau_aipw + 1.96 * se_aipw
            ci_covered = int((ci_lower <= true_ate) and (true_ate <= ci_upper))
            cate_rmse_aipw = float(np.sqrt(np.mean((cate_cf - true_cate) ** 2)))
            e_val = compute_e_value(tau_aipw, baseline_risk=baseline_risk)

            tau_orc_ps = float(np.mean(gamma_dr_orc))
            err_orc_ps = tau_orc_ps - true_ate
            se_orc_ps = float(np.std(gamma_dr_orc, ddof=1) / np.sqrt(N))
            ci_l_orc = tau_orc_ps - 1.96 * se_orc_ps
            ci_u_orc = tau_orc_ps + 1.96 * se_orc_ps
            cov_orc = int((ci_l_orc <= true_ate) and (true_ate <= ci_u_orc))

            estimators_data = [
                ('Naive', tau_naive, err_naive, np.nan, np.nan, np.nan, np.nan, compute_e_value(tau_naive, baseline_risk)),
                ('Outcome regression', tau_or, err_or, np.nan, np.nan, np.nan, cate_rmse_or, compute_e_value(tau_or, baseline_risk)),
                ('IPW', tau_ipw, err_ipw, np.nan, np.nan, np.nan, np.nan, compute_e_value(tau_ipw, baseline_risk)),
                ('AIPW', tau_aipw, err_aipw, ci_lower, ci_upper, ci_covered, cate_rmse_aipw, e_val),
                ('AIPW (Oracle PS)', tau_orc_ps, err_orc_ps, ci_l_orc, ci_u_orc, cov_orc, cate_rmse_aipw, compute_e_value(tau_orc_ps, baseline_risk)),
                ('CATE RMSE', cate_rmse_aipw, cate_rmse_aipw, np.nan, np.nan, np.nan, cate_rmse_aipw, e_val)
            ]

            for name, est_val, err_val, ci_l, ci_u, ci_cov, rmse_val, ev in estimators_data:
                track_b_records.append({
                    'gamma': gamma,
                    'rep': rep,
                    'seed': rep_seed,
                    'est': name,
                    'est_ate': est_val,
                    'err': err_val,
                    'true_ate': true_ate,
                    'ci_lower': ci_l,
                    'ci_upper': ci_u,
                    'ci_covered': ci_cov,
                    'cate_rmse': rmse_val,
                    'e_value': ev
                })

            # -------------------------------------------------------------
            # POLICY ALLOCATION COMPARISON (HYPOTHESIS H3)
            # Evaluated under cost penalties lambda_c in {0, 0.01, 0.03}
            # -------------------------------------------------------------
            pred_risk = 1.0 - mu0_cf
            pred_effect = cate_cf

            for lmb in cost_penalties:
                val_none = 0.0
                rand_indices = rng.choice(N, size=K, replace=False)
                val_random = float(np.sum(true_cate[rand_indices] - lmb) / N)

                rule_indices = np.argsort(df['cum_clicks_w4'].values)[:K]
                val_rule = float(np.sum(true_cate[rule_indices] - lmb) / N)

                risk_indices = np.argsort(-pred_risk)[:K]
                val_risk = float(np.sum(true_cate[risk_indices] - lmb) / N)

                eff_indices = np.argsort(-(pred_effect - lmb))[:K]
                val_effect = float(np.sum(true_cate[eff_indices] - lmb) / N)

                oracle_indices = np.argsort(-(true_cate - lmb))[:K]
                val_oracle = float(np.sum(true_cate[oracle_indices] - lmb) / N)

                policy_records.append({
                    'gamma': gamma,
                    'rep': rep,
                    'seed': rep_seed,
                    'lambda_c': lmb,
                    'none': val_none,
                    'random': val_random,
                    'rule_based': val_rule,
                    'risk_only': val_risk,
                    'effect_based': val_effect,
                    'oracle': val_oracle
                })

    df_track_b = pd.DataFrame(track_b_records)
    df_policy = pd.DataFrame(policy_records)

    out_b_csv = os.path.join(output_dir, 'trackB_results.csv')
    out_pol_csv = os.path.join(output_dir, 'policy_results.csv')
    df_track_b.to_csv(out_b_csv, index=False)
    df_policy.to_csv(out_pol_csv, index=False)

    pvt_table = df_track_b.pivot_table(
        index='gamma',
        columns='est',
        values='err',
        aggfunc='mean'
    )[['Naive', 'Outcome regression', 'IPW', 'AIPW', 'AIPW (Oracle PS)', 'CATE RMSE']]

    summary_b_csv = os.path.join(output_dir, 'trackB_summary.csv')
    pvt_table.to_csv(summary_b_csv)

    # Diagnostics Table (AIPW SD, coverage, E-value, Oracle PS)
    aipw_sub = df_track_b[df_track_b['est'] == 'AIPW']
    orc_sub = df_track_b[df_track_b['est'] == 'AIPW (Oracle PS)']
    diag_rows = []
    for g in gammas:
        ag = aipw_sub[aipw_sub['gamma'] == g]
        og = orc_sub[orc_sub['gamma'] == g]
        diag_rows.append({
            'gamma': g,
            'aipw_err_mean': float(ag['err'].mean()),
            'aipw_err_std': float(ag['err'].std(ddof=1)),
            'aipw_cov_count': int(ag['ci_covered'].sum()),
            'n_reps': int(len(ag)),
            'mean_e_value': float(ag['e_value'].mean()),
            'oracle_ps_err_mean': float(og['err'].mean()),
            'oracle_ps_cov_count': int(og['ci_covered'].sum()),
        })
    df_diag = pd.DataFrame(diag_rows)
    diag_csv = os.path.join(output_dir, 'trackB_diagnostics.csv')
    df_diag.to_csv(diag_csv, index=False)

    pvt_policy = df_policy.groupby(['gamma', 'lambda_c']).agg({
        'random': 'mean',
        'rule_based': 'mean',
        'risk_only': 'mean',
        'effect_based': 'mean',
        'oracle': 'mean'
    }).reset_index()
    summary_pol_csv = os.path.join(output_dir, 'policy_summary.csv')
    pvt_policy.to_csv(summary_pol_csv, index=False)

    print(f"\n[+] Saved Track B detailed results to:    {out_b_csv}")
    print(f"[+] Saved Track B summary table to:       {summary_b_csv}")
    print(f"[+] Saved Track B diagnostics table to:   {diag_csv}")
    print(f"[+] Saved Policy detailed results to:     {out_pol_csv}")
    print(f"[+] Saved Policy summary table to:        {summary_pol_csv}\n")

    return df_track_b, pvt_table, df_policy, pvt_policy


def print_table_7_and_policy(df_summary_b: pd.DataFrame, df_policy_summary: pd.DataFrame):
    """Prints formatted Track B ATE error and policy allocation results."""
    print("=" * 94)
    print("  SYNTHETIC DEMONSTRATION, TRACK B (Section 4.8.3) - FIXED POTENTIAL OUTCOMES + ORACLE PS")
    print("  Mean error of estimated ATE (true value ~ 0.056; 6 replications per gamma)")
    print("  NOTICE: SIMULATION, NOT EVIDENCE")
    print("=" * 94)
    print(f"  {'gamma':<7} | {'Naive':<10} | {'Outcome Reg':<12} | {'IPW':<10} | {'AIPW':<10} | {'AIPW(OrcPS)':<12} | {'CATE RMSE':<10}")
    print("  " + "-" * 88)
    for gamma, row in df_summary_b.iterrows():
        print(f"  {gamma:<7.2f} | {row['Naive']:<+10.4f} | {row['Outcome regression']:<+12.4f} | {row['IPW']:<+10.4f} | {row['AIPW']:<+10.4f} | {row['AIPW (Oracle PS)']:<+12.4f} | {row['CATE RMSE']:<10.4f}")
    print("=" * 94)

    print("\n" + "=" * 84)
    print("  POLICY ALLOCATION COMPARISON (Gain over no action in percentage points, top 30%)")
    print("  NOTICE: SIMULATION, NOT EVIDENCE")
    print("=" * 84)
    pol_agg = df_policy_summary.groupby('lambda_c')[['random', 'rule_based', 'risk_only', 'effect_based', 'oracle']].mean() * 100.0
    print(pol_agg.round(2))
    print("=" * 84 + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Track B Causal Inference & Policy Suite")
    parser.add_argument('--data_path', type=str, default='data/synthetic/full_synthetic_dataset.csv')
    parser.add_argument('--students_path', type=str, default='data/synthetic/students_synthetic.csv')
    parser.add_argument('--output_dir', type=str, default='results/synthetic')
    args = parser.parse_args()

    df_b, summ_b, df_pol, summ_pol = run_track_b(
        data_path=args.data_path,
        students_path=args.students_path,
        output_dir=args.output_dir
    )
    print_table_7_and_policy(summ_b, summ_pol)
