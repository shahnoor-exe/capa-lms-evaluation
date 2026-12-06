"""
generate_data.py
Synthetic LMS Dataset Generator for CAPA Framework Evaluation
Implements Section 4.2 & Section 4.8 of the CAPA Proposal Manuscript.

CRITICAL NOTICE:
THIS DATASET IS A SIMULATION, NOT EVIDENCE.
Generated data show behaviour under known generative assumptions only.
They do not validate real educational effectiveness or human student behavior.
"""

import os
import argparse
import numpy as np
import pandas as pd
from scipy.special import expit


def generate_synthetic_cohort(
    n_students: int = 6000,
    n_weeks: int = 8,
    seed: int = 42,
    logging_gap_rate: float = 0.08,
    train_ratio: float = 0.70
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Generates a synthetic LMS cohort of n_students across n_weeks.
    
    Generative Mechanics:
    - Covariates: prior_attainment, previous_attempts, age_band
    - Latents: theta_i (latent engagement) ~ N(0, 1), U_i (unmeasured confounder) ~ N(0, 1)
    - Dynamics: AR(1) weekly drift delta_{i,t}
    - Clicks: Poisson distributed click volume driven by theta and delta, with 8% random logging gap
    - Late flags: Bernoulli probability driven negatively by engagement and drift
    - Binary outcome Y: Course pass/distinction (Y=1) vs adverse fail/withdrawn (Y=0, R=1-Y)
      Calibrated to ~46.7% test adverse outcome rate matching Section 4.8.1.
    """
    rng = np.random.default_rng(seed)

    # 1. Latent Variables
    theta = rng.normal(0.0, 1.0, size=n_students)
    U = rng.normal(0.0, 1.0, size=n_students)

    # 2. Static Covariates
    # Prior attainment (scale 0-100, correlated with theta)
    prior_attainment = np.clip(rng.normal(58.0 + 5.0 * theta, 12.0), 0.0, 100.0)
    
    # Previous course attempts (count 0..4)
    prob_extra_attempts = 0.25 + 0.10 * (theta < -0.5)
    prev_attempts = np.clip(rng.poisson(prob_extra_attempts), 0, 4)
    
    # Age band: 0: '<35' (70%), 1: '35-55' (25%), 2: '55<=' (5%)
    age_bands = rng.choice(['0-35', '35-55', '55<='], size=n_students, p=[0.70, 0.25, 0.05])
    
    # Disability status (approx 9% like OULAD)
    disability = rng.binomial(1, 0.09, size=n_students)

    # 3. Weekly Dynamic Trajectories
    drift = np.zeros((n_students, n_weeks))
    for t in range(n_weeks):
        if t == 0:
            drift[:, t] = rng.normal(0.0, 0.20, size=n_students)
        else:
            drift[:, t] = 0.70 * drift[:, t - 1] + rng.normal(0.0, 0.10, size=n_students)

    # Long-form records for weekly clicks & submissions
    weekly_records = []
    
    # Matrices to store wide format features
    click_matrix_observed = np.zeros((n_students, n_weeks))
    click_matrix_raw = np.zeros((n_students, n_weeks))
    missing_matrix = np.zeros((n_students, n_weeks), dtype=int)
    late_matrix = np.zeros((n_students, n_weeks), dtype=int)

    for t in range(n_weeks):
        week_num = t + 1
        
        # Log-Poisson intensity driven by engagement, drift, prior attainment, and previous attempts
        log_lambda = (
            3.20 
            + 0.75 * theta 
            + 0.50 * drift[:, t] 
            + 0.01 * (prior_attainment - 55.0) 
            - 0.20 * prev_attempts
        )
        # Prevent extreme lambda values
        lambda_t = np.clip(np.exp(log_lambda), 1.0, 500.0)
        raw_clicks = rng.poisson(lambda_t)
        
        # 8% random logging gap (missingness)
        is_missing = rng.binomial(1, logging_gap_rate, size=n_students)
        
        # When logging fails, observed clicks are 0 (or NaN in raw event logs)
        observed_clicks = np.where(is_missing == 1, 0, raw_clicks)
        
        # Late submission probability: higher for low engagement, negative drift, or previous attempts
        logit_late = 0.35 - 0.85 * theta - 0.45 * drift[:, t] + 0.15 * prev_attempts
        late_sub = rng.binomial(1, expit(logit_late))

        click_matrix_raw[:, t] = raw_clicks
        click_matrix_observed[:, t] = observed_clicks
        missing_matrix[:, t] = is_missing
        late_matrix[:, t] = late_sub

        for i in range(n_students):
            weekly_records.append({
                'student_id': i + 1,
                'week': week_num,
                'clicks_observed': observed_clicks[i],
                'clicks_raw': raw_clicks[i],
                'is_missing_log': is_missing[i],
                'late_submission': late_sub[i],
                'drift': drift[i, t]
            })

    df_weekly = pd.DataFrame(weekly_records)

    # 4. Final Binary Outcome Y and Adverse Indicator R = 1 - Y
    # Section 4.8.1: "depends on engagement, prior attainment, drift, previous attempts and a hidden factor U,
    # and 46.7% of test students have an adverse outcome."
    logit_y = (
        0.0970 
        + 1.15 * theta 
        + 0.03 * (prior_attainment - 55.0) 
        + 0.50 * drift[:, -1] 
        - 0.35 * prev_attempts 
        + 0.75 * U
    )
    prob_y = expit(logit_y)
    
    # Baseline outcome without intervention: Y(0)
    Y_0 = rng.binomial(1, prob_y)
    R_0 = 1 - Y_0

    # 5. Potential Outcomes and Known Heterogeneous Treatment Uplift tau(Z_i)
    # Designed for Track B: Decoupling risk from treatment effect to test H3 fairly
    # Moderate-risk students receive higher uplift than extreme cases (mean tau = 0.0560)
    tau_z = 0.0844 * np.exp(-((theta - 0.0) ** 2) / (2 * (0.85 ** 2))) + 0.015 * (drift[:, -1] < -0.2)
    tau_z = np.clip(tau_z, 0.0, 0.25)
    
    prob_y1 = np.clip(prob_y + tau_z, 0.0, 1.0)
    Y_1 = rng.binomial(1, prob_y1)

    # Student-disjoint Train/Test Split (70% train / 30% test)
    n_train = int(n_students * train_ratio)
    split_labels = ['train'] * n_train + ['test'] * (n_students - n_train)

    # 6. Assemble Student Static Table
    df_students = pd.DataFrame({
        'student_id': np.arange(1, n_students + 1),
        'split': split_labels,
        'prior_attainment': np.round(prior_attainment, 2),
        'previous_attempts': prev_attempts,
        'age_band': age_bands,
        'disability': disability,
        'latent_engagement_theta': np.round(theta, 4),
        'hidden_confounder_U': np.round(U, 4),
        'prob_success_y0': np.round(prob_y, 4),
        'true_cate': np.round(tau_z, 4),
        'outcome_Y0': Y_0,
        'adverse_outcome_R0': R_0,
        'outcome_Y1': Y_1,
        'adverse_outcome_R1': 1 - Y_1
    })

    # 7. Assemble Wide Merged Dataset for ML & Causal Processing
    wide_dict = {
        'student_id': df_students['student_id'],
        'split': df_students['split'],
        'prior_attainment': df_students['prior_attainment'],
        'previous_attempts': df_students['previous_attempts'],
        'age_band': df_students['age_band'],
        'disability': df_students['disability'],
        'latent_engagement_theta': df_students['latent_engagement_theta'],
        'hidden_confounder_U': df_students['hidden_confounder_U'],
        'true_cate': df_students['true_cate'],
        'outcome_Y': df_students['outcome_Y0'],
        'adverse_outcome': df_students['adverse_outcome_R0']
    }
    
    for t in range(n_weeks):
        w = t + 1
        wide_dict[f'clicks_w{w}'] = click_matrix_observed[:, t]
        wide_dict[f'missing_w{w}'] = missing_matrix[:, t]
        wide_dict[f'late_w{w}'] = late_matrix[:, t]
        wide_dict[f'cum_clicks_w{w}'] = np.sum(click_matrix_observed[:, :t+1], axis=1)

    df_full = pd.DataFrame(wide_dict)

    # 8. Summary Table (Dataset Table replacing OULAD table until real run)
    test_mask = df_students['split'] == 'test'
    train_mask = df_students['split'] == 'train'
    
    total_clicks = int(np.sum(click_matrix_observed))
    total_missing_events = int(np.sum(missing_matrix))
    total_events = n_students * n_weeks
    actual_missing_rate = total_missing_events / total_events

    summary_rows = [
        {'Metric': 'Data Source / Status', 'Value': 'Synthetic Generator ("Simulation, not evidence")'},
        {'Metric': 'Total Students (N)', 'Value': f'{n_students:,}'},
        {'Metric': 'Training Students (70%)', 'Value': f'{n_train:,}'},
        {'Metric': 'Test Students (30%)', 'Value': f'{n_students - n_train:,}'},
        {'Metric': 'Observation Period (Weeks)', 'Value': str(n_weeks)},
        {'Metric': 'Total LMS Click Events', 'Value': f'{total_clicks:,}'},
        {'Metric': 'Mean Clicks per Student per Week', 'Value': f'{total_clicks / total_events:.2f}'},
        {'Metric': 'LMS Logging Gap Rate (Missingness)', 'Value': f'{actual_missing_rate * 100:.2f}%'},
        {'Metric': 'Full Cohort Adverse Outcome Rate', 'Value': f'{np.mean(df_students["adverse_outcome_R0"]) * 100:.2f}%'},
        {'Metric': 'Training Set Adverse Outcome Rate', 'Value': f'{np.mean(df_students.loc[train_mask, "adverse_outcome_R0"]) * 100:.2f}%'},
        {'Metric': 'Test Set Adverse Outcome Rate', 'Value': f'{np.mean(df_students.loc[test_mask, "adverse_outcome_R0"]) * 100:.2f}%'},
        {'Metric': 'True Average Treatment Effect (ATE)', 'Value': f'{np.mean(tau_z):.4f}'},
        {'Metric': 'Random Seed', 'Value': str(seed)}
    ]
    df_summary = pd.DataFrame(summary_rows)

    return df_students, df_weekly, df_full, df_summary


def save_and_report_synthetic_data(
    output_dir: str = 'data/synthetic',
    results_dir: str = 'results/synthetic',
    seed: int = 42
):
    """Generates synthetic dataset, saves CSVs, and prints formatted summary table."""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    df_students, df_weekly, df_full, df_summary = generate_synthetic_cohort(seed=seed)

    # Save CSV files
    students_path = os.path.join(output_dir, 'students_synthetic.csv')
    weekly_path = os.path.join(output_dir, 'weekly_clicks_synthetic.csv')
    full_path = os.path.join(output_dir, 'full_synthetic_dataset.csv')
    summary_path = os.path.join(results_dir, 'dataset_summary.csv')

    df_students.to_csv(students_path, index=False)
    df_weekly.to_csv(weekly_path, index=False)
    df_full.to_csv(full_path, index=False)
    df_summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 78)
    print("  SYNTHETIC LMS GENERATOR SUMMARY TABLE (Section 4.1 / 4.8)")
    print("  NOTICE: SIMULATION, NOT EVIDENCE")
    print("=" * 78)
    for _, row in df_summary.iterrows():
        print(f"  {row['Metric']:<45} : {row['Value']}")
    print("=" * 78)
    print(f"  [+] Saved student covariates:    {students_path}")
    print(f"  [+] Saved weekly clickstream:     {weekly_path}")
    print(f"  [+] Saved merged modeling dataset:{full_path}")
    print(f"  [+] Saved summary metrics table:  {summary_path}")
    print("=" * 78 + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Synthetic LMS Data Generator for CAPA Proposal")
    parser.add_argument('--seed', type=int, default=42, help="Random seed for generation")
    parser.add_argument('--output_dir', type=str, default='data/synthetic', help="Directory to save synthetic CSVs")
    parser.add_argument('--results_dir', type=str, default='results/synthetic', help="Directory to save summary tables")
    args = parser.parse_args()

    save_and_report_synthetic_data(output_dir=args.output_dir, results_dir=args.results_dir, seed=args.seed)
