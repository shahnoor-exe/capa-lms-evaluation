"""
oulad_loader.py
OULAD Dataset Loader, Cohort Profiler, and Track A Empirical Preprocessor
Implements Section 4.1 & Section 4.3 of the CAPA Proposal Manuscript.

Open University Learning Analytics Dataset (OULAD)
Licence: Creative Commons Attribution 4.0 International (CC-BY 4.0)
DOI: 10.1038/sdata.2017.171
"""

import os
import argparse
import numpy as np
import pandas as pd


def compute_oulad_dataset_table(
    raw_dir: str = 'data/oulad/raw',
    output_dir: str = 'results/oulad'
) -> pd.DataFrame:
    """
    Computes official OULAD dataset table as required by Section 4.1:
    - Unique students and enrolment records
    - Modules and presentations
    - Total click records and aggregate clicks
    - Outcome frequencies (Pass, Distinction, Fail, Withdrawn)
    - Extent of missing data across attributes
    """
    os.makedirs(output_dir, exist_ok=True)

    info_path = os.path.join(raw_dir, 'studentInfo.csv')
    courses_path = os.path.join(raw_dir, 'courses.csv')
    vle_path = os.path.join(raw_dir, 'studentVle.csv')
    reg_path = os.path.join(raw_dir, 'studentRegistration.csv')

    df_info = pd.read_csv(info_path, na_values=['?', ''])
    df_courses = pd.read_csv(courses_path, na_values=['?', ''])
    df_reg = pd.read_csv(reg_path, na_values=['?', ''])

    n_enrolments = len(df_info)
    n_unique_students = df_info['id_student'].nunique()
    modules = sorted(df_info['code_module'].unique())
    n_modules = len(modules)
    presentations = sorted(df_info['code_presentation'].unique())
    n_module_presentations = len(df_courses)

    # Outcome counts
    outcomes = df_info['final_result'].value_counts()
    n_pass = outcomes.get('Pass', 0)
    n_dist = outcomes.get('Distinction', 0)
    n_fail = outcomes.get('Fail', 0)
    n_withdrawn = outcomes.get('Withdrawn', 0)
    n_success = n_pass + n_dist
    n_adverse = n_fail + n_withdrawn

    # Missingness
    missing_imd = int(df_info['imd_band'].isna().sum())
    pct_missing_imd = (missing_imd / n_enrolments) * 100.0
    missing_reg = int(df_reg['date_registration'].isna().sum())
    pct_missing_reg = (missing_reg / len(df_reg)) * 100.0

    # Total click counts in studentVle.csv
    # Read sum_click chunked for efficiency
    total_click_records = 0
    total_clicks_sum = 0
    for chunk in pd.read_csv(vle_path, usecols=['sum_click'], chunksize=1000000):
        total_click_records += len(chunk)
        total_clicks_sum += chunk['sum_click'].sum()

    summary_rows = [
        {'Metric': 'Data Source & Licence', 'Value': 'Open University Learning Analytics Dataset (CC-BY 4.0)'},
        {'Metric': 'Total Enrolment Records', 'Value': f'{n_enrolments:,}'},
        {'Metric': 'Unique Student Identifiers', 'Value': f'{n_unique_students:,}'},
        {'Metric': 'Number of Modules', 'Value': f"{n_modules} ({', '.join(modules)})"},
        {'Metric': 'Number of Presentations', 'Value': f"{len(presentations)} ({', '.join(presentations)}; 22 module-presentations)"},
        {'Metric': 'Total VLE Click Records', 'Value': f'{total_click_records:,}'},
        {'Metric': 'Sum of All Clicks', 'Value': f'{total_clicks_sum:,}'},
        {'Metric': 'Pass Outcomes', 'Value': f'{n_pass:,} ({n_pass/n_enrolments*100:.2f}%)'},
        {'Metric': 'Distinction Outcomes', 'Value': f'{n_dist:,} ({n_dist/n_enrolments*100:.2f}%)'},
        {'Metric': 'Fail Outcomes (Adverse)', 'Value': f'{n_fail:,} ({n_fail/n_enrolments*100:.2f}%)'},
        {'Metric': 'Withdrawn Outcomes (Adverse)', 'Value': f'{n_withdrawn:,} ({n_withdrawn/n_enrolments*100:.2f}%)'},
        {'Metric': 'Total Successful Outcomes (Y = 1)', 'Value': f'{n_success:,} ({n_success/n_enrolments*100:.2f}%)'},
        {'Metric': 'Total Adverse Outcomes (R = 1)', 'Value': f'{n_adverse:,} ({n_adverse/n_enrolments*100:.2f}%)'},
        {'Metric': 'Missingness: IMD Band', 'Value': f'{missing_imd:,} ({pct_missing_imd:.2f}%)'},
        {'Metric': 'Missingness: Date Registration', 'Value': f'{missing_reg:,} ({pct_missing_reg:.2f}%)'}
    ]

    df_summary = pd.DataFrame(summary_rows)
    out_csv = os.path.join(output_dir, 'oulad_summary_table.csv')
    df_summary.to_csv(out_csv, index=False)

    print("\n" + "=" * 80)
    print("  EMPIRICAL OULAD DATASET SUMMARY TABLE (Section 4.1)")
    print("  Status: REAL STUDENT DATA (CC-BY 4.0)")
    print("=" * 80)
    for _, row in df_summary.iterrows():
        print(f"  {row['Metric']:<45} : {row['Value']}")
    print("=" * 80)
    print(f"  [+] Saved OULAD summary table to: {out_csv}\n")

    return df_summary


def preprocess_oulad_for_track_a(
    raw_dir: str = 'data/oulad/raw',
    processed_dir: str = 'data/oulad/processed',
    seed: int = 42,
    train_ratio: float = 0.70
) -> pd.DataFrame:
    """
    Preprocesses OULAD clickstream interactions into weekly windows (Weeks 1 to 8)
    with student-disjoint 70/30 training/test partitions.
    """
    os.makedirs(processed_dir, exist_ok=True)
    out_path = os.path.join(processed_dir, 'oulad_processed_trackA.csv')

    print("[*] Processing OULAD static features and clickstream interactions...")
    df_info = pd.read_csv(os.path.join(raw_dir, 'studentInfo.csv'), na_values=['?', ''])
    df_reg = pd.read_csv(os.path.join(raw_dir, 'studentRegistration.csv'), na_values=['?', ''])

    # C21 Fix: Remove enrolments with date_unregistration < 28 before splitting to prevent early-withdrawal leakage
    df_info = df_info.merge(
        df_reg[['code_module', 'code_presentation', 'id_student', 'date_unregistration']],
        on=['code_module', 'code_presentation', 'id_student'],
        how='left'
    )
    n_before_filter = len(df_info)
    mask_early_unreg = df_info['date_unregistration'].notna() & (df_info['date_unregistration'] < 28)
    n_removed_early = int(mask_early_unreg.sum())
    df_info = df_info[~mask_early_unreg].copy().reset_index(drop=True)
    print(f"[*] C21 Filter: Removed {n_removed_early} enrolments ({n_removed_early/n_before_filter*100:.2f}%) with date_unregistration < 28; {len(df_info)} remaining.")

    # Binary target: Pass / Distinction -> 0 (Not adverse), Fail / Withdrawn -> 1 (Adverse)
    df_info['adverse_outcome'] = df_info['final_result'].isin(['Fail', 'Withdrawn']).astype(int)
    df_info['outcome_Y'] = 1 - df_info['adverse_outcome']

    # Static encoding
    edu_map = {
        'No Formal quals': 0, 'Lower Than A Level': 1, 'A Level or Equivalent': 2,
        'HE Qualification': 3, 'Post Graduate Qualification': 4
    }
    df_info['edu_level'] = df_info['highest_education'].map(edu_map).fillna(1).astype(int)

    age_map = {'0-35': 0, '35-55': 1, '55<=': 2}
    df_info['age_code'] = df_info['age_band'].map(age_map).fillna(0).astype(int)

    df_info['is_disabled'] = (df_info['disability'] == 'Y').astype(int)

    # Process weekly clicks (Days 0 to 55 for Weeks 1 to 8)
    print("[*] Aggregating weekly click volume from studentVle.csv...")
    vle_path = os.path.join(raw_dir, 'studentVle.csv')

    # Assign weeks: week 1: [0..6], week 2: [7..13], ..., week 8: [49..55]
    # Filter only relevant weeks to optimize processing
    week_clicks = {w: {} for w in range(1, 9)}
    pre_course_clicks = {}

    for chunk in pd.read_csv(vle_path, usecols=['code_module', 'code_presentation', 'id_student', 'date', 'sum_click'], chunksize=1000000):
        # Pre-course clicks
        pre = chunk[chunk['date'] < 0]
        if len(pre) > 0:
            for k, clk in pre.groupby(['code_module', 'code_presentation', 'id_student'])['sum_click'].sum().items():
                pre_course_clicks[k] = pre_course_clicks.get(k, 0) + clk

        # Weeks 1 to 8 (day 0 to 55)
        w_chunk = chunk[(chunk['date'] >= 0) & (chunk['date'] <= 55)].copy()
        if len(w_chunk) > 0:
            w_chunk['week'] = (w_chunk['date'] // 7) + 1
            w_chunk = w_chunk[w_chunk['week'] <= 8]
            grouped = w_chunk.groupby(['week', 'code_module', 'code_presentation', 'id_student'])['sum_click'].sum()
            for (w, mod, pres, sid), clk in grouped.items():
                k = (mod, pres, sid)
                week_clicks[w][k] = week_clicks[w].get(k, 0) + clk

    print("[*] Merging weekly clicks into student records...")
    for w in range(1, 9):
        col_name = f'clicks_w{w}'
        w_dict = week_clicks[w]
        df_info[col_name] = [
            w_dict.get((m, p, s), 0)
            for m, p, s in zip(df_info['code_module'], df_info['code_presentation'], df_info['id_student'])
        ]
        df_info[f'missing_w{w}'] = (df_info[col_name] == 0).astype(int)
        df_info[f'late_w{w}'] = 0  # Late assessment flags (placeholder if not submitted)

    # Student-disjoint Train / Test Partition (70% train / 30% test across UNIQUE students)
    print("[*] Generating student-disjoint 70/30 split (no student in both sets)...")
    unique_students = df_info['id_student'].unique()
    rng = np.random.RandomState(seed)
    rng.shuffle(unique_students)

    n_train_students = int(len(unique_students) * train_ratio)
    train_students_set = set(unique_students[:n_train_students])

    df_info['split'] = df_info['id_student'].apply(lambda s: 'train' if s in train_students_set else 'test')

    # Rename prior attainment proxy and attempts
    df_info['prior_attainment'] = df_info['edu_level'] * 20.0 + 10.0
    df_info['previous_attempts'] = df_info['num_of_prev_attempts']
    df_info['disability'] = df_info['is_disabled']
    df_info['student_id'] = df_info['id_student']

    # Cumulative clicks
    for w in range(1, 9):
        cols = [f'clicks_w{i}' for i in range(1, w + 1)]
        df_info[f'cum_clicks_w{w}'] = df_info[cols].sum(axis=1)

    df_info.to_csv(out_path, index=False)
    print(f"[+] Saved processed OULAD Track A dataset to: {out_path} ({len(df_info)} rows)\n")
    return df_info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="OULAD Dataset Profiler & Preprocessor")
    parser.add_argument('--raw_dir', type=str, default='data/oulad/raw')
    parser.add_argument('--results_dir', type=str, default='results/oulad')
    parser.add_argument('--processed_dir', type=str, default='data/oulad/processed')
    args = parser.parse_args()

    compute_oulad_dataset_table(raw_dir=args.raw_dir, output_dir=args.results_dir)
    preprocess_oulad_for_track_a(raw_dir=args.raw_dir, processed_dir=args.processed_dir)
