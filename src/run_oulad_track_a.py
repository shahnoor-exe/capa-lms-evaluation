"""
run_oulad_track_a.py
Runs Track A Predictive Benchmark on the Official Empirical OULAD Dataset.
Implements Prompt 6 & Section 4.1 / 4.3 of the CAPA Proposal.

Dataset: Open University Learning Analytics Dataset (CC-BY 4.0)
Partition: Student-Disjoint 70/30 Split after C21 day-28 unregistration filter (19,312 Train / 8,241 Test)
"""

import os
import sys
sys.path.insert(0, os.path.abspath('.'))
import pandas as pd
from src.track_a import run_track_a, print_table_6_format

def main():
    data_path = 'data/oulad/processed/oulad_processed_trackA.csv'
    output_dir = 'results/oulad'
    seeds = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
    weeks = [2, 4, 6, 8]
    budgets = [0.05, 0.20, 1.00]

    print("=" * 80)
    print("  RUNNING EMPIRICAL OULAD TRACK A BENCHMARK")
    print("  Real Student Data (CC-BY 4.0)")
    print(f"  Dataset: {data_path}")
    print(f"  Output:  {output_dir}")
    print(f"  10 Seeds: {seeds}")
    print(f"  Decision Weeks: {weeks}")
    print("=" * 80 + "\n")

    df_res, df_sum = run_track_a(
        data_path=data_path,
        output_dir=output_dir,
        seeds=seeds,
        weeks=weeks,
        budgets=budgets
    )

    # Save dedicated copies with explicit oulad naming
    oulad_res_path = os.path.join(output_dir, 'oulad_trackA_results.csv')
    oulad_sum_path = os.path.join(output_dir, 'oulad_trackA_summary.csv')
    df_res.to_csv(oulad_res_path, index=False)
    df_sum.to_csv(oulad_sum_path, index=False)

    print("\n" + "=" * 80)
    print("  EMPIRICAL OULAD TRACK A PERFORMANCE AT WEEK 4")
    print("  (Mean of 10 seeds; student-disjoint test set of 8,241 enrolments / 7,455 students)")
    print("  STATUS: REAL STUDENT DATA (NOT SIMULATION)")
    print("=" * 80)
    print_table_6_format(df_res, week=4)

if __name__ == '__main__':
    main()
