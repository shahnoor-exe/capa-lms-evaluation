"""
track_a.py
Track A: Predictive Representation Suite under Scarce Labels
Implements Section 4.3, Section 4.4, and Section 4.8.2 of the CAPA Proposal Manuscript.

CRITICAL NOTICE:
SIMULATION, NOT EVIDENCE.
Results show predictive behavior under synthetic generative assumptions only.
Seeds evaluate initialization and subsampling variance across a fixed test set of 1,800 students,
and must not be interpreted as independent student population samples.
"""

import os
import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve, auc, roc_auc_score, brier_score_loss, f1_score


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Computes Expected Calibration Error (ECE) across n_bins."""
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        mask = (y_prob >= bin_lower) & (y_prob < bin_upper) if i < n_bins - 1 else (y_prob >= bin_lower) & (y_prob <= bin_upper)
        bin_count = np.sum(mask)
        if bin_count > 0:
            bin_acc = np.mean(y_true[mask])
            bin_conf = np.mean(y_prob[mask])
            ece += (bin_count / n) * np.abs(bin_acc - bin_conf)
    return float(ece)


def compute_recall_at_precision(y_true: np.ndarray, y_prob: np.ndarray, target_precision: float = 0.70) -> float:
    """Computes maximum recall achieved at or above target_precision. Returns 0.0 if not reached."""
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    # Exclude boundary point at rec=0, prec=1
    valid_rec = rec[:-1][prec[:-1] >= target_precision]
    if len(valid_rec) > 0:
        return float(np.max(valid_rec))
    return 0.0


def extract_features(df_subset: pd.DataFrame, week: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Extracts tabular features and sequence clickstreams available up to the given decision week.
    No future leakage (data beyond week is strictly excluded).
    """
    # Static covariates
    static_feats = df_subset[['prior_attainment', 'previous_attempts', 'disability']].values
    
    # Weekly temporal features up to decision week
    click_cols = [f'clicks_w{w}' for w in range(1, week + 1)]
    late_cols = [f'late_w{w}' for w in range(1, week + 1)]
    missing_cols = [f'missing_w{w}' for w in range(1, week + 1)]
    
    clicks = df_subset[click_cols].values
    late = df_subset[late_cols].values
    missing = df_subset[missing_cols].values
    
    # Summary statistical aggregations
    cum_clicks = np.sum(clicks, axis=1, keepdims=True)
    mean_clicks = np.mean(clicks, axis=1, keepdims=True)
    std_clicks = np.std(clicks, axis=1, keepdims=True)
    
    if week > 1:
        trend = (clicks[:, -1:] - clicks[:, :1]) / (week - 1)
    else:
        trend = np.zeros((len(df_subset), 1))
        
    sum_late = np.sum(late, axis=1, keepdims=True)
    sum_missing = np.sum(missing, axis=1, keepdims=True)
    
    tabular = np.hstack([
        static_feats, clicks, late, cum_clicks, mean_clicks, std_clicks, trend, sum_late, sum_missing
    ])
    sequence = np.hstack([clicks, late])
    return tabular, sequence


def run_track_a(
    data_path: str = 'data/synthetic/full_synthetic_dataset.csv',
    output_dir: str = 'results/synthetic',
    seeds: list[int] = None,
    weeks: list[int] = None,
    budgets: list[float] = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Executes Track A benchmark across decision weeks, label budgets, and random seeds.
    """
    if seeds is None:
        seeds = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
    if weeks is None:
        weeks = [2, 4, 6, 8]
    if budgets is None:
        budgets = [0.05, 0.20, 1.00]

    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(data_path)

    train_df = df[df['split'] == 'train'].reset_index(drop=True)
    test_df = df[df['split'] == 'test'].reset_index(drop=True)
    n_train = len(train_df)
    n_test = len(test_df)

    y_train = train_df['adverse_outcome'].values
    y_test = test_df['adverse_outcome'].values

    print(f"[*] Running Track A Benchmark (10 Seeds, {n_train} Train / {n_test} Test)")
    print(f"[*] Decision Weeks: {weeks} | Budgets: {[f'{int(b*100)}%' for b in budgets]}")
    print("[*] NOTICE: SIMULATION, NOT EVIDENCE (Seeds evaluate initialization/subsampling variation)\n")

    results_list = []

    for week in weeks:
        print(f"--> Processing Decision Week {week}...")
        X_tr_tab, X_tr_seq = extract_features(train_df, week)
        X_te_tab, X_te_seq = extract_features(test_df, week)

        # Preprocessing: Fit scalers STRICTLY on training set
        scaler_tab = StandardScaler()
        X_tr_tab_s = scaler_tab.fit_transform(X_tr_tab)
        X_te_tab_s = scaler_tab.transform(X_te_tab)

        scaler_seq = StandardScaler()
        X_tr_seq_s = scaler_seq.fit_transform(X_tr_seq)
        X_te_seq_s = scaler_seq.transform(X_te_seq)

        # Unsupervised SSL Pre-training on ALL 4,200 training sequences (no outcome labels)
        pca_dim = min(4, X_tr_seq_s.shape[1])
        pca = PCA(n_components=pca_dim, random_state=42)
        pca_tr = pca.fit_transform(X_tr_seq_s)
        pca_te = pca.transform(X_te_seq_s)

        # SSL proxy regressor: next-step activity predictor
        if X_tr_seq_s.shape[1] > 1:
            ssl_reg = MLPRegressor(hidden_layer_sizes=(32,), max_iter=120, random_state=42)
            ssl_reg.fit(X_tr_seq_s[:, :-1], X_tr_seq_s[:, 1:])
            ssl_tr_h = ssl_reg.predict(X_tr_seq_s[:, :-1])
            ssl_te_h = ssl_reg.predict(X_te_seq_s[:, :-1])
        else:
            ssl_tr_h = np.zeros((n_train, 1))
            ssl_te_h = np.zeros((n_test, 1))

        # Composite SSL Representation: static baseline + PCA sequence summary + SSL next-step features
        z_tr = np.hstack([X_tr_tab_s[:, :3], pca_tr, ssl_tr_h])
        z_te = np.hstack([X_te_tab_s[:, :3], pca_te, ssl_te_h])

        for budget in budgets:
            n_budget = int(n_train * budget)

            for seed in seeds:
                rng = np.random.RandomState(seed)
                if budget < 1.0:
                    sub_idx = rng.choice(n_train, size=n_budget, replace=False)
                else:
                    sub_idx = np.arange(n_train)

                sub_y_tr = y_train[sub_idx]

                # Model 1: Logistic Regression (LR)
                clf_lr = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
                clf_lr.fit(X_tr_tab_s[sub_idx], sub_y_tr)
                p_lr = clf_lr.predict_proba(X_te_tab_s)[:, 1]

                # Model 2: Random Forest (RF)
                clf_rf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=seed, n_jobs=-1)
                clf_rf.fit(X_tr_tab[sub_idx], sub_y_tr)
                p_rf = clf_rf.predict_proba(X_te_tab)[:, 1]

                # Model 3: Frozen SSL Encoder + Logistic Head
                clf_ssl = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
                clf_ssl.fit(z_tr[sub_idx], sub_y_tr)
                p_ssl = clf_ssl.predict_proba(z_te)[:, 1]

                # Model 4: Fine-tuned Encoder (MLP adapted from representation)
                clf_ft = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=150, random_state=seed, warm_start=True)
                clf_ft.fit(z_tr[sub_idx], sub_y_tr)
                p_ft = clf_ft.predict_proba(z_te)[:, 1]

                # Model 5: Supervised Encoder (same architecture trained strictly from scratch)
                clf_sup = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=150, random_state=seed)
                clf_sup.fit(X_tr_tab_s[sub_idx], sub_y_tr)
                p_sup = clf_sup.predict_proba(X_te_tab_s)[:, 1]

                eval_models = [
                    ('LR', p_lr),
                    ('RF', p_rf),
                    ('SSL-proxy+LR (frozen)', p_ssl),
                    ('SSL-proxy (fine-tuned)', p_ft),
                    ('Supervised Encoder', p_sup)
                ]

                for mod_name, p_pred in eval_models:
                    prec, rec, _ = precision_recall_curve(y_test, p_pred)
                    auprc = auc(rec, prec)
                    auc_roc = roc_auc_score(y_test, p_pred)
                    rec_p70 = compute_recall_at_precision(y_test, p_pred, target_precision=0.70)
                    brier = brier_score_loss(y_test, p_pred)
                    ece = compute_ece(y_test, p_pred, n_bins=10)
                    f1 = f1_score(y_test, (p_pred >= 0.5).astype(int), zero_division=0)

                    results_list.append({
                        'week': week,
                        'budget': budget,
                        'seed': seed,
                        'model': mod_name,
                        'auprc': auprc,
                        'auc_roc': auc_roc,
                        'recall_at_p70': rec_p70,
                        'brier_score': brier,
                        'ece': ece,
                        'weekly_f1': f1
                    })

    df_results = pd.DataFrame(results_list)
    out_csv = os.path.join(output_dir, 'trackA_results.csv')
    df_results.to_csv(out_csv, index=False)

    # Compute summary aggregates (mean and std across seeds)
    summary_df = df_results.groupby(['week', 'budget', 'model']).agg({
        'auprc': ['mean', 'std'],
        'recall_at_p70': ['mean', 'std'],
        'brier_score': ['mean', 'std'],
        'ece': ['mean', 'std'],
        'weekly_f1': ['mean', 'std'],
        'auc_roc': ['mean', 'std']
    }).reset_index()

    # Flatten multi-index columns
    summary_df.columns = [
        f"{c[0]}_{c[1]}" if c[1] else c[0] for c in summary_df.columns
    ]
    summary_csv = os.path.join(output_dir, 'trackA_summary.csv')
    summary_df.to_csv(summary_csv, index=False)

    print(f"\n[+] Successfully saved Track A detailed results to: {out_csv}")
    print(f"[+] Successfully saved Track A summary table to:    {summary_csv}\n")

    return df_results, summary_df


def print_table_6_format(df_results: pd.DataFrame, week: int = 4):
    """Prints Table 6 exactly matching Section 4.8.2 format."""
    w4 = df_results[df_results['week'] == week]
    pvt_auprc = w4.pivot_table(index='model', columns='budget', values='auprc', aggfunc='mean')
    pvt_rec05 = w4[w4['budget'] == 0.05].groupby('model')['recall_at_p70'].mean()

    print("=" * 80)
    print(f"  TABLE 6: SYNTHETIC DEMONSTRATION, TRACK A, DECISION WEEK {week}")
    print("  (Mean of 10 seeds; test set of 1,800 students)")
    print("  NOTICE: SIMULATION, NOT EVIDENCE")
    print("=" * 80)
    print(f"  {'Model':<26} | {'AUPRC (5%)':<12} | {'AUPRC (20%)':<12} | {'AUPRC (100%)':<12} | {'Recall@P>=0.70 (5%)':<18}")
    print("  " + "-" * 76)
    for model in pvt_auprc.index:
        a05 = pvt_auprc.loc[model, 0.05]
        a20 = pvt_auprc.loc[model, 0.20]
        a100 = pvt_auprc.loc[model, 1.00]
        r05 = pvt_rec05.get(model, 0.0)
        print(f"  {model:<26} | {a05:<12.4f} | {a20:<12.4f} | {a100:<12.4f} | {r05:<18.4f}")
    print("=" * 80 + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Track A Benchmark Pipeline")
    parser.add_argument('--data_path', type=str, default='data/synthetic/full_synthetic_dataset.csv')
    parser.add_argument('--output_dir', type=str, default='results/synthetic')
    args = parser.parse_args()

    df_res, df_sum = run_track_a(data_path=args.data_path, output_dir=args.output_dir)
    print_table_6_format(df_res, week=4)
