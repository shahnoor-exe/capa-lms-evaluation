"""
bootstrap_oulad.py
Computes student-clustered paired bootstrap 95% confidence intervals (C30)
for OULAD Week 4 at 5% label budget (resampling unique test student_ids with replacement).

Implements Section 4.4 / Section 4.8.2 requirement:
- Treats unique test students (clusters) as the sampling unit, NOT seeds as independent samples.
- Evaluates paired differences (delta AUPRC & delta Recall@P>=0.70) across 2,000 bootstrap
  resamples over test student clusters, averaged across the 10 fixed-seed models.
"""

import os
import sys
sys.path.insert(0, os.path.abspath('.'))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve, auc
from src.track_a import extract_features


def eval_auprc_and_rec70(y_true: np.ndarray, y_prob: np.ndarray, target_precision: float = 0.70) -> tuple[float, float]:
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    val_auprc = float(auc(rec, prec))
    valid_rec = rec[:-1][prec[:-1] >= target_precision]
    val_rec = float(np.max(valid_rec)) if len(valid_rec) > 0 else 0.0
    return val_auprc, val_rec


def run_oulad_bootstrap(
    data_path: str = 'data/oulad/processed/oulad_processed_trackA.csv',
    output_csv: str = 'results/oulad/oulad_bootstrap_ci.csv',
    week: int = 4,
    budget: float = 0.05,
    seeds: list[int] = None,
    n_boot: int = 2000,
    boot_seed: int = 2026
):
    if seeds is None:
        seeds = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]

    df = pd.read_csv(data_path)
    train_df = df[df['split'] == 'train'].reset_index(drop=True)
    test_df = df[df['split'] == 'test'].reset_index(drop=True)
    y_train = train_df['adverse_outcome'].values
    y_test = test_df['adverse_outcome'].values
    test_sids = test_df['id_student'].values

    X_tr_tab, X_tr_seq = extract_features(train_df, week)
    X_te_tab, X_te_seq = extract_features(test_df, week)

    scaler_tab = StandardScaler()
    X_tr_tab_s = scaler_tab.fit_transform(X_tr_tab)
    X_te_tab_s = scaler_tab.transform(X_te_tab)

    scaler_seq = StandardScaler()
    X_tr_seq_s = scaler_seq.fit_transform(X_tr_seq)
    X_te_seq_s = scaler_seq.transform(X_te_seq)

    pca_dim = min(4, X_tr_seq_s.shape[1])
    pca = PCA(n_components=pca_dim, random_state=42)
    pca_tr = pca.fit_transform(X_tr_seq_s)
    pca_te = pca.transform(X_te_seq_s)

    ssl_reg = MLPRegressor(hidden_layer_sizes=(32,), max_iter=120, random_state=42)
    ssl_reg.fit(X_tr_seq_s[:, :-1], X_tr_seq_s[:, 1:])
    ssl_tr_h = ssl_reg.predict(X_tr_seq_s[:, :-1])
    ssl_te_h = ssl_reg.predict(X_te_seq_s[:, :-1])

    z_tr = np.hstack([X_tr_tab_s[:, :3], pca_tr, ssl_tr_h])
    z_te = np.hstack([X_te_tab_s[:, :3], pca_te, ssl_te_h])

    n_train = len(train_df)
    n_budget = int(n_train * budget)

    preds = {m: [] for m in ['LR', 'RF', 'Proxy_frozen', 'Proxy_ft', 'Supervised']}

    print(f"[*] Training 10-seed models (Week {week}, {int(budget*100)}% budget, N_test={len(test_df)}) for student-clustered bootstrap...")
    for seed in seeds:
        rng = np.random.RandomState(seed)
        sub_idx = rng.choice(n_train, size=n_budget, replace=False)
        sub_y = y_train[sub_idx]

        clf_lr = LogisticRegression(C=1.0, max_iter=500, random_state=seed).fit(X_tr_tab_s[sub_idx], sub_y)
        preds['LR'].append(clf_lr.predict_proba(X_te_tab_s)[:, 1])

        clf_rf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=seed, n_jobs=-1).fit(X_tr_tab[sub_idx], sub_y)
        preds['RF'].append(clf_rf.predict_proba(X_te_tab)[:, 1])

        clf_pf = LogisticRegression(C=1.0, max_iter=500, random_state=seed).fit(z_tr[sub_idx], sub_y)
        preds['Proxy_frozen'].append(clf_pf.predict_proba(z_te)[:, 1])

        clf_ft = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=150, random_state=seed, warm_start=True).fit(z_tr[sub_idx], sub_y)
        preds['Proxy_ft'].append(clf_ft.predict_proba(z_te)[:, 1])

        clf_sup = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=150, random_state=seed).fit(X_tr_tab_s[sub_idx], sub_y)
        preds['Supervised'].append(clf_sup.predict_proba(X_te_tab_s)[:, 1])

    # Pre-index row indices per unique student cluster
    sid_series = pd.Series(np.arange(len(test_df))).groupby(test_sids).apply(lambda s: s.values)
    cluster_indices = list(sid_series.values)
    n_clusters = len(cluster_indices)
    print(f"[*] Running {n_boot} paired bootstrap resamples across {n_clusters} unique test student clusters...")

    rng_b = np.random.RandomState(boot_seed)
    comparisons = [
        ('LR', 'Proxy_frozen', 'LR vs Proxy encoder (frozen)'),
        ('RF', 'Proxy_frozen', 'RF vs Proxy encoder (frozen)'),
        ('Supervised', 'Proxy_frozen', 'Supervised encoder vs Proxy encoder (frozen)'),
        ('LR', 'RF', 'LR vs RF'),
        ('LR', 'Supervised', 'LR vs Supervised encoder'),
    ]

    # Point estimates on full test set
    boot_diffs = {label: [] for _, _, label in comparisons}
    boot_rec_diffs = {label: [] for _, _, label in comparisons}

    for b in range(n_boot):
        if (b + 1) % 400 == 0:
            print(f"    Bootstrap resample {b + 1}/{n_boot}...", flush=True)
        chosen_clusters = rng_b.randint(0, n_clusters, size=n_clusters)
        idx_b = np.concatenate([cluster_indices[c] for c in chosen_clusters])
        yb = y_test[idx_b]

        scores = {}
        recs = {}
        for m in ['LR', 'RF', 'Proxy_frozen', 'Supervised']:
            m_auprcs = []
            m_recs = []
            for s in range(len(seeds)):
                a_v, r_v = eval_auprc_and_rec70(yb, preds[m][s][idx_b], 0.70)
                m_auprcs.append(a_v)
                m_recs.append(r_v)
            scores[m] = float(np.mean(m_auprcs))
            recs[m] = float(np.mean(m_recs))

        for m1, m2, label in comparisons:
            boot_diffs[label].append(scores[m1] - scores[m2])
            boot_rec_diffs[label].append(recs[m1] - recs[m2])

    rows = []
    print("\n" + "=" * 88)
    print("  OULAD PAIRED STUDENT-CLUSTERED BOOTSTRAP 95% CIs (Week 4, 5% Labels, B=2000)")
    print("=" * 88)
    for m1, m2, label in comparisons:
        diffs_a = [eval_auprc_and_rec70(y_test, preds[m1][s])[0] - eval_auprc_and_rec70(y_test, preds[m2][s])[0] for s in range(len(seeds))]
        diffs_r = [eval_auprc_and_rec70(y_test, preds[m1][s])[1] - eval_auprc_and_rec70(y_test, preds[m2][s])[1] for s in range(len(seeds))]
        pt_auprc = float(np.mean(diffs_a))
        ci_lo, ci_hi = np.percentile(boot_diffs[label], [2.5, 97.5])

        pt_rec = float(np.mean(diffs_r))
        r_lo, r_hi = np.percentile(boot_rec_diffs[label], [2.5, 97.5])

        rows.append({
            'comparison': label,
            'delta_auprc_mean': pt_auprc,
            'auprc_ci_95_low': float(ci_lo),
            'auprc_ci_95_high': float(ci_hi),
            'delta_recall_p70_mean': pt_rec,
            'recall_ci_95_low': float(r_lo),
            'recall_ci_95_high': float(r_hi),
            'n_clusters': n_clusters,
            'n_boot': n_boot
        })
        print(f"  {label:<45} | dAUPRC={pt_auprc:+.4f} [{ci_lo:+.4f}, {ci_hi:+.4f}] | dRec={pt_rec:+.4f} [{r_lo:+.4f}, {r_hi:+.4f}]")

    df_out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df_out.to_csv(output_csv, index=False)
    print("=" * 88)
    print(f"[+] Saved paired bootstrap CIs to: {output_csv}\n")
    return df_out


if __name__ == '__main__':
    run_oulad_bootstrap()
