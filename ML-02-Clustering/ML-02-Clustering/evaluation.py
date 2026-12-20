# evaluation.py
# Step 4: Evaluate clustering result
#   Internal metrics (no label needed):
#       - Silhouette score       (higher is better, -1 to 1)
#       - Davies-Bouldin index   (lower is better)
#       - Calinski-Harabasz      (higher is better)
#   External metrics (compare with the true label):
#       - Adjusted Rand Index (ARI)
#       - Normalized Mutual Information (NMI)
#       - Purity
# Input : results/<name>_features.csv, results/<name>_cluster_result.csv
# Output: results/evaluation.csv
#         results/crosstab_mitbih_k5.csv, crosstab_mitbih_k2.csv, crosstab_ptbdb_k2.csv

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score,
                             normalized_mutual_info_score)

OUT_DIR = "results"


def purity_score(true_label, cluster):
    # for each cluster take the most common true label, then count correct
    table = pd.crosstab(cluster, true_label)
    return table.max(axis=1).sum() / table.values.sum()


def evaluate(X, true_label, cluster, name):
    # baseline purity = always guess the biggest class (what a "do nothing" model gets)
    baseline = true_label.value_counts().max() / len(true_label)
    return {
        "model": name,
        "n_clusters": len(set(cluster)),
        "silhouette": silhouette_score(X, cluster),
        "davies_bouldin": davies_bouldin_score(X, cluster),
        "calinski_harabasz": calinski_harabasz_score(X, cluster),
        "ARI": adjusted_rand_score(true_label, cluster),
        "NMI": normalized_mutual_info_score(true_label, cluster),
        "purity": purity_score(true_label, cluster),
        "baseline_purity": baseline,
    }


def get_X(name):
    features = pd.read_csv(os.path.join(OUT_DIR, name + "_features.csv"))
    feature_cols = [c for c in features.columns if c not in ["id", "label"]]
    return StandardScaler().fit_transform(features[feature_cols])


if __name__ == "__main__":
    scores = []

    # ---------- MIT-BIH ----------
    X = get_X("mitbih")
    res = pd.read_csv(os.path.join(OUT_DIR, "mitbih_cluster_result.csv"))
    label_5 = res["label"]                                              # N, S, V, F, Q
    label_2 = res["label"].apply(lambda x: "normal" if x == "N" else "abnormal")
    scores.append(evaluate(X, label_5, res["cluster_k5"], "MIT-BIH k=5 vs N/S/V/F/Q"))
    scores.append(evaluate(X, label_2, res["cluster_k2"], "MIT-BIH k=2 vs normal/abnormal"))
    ct5 = pd.crosstab(label_5, res["cluster_k5"])
    ct2 = pd.crosstab(label_2, res["cluster_k2"])
    ct5.to_csv(os.path.join(OUT_DIR, "crosstab_mitbih_k5.csv"))
    ct2.to_csv(os.path.join(OUT_DIR, "crosstab_mitbih_k2.csv"))

    # ---------- PTB ----------
    X = get_X("ptbdb")
    res = pd.read_csv(os.path.join(OUT_DIR, "ptbdb_cluster_result.csv"))
    scores.append(evaluate(X, res["label"], res["cluster_k2"], "PTB k=2 vs normal/abnormal"))
    ct_ptb = pd.crosstab(res["label"], res["cluster_k2"])
    ct_ptb.to_csv(os.path.join(OUT_DIR, "crosstab_ptbdb_k2.csv"))

    scores = pd.DataFrame(scores).round(4)
    scores.to_csv(os.path.join(OUT_DIR, "evaluation.csv"), index=False)

    print("=== Evaluation ===")
    print(scores.to_string(index=False))
    print("\n=== MIT-BIH: true label vs Cluster (k=5) ===")
    print(ct5)
    print("\n=== MIT-BIH: normal/abnormal vs Cluster (k=2) ===")
    print(ct2)
    print("\n=== PTB: true label vs Cluster (k=2) ===")
    print(ct_ptb)
    print("\nSaved -> results/evaluation.csv, results/crosstab_*.csv")
