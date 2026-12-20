# k_mean.py
# Step 3: K-Means clustering
#   3.1 Standardize features (mean = 0, std = 1)
#   3.2 Elbow method + silhouette for k = 2..10 to choose k
#   3.3 Train K-Means
#         MIT-BIH : k = 5 (5 beat types N,S,V,F,Q) and k = 2 (normal vs abnormal)
#         PTB     : k = 2 (normal vs abnormal)
#   3.4 Reduce to 2D with PCA (only for plotting)
# Input : results/mitbih_features.csv, results/ptbdb_features.csv
# Output: results/<name>_elbow_result.csv
#         results/<name>_cluster_result.csv
#         results/<name>_cluster_centers.csv   (MIT-BIH k=5 and PTB k=2)

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

OUT_DIR = "results"
RANDOM_STATE = 42


def load_features(name):
    df = pd.read_csv(os.path.join(OUT_DIR, name + "_features.csv"))
    feature_cols = [c for c in df.columns if c not in ["id", "label"]]
    return df, feature_cols


def run_elbow(X, k_min=2, k_max=10):
    result = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(X)
        sil = silhouette_score(X, labels)
        result.append([k, model.inertia_, sil])
        print("k =", k, " inertia =", round(model.inertia_, 2), " silhouette =", round(sil, 4))
    return pd.DataFrame(result, columns=["k", "inertia", "silhouette"])


def train(name, k_list):
    print("\n==========", name, "==========")
    df, feature_cols = load_features(name)
    print("Use", len(feature_cols), "features:", feature_cols)

    # standardize
    scaler = StandardScaler()
    X = scaler.fit_transform(df[feature_cols])

    # elbow method
    print("\n--- Elbow method ---")
    elbow = run_elbow(X)
    elbow.to_csv(os.path.join(OUT_DIR, name + "_elbow_result.csv"), index=False)

    # PCA 2D for plotting
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    print("PCA explained variance:", pca.explained_variance_ratio_.round(3))

    result = df[["id", "label"]].copy()
    for k in k_list:
        print("--- Train K-Means k =", k, "---")
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        result["cluster_k" + str(k)] = model.fit_predict(X)

        # save cluster centers (back to original scale) for the main k
        if k == k_list[0]:
            centers = scaler.inverse_transform(model.cluster_centers_)
            centers = pd.DataFrame(centers, columns=feature_cols)
            centers.insert(0, "cluster", range(k))
            centers.to_csv(os.path.join(OUT_DIR, name + "_cluster_centers.csv"), index=False)

    result["pc1"] = X_pca[:, 0]
    result["pc2"] = X_pca[:, 1]
    result.to_csv(os.path.join(OUT_DIR, name + "_cluster_result.csv"), index=False)

    main_col = "cluster_k" + str(k_list[0])
    print("\nCluster size (", main_col, "):")
    print(result[main_col].value_counts().sort_index())


if __name__ == "__main__":
    train("mitbih", [5, 2])
    train("ptbdb", [2])
    print("\nSaved -> results/*_elbow_result.csv, *_cluster_result.csv, *_cluster_centers.csv")
