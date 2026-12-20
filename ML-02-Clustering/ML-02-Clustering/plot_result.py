# plot_result.py
# Step 6: Read every .csv result and plot the figures
# Input : results/*.csv
# Output: figures/*.png

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "results"
FIG_DIR = "figures"
FS = 125

BEAT_ORDER = ["N", "S", "V", "F", "Q"]
BEAT_NAME = {
    "N": "N: Normal beat",
    "S": "S: Supraventricular ectopic",
    "V": "V: Ventricular ectopic",
    "F": "F: Fusion beat",
    "Q": "Q: Unknown / paced",
}
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name), dpi=150)
    plt.close()


def signal_cols(df):
    return [c for c in df.columns if c.startswith("x")]


def plot_raw_signal():
    # one example beat from each MIT-BIH class
    raw = pd.read_csv(os.path.join(OUT_DIR, "mitbih_raw.csv"))
    cols = signal_cols(raw)
    time = [i / FS for i in range(len(cols))]

    fig, axes = plt.subplots(5, 1, figsize=(10, 11), sharex=True)
    for i, lab in enumerate(BEAT_ORDER):
        row = raw[raw["label"] == lab].iloc[0]
        axes[i].plot(time, row[cols].values.astype(float), color=COLORS[i], linewidth=1.2)
        axes[i].set_title(BEAT_NAME[lab] + "  (" + row["id"] + ")", fontsize=10)
        axes[i].set_ylabel("Amplitude")
    axes[-1].set_xlabel("Time (s)")
    save("1_raw_signal.png")


def plot_feature_boxplot():
    feat = pd.read_csv(os.path.join(OUT_DIR, "mitbih_features.csv"))
    show = ["beat_length", "r_pos", "r_width", "line_length", "kurtosis", "rel_low"]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for i, col in enumerate(show):
        data = [feat[feat["label"] == lab][col] for lab in BEAT_ORDER]
        axes[i].boxplot(data, tick_labels=BEAT_ORDER)
        axes[i].set_title(col)
        axes[i].set_xlabel("Beat type")
    plt.suptitle("Feature distribution by beat type (MIT-BIH)")
    save("2_feature_boxplot.png")


def plot_elbow():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax1, name, title in zip(axes, ["mitbih", "ptbdb"], ["MIT-BIH", "PTB"]):
        elbow = pd.read_csv(os.path.join(OUT_DIR, name + "_elbow_result.csv"))
        ax1.plot(elbow["k"], elbow["inertia"], "o-", color="tab:blue")
        ax1.set_xlabel("Number of clusters (k)")
        ax1.set_ylabel("Inertia (WCSS)", color="tab:blue")
        ax2 = ax1.twinx()
        ax2.plot(elbow["k"], elbow["silhouette"], "s--", color="tab:red")
        ax2.set_ylabel("Silhouette score", color="tab:red")
        ax1.set_title(title)
    plt.suptitle("Elbow method and Silhouette score")
    save("3_elbow.png")


def plot_cluster_pca():
    res = pd.read_csv(os.path.join(OUT_DIR, "mitbih_cluster_result.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for i, lab in enumerate(BEAT_ORDER):
        sub = res[res["label"] == lab]
        axes[0].scatter(sub["pc1"], sub["pc2"], s=12, color=COLORS[i], label=BEAT_NAME[lab], alpha=0.7)
    axes[0].set_title("True label (N, S, V, F, Q)")
    for c in sorted(res["cluster_k5"].unique()):
        sub = res[res["cluster_k5"] == c]
        axes[1].scatter(sub["pc1"], sub["pc2"], s=12, color=COLORS[c], label="Cluster " + str(c), alpha=0.7)
    axes[1].set_title("K-Means result (k=5)")
    for ax in axes:
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=8)
    save("4_cluster_pca_k5.png")

    # k = 2
    fig, ax = plt.subplots(figsize=(8, 6))
    for c in sorted(res["cluster_k2"].unique()):
        sub = res[res["cluster_k2"] == c]
        ax.scatter(sub["pc1"], sub["pc2"], s=12, color=COLORS[c], label="Cluster " + str(c), alpha=0.7)
    normal = res[res["label"] == "N"]
    ax.scatter(normal["pc1"], normal["pc2"], s=36, facecolors="none",
               edgecolors="black", linewidths=0.6, label="True normal (N)")
    ax.set_title("K-Means result (k=2), MIT-BIH")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend()
    save("5_cluster_pca_k2.png")


def plot_crosstab(file_name, title, out_name, row_order=None):
    ct = pd.read_csv(os.path.join(OUT_DIR, file_name), index_col=0)
    if row_order is not None:
        ct = ct.loc[[r for r in row_order if r in ct.index]]

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(ct.values, cmap="Blues")
    ax.set_xticks(range(len(ct.columns)))
    ax.set_xticklabels(["Cluster " + str(c) for c in ct.columns])
    ax.set_yticks(range(len(ct.index)))
    ax.set_yticklabels(ct.index)
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.values[i, j]
            color = "white" if v > ct.values.max() / 2 else "black"
            ax.text(j, i, str(v), ha="center", va="center", color=color)
    ax.set_xlabel("K-Means cluster")
    ax.set_ylabel("True label")
    ax.set_title(title)
    plt.colorbar(im)
    save(out_name)


def plot_evaluation():
    ev = pd.read_csv(os.path.join(OUT_DIR, "evaluation.csv"))
    metrics = ["silhouette", "ARI", "NMI", "purity"]

    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.27
    x = range(len(metrics))
    for i in range(len(ev)):
        values = ev.loc[i, metrics].values.astype(float)
        pos = [p + i * width for p in x]
        bars = ax.bar(pos, values, width, label=ev.loc[i, "model"])
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, str(round(v, 2)), ha="center", fontsize=8)
    ax.set_xticks([p + width for p in x])
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Clustering evaluation")
    ax.legend(fontsize=8)
    save("8_evaluation.png")


def plot_tuning_scaler_k():
    best = pd.read_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"))
    metrics = ["silhouette", "ARI_5class", "purity_5class"]
    titles = ["Silhouette (no label)", "ARI vs N/S/V/F/Q", "Purity vs N/S/V/F/Q"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for i, m in enumerate(metrics):
        for j, scaler in enumerate(["standard", "minmax", "robust"]):
            sub = best[best["scaler"] == scaler]
            axes[i].plot(sub["k"], sub[m], "o-", color=COLORS[j], label=scaler)
        axes[i].set_title(titles[i])
        axes[i].set_xlabel("k")
        axes[i].set_xticks(sorted(best["k"].unique()))
        axes[i].legend()
    plt.suptitle("Tuning: effect of scaler and k (best setting of each)")
    save("9_tuning_scaler_k.png")


def plot_tuning_params():
    t = pd.read_csv(os.path.join(OUT_DIR, "tuning_result.csv"))
    t = t[(t["scaler"] == "standard") & (t["k"] == 5)]
    params = ["init", "n_init", "max_iter", "algorithm"]

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for i, p in enumerate(params):
        mean_score = t.groupby(p)[["inertia", "silhouette"]].mean()
        names = [str(v) for v in mean_score.index]

        axes[0, i].bar(names, mean_score["inertia"], color="tab:blue")
        axes[0, i].set_ylim(mean_score["inertia"].min() * 0.97, mean_score["inertia"].max() * 1.01)
        axes[0, i].set_title(p + " -> inertia (lower better)")

        axes[1, i].bar(names, mean_score["silhouette"], color="tab:red")
        axes[1, i].set_ylim(mean_score["silhouette"].min() * 0.97, mean_score["silhouette"].max() * 1.01)
        axes[1, i].set_title(p + " -> silhouette (higher better)")
    plt.suptitle("Tuning: average effect of each parameter (standard scaler, k=5)")
    save("10_tuning_params.png")


def plot_tuning_stability():
    st = pd.read_csv(os.path.join(OUT_DIR, "tuning_stability.csv"))
    groups = []
    names = []
    for init in ["k-means++", "random"]:
        for n_init in [1, 10, 20]:
            sub = st[(st["init"] == init) & (st["n_init"] == n_init)]
            groups.append(sub)
            names.append(init + "\nn_init=" + str(n_init))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].boxplot([g["inertia"] for g in groups], tick_labels=names)
    axes[0].set_title("Inertia over 10 random seeds (lower better)")
    axes[1].boxplot([g["ARI_5class"] for g in groups], tick_labels=names)
    axes[1].set_title("ARI vs N/S/V/F/Q over 10 random seeds")
    plt.suptitle("Tuning: stability of init and n_init (standard scaler, k=5)")
    save("11_tuning_stability.png")


def plot_input_type():
    it = pd.read_csv(os.path.join(OUT_DIR, "tuning_input_type.csv"))
    metrics = ["silhouette", "ARI_5class", "NMI_5class", "purity_5class"]
    names = ["silhouette", "ARI", "NMI", "purity"]

    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.27
    x = range(len(metrics))
    for i in range(len(it)):
        values = it.loc[i, metrics].values.astype(float)
        pos = [p + i * width for p in x]
        bars = ax.bar(pos, values, width, label=it.loc[i, "input"])
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, str(round(v, 2)), ha="center", fontsize=8)
    ax.set_xticks([p + width for p in x])
    ax.set_xticklabels(names)
    ax.set_ylim(0, 0.7)
    ax.set_title("Tuning: input type (K-Means k=5, MIT-BIH)")
    ax.legend(fontsize=8)
    save("13_input_type.png")


def plot_cluster_mean_beats():
    # average waveform of each K-Means cluster (k=5)
    raw = pd.read_csv(os.path.join(OUT_DIR, "mitbih_raw.csv"))
    res = pd.read_csv(os.path.join(OUT_DIR, "mitbih_cluster_result.csv"))
    cols = signal_cols(raw)
    time = [i / FS for i in range(len(cols))]

    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8), sharey=True)
    for c in range(5):
        sub = raw[res["cluster_k5"] == c][cols].values.astype(float)
        mean, std = sub.mean(axis=0), sub.std(axis=0)
        axes[c].plot(time, mean, color=COLORS[c], linewidth=1.8)
        axes[c].fill_between(time, mean - std, mean + std, color=COLORS[c], alpha=0.2)
        top = res[res["cluster_k5"] == c]["label"].value_counts()
        axes[c].set_title("Cluster " + str(c) + "  (n=" + str(len(sub)) + ", mostly " + top.index[0] + ")", fontsize=10)
        axes[c].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    plt.suptitle("Average heartbeat of each K-Means cluster (k=5, mean +/- std)")
    save("14_cluster_mean_beats.png")


def plot_ptbdb():
    raw = pd.read_csv(os.path.join(OUT_DIR, "ptbdb_raw.csv"))
    res = pd.read_csv(os.path.join(OUT_DIR, "ptbdb_cluster_result.csv"))
    cols = signal_cols(raw)
    time = [i / FS for i in range(len(cols))]

    # average beat of each true class
    fig, ax = plt.subplots(figsize=(8, 5))
    for lab, color in [("Normal", "tab:blue"), ("Abnormal", "tab:red")]:
        sub = raw[raw["label"] == lab][cols].values.astype(float)
        mean, std = sub.mean(axis=0), sub.std(axis=0)
        ax.plot(time, mean, color=color, label=lab + " (mean)")
        ax.fill_between(time, mean - std, mean + std, color=color, alpha=0.15)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title("PTB: average heartbeat of each class")
    ax.legend()
    save("15_ptbdb_raw_signal.png")

    # PCA: true label vs K-Means k=2
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for lab, color in [("Normal", "tab:blue"), ("Abnormal", "tab:red")]:
        sub = res[res["label"] == lab]
        axes[0].scatter(sub["pc1"], sub["pc2"], s=10, color=color, label=lab, alpha=0.6)
    axes[0].set_title("True label")
    for c in sorted(res["cluster_k2"].unique()):
        sub = res[res["cluster_k2"] == c]
        axes[1].scatter(sub["pc1"], sub["pc2"], s=10, color=COLORS[c], label="Cluster " + str(c), alpha=0.6)
    axes[1].set_title("K-Means result (k=2)")
    for ax in axes:
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend()
    plt.suptitle("PTB: PCA 2D")
    save("16_ptbdb_cluster_pca_k2.png")


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    plot_raw_signal()
    plot_feature_boxplot()
    plot_elbow()
    plot_cluster_pca()
    plot_crosstab("crosstab_mitbih_k5.csv", "MIT-BIH: True label vs Cluster (k=5)", "6_crosstab_k5.png", BEAT_ORDER)
    plot_crosstab("crosstab_mitbih_k2.csv", "MIT-BIH: Normal/abnormal vs Cluster (k=2)", "7_crosstab_k2.png", ["normal", "abnormal"])
    plot_evaluation()
    plot_cluster_mean_beats()
    plot_ptbdb()
    plot_crosstab("crosstab_ptbdb_k2.csv", "PTB: True label vs Cluster (k=2)", "17_crosstab_ptbdb_k2.png", ["Normal", "Abnormal"])

    # figures from tune_kmean.py (only if it was run)
    if os.path.exists(os.path.join(OUT_DIR, "tuning_result.csv")):
        plot_tuning_scaler_k()
        plot_tuning_params()
        plot_tuning_stability()
        plot_input_type()
        plot_crosstab("crosstab_tuned.csv", "MIT-BIH: True label vs Cluster (tuned k=5)", "12_crosstab_tuned.png", BEAT_ORDER)

    print("Saved all figures in folder:", FIG_DIR)
