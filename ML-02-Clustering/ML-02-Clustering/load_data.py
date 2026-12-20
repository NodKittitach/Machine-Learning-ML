# load_data.py
# Step 1: Load heartbeat ECG signals (Kaggle "Heartbeat" dataset: MIT-BIH + PTB)
#   Each row in the original csv = 1 heartbeat (187 points, 125 Hz), last column = label
#   The original files are large (MIT-BIH train = 87,554 beats and 82.8% are class N),
#   so we draw a BALANCED random sample to keep K-Means fair and fast.
#
#   Dataset A: MIT-BIH Arrhythmia (mitbih_train.csv + mitbih_test.csv), 5 classes
#       0 = N  Normal beat
#       1 = S  Supraventricular ectopic beat
#       2 = V  Ventricular ectopic beat
#       3 = F  Fusion beat
#       4 = Q  Unknown / paced beat
#   Dataset B: PTB Diagnostic ECG (ptbdb_normal.csv + ptbdb_abnormal.csv), 2 classes
#       0 = Normal, 1 = Abnormal (myocardial infarction)
#
# Output: results/mitbih_raw.csv, results/ptbdb_raw.csv  (1 row = 1 heartbeat)

import os
import numpy as np
import pandas as pd

DATA_DIR = "ECG-Dataset"
OUT_DIR = "results"
RANDOM_STATE = 42

N_PER_CLASS_MITBIH = 800    # class F has only 803 beats in total
N_PER_CLASS_PTBDB = 2000    # class Normal has 4,046 beats

MITBIH_NAMES = {0: "N", 1: "S", 2: "V", 3: "F", 4: "Q"}
PTBDB_NAMES = {0: "Normal", 1: "Abnormal"}


def read_csv(name):
    # the csv files have no header: 187 signal values + 1 label column
    return pd.read_csv(os.path.join(DATA_DIR, name), header=None)


def balanced_sample(df, n_per_class):
    parts = []
    for code in sorted(df[187].unique()):
        sub = df[df[187] == code]
        parts.append(sub.sample(n=min(n_per_class, len(sub)), random_state=RANDOM_STATE))
    return pd.concat(parts).reset_index(drop=True)


def to_table(df, names, prefix):
    out = pd.DataFrame()
    out["id"] = [prefix + str(i) for i in range(len(df))]
    out["label_code"] = df[187].astype(int).values
    out["label"] = out["label_code"].map(names)
    signal = df.iloc[:, :187].copy()
    signal.columns = ["x" + str(i) for i in range(187)]
    return pd.concat([out, signal.reset_index(drop=True)], axis=1)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    # ---- Dataset A: MIT-BIH ----
    train = read_csv("mitbih_train.csv")
    test = read_csv("mitbih_test.csv")
    mit = pd.concat([train, test]).reset_index(drop=True)
    print("MIT-BIH total beats:", mit.shape[0])
    print(mit[187].map(MITBIH_NAMES).value_counts().sort_index().to_string())
    mit = balanced_sample(mit, N_PER_CLASS_MITBIH)
    mit = to_table(mit, MITBIH_NAMES, "mit_")
    mit.to_csv(os.path.join(OUT_DIR, "mitbih_raw.csv"), index=False)
    print("Saved ->", os.path.join(OUT_DIR, "mitbih_raw.csv"), mit.shape)
    print(mit["label"].value_counts().sort_index().to_string())

    # ---- Dataset B: PTB ----
    ptb = pd.concat([read_csv("ptbdb_normal.csv"), read_csv("ptbdb_abnormal.csv")]).reset_index(drop=True)
    print("\nPTB total beats:", ptb.shape[0])
    ptb = balanced_sample(ptb, N_PER_CLASS_PTBDB)
    ptb = to_table(ptb, PTBDB_NAMES, "ptb_")
    ptb.to_csv(os.path.join(OUT_DIR, "ptbdb_raw.csv"), index=False)
    print("Saved ->", os.path.join(OUT_DIR, "ptbdb_raw.csv"), ptb.shape)
    print(ptb["label"].value_counts().sort_index().to_string())
