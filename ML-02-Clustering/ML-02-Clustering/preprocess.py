# preprocess.py
# Step 2: Prepare data for clustering
#   2.1 Low-pass filter 40 Hz (remove high frequency noise)
#   2.2 Extract features from each heartbeat (21 features)
#       - time domain : std, skewness, kurtosis, line length, energy,
#                       beat length (before zero padding), R-peak position, R-peak width,
#                       number of peaks, 2nd peak amplitude and distance,
#                       mean before R-peak (P-wave side), mean after R-peak (T-wave side)
#       - frequency domain : log and relative band power (Welch PSD) of 4 ECG bands
# Input : results/mitbih_raw.csv, results/ptbdb_raw.csv
# Output: results/mitbih_features.csv, results/ptbdb_features.csv

import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, welch, find_peaks
from scipy.stats import skew, kurtosis

OUT_DIR = "results"
FS = 125           # sampling rate of the Kaggle heartbeat dataset (Hz)
CUTOFF = 40        # low-pass cutoff (Hz)

# ECG frequency bands (Hz)
BANDS = {
    "low": [0.5, 5],       # P wave, T wave, baseline
    "qrs": [5, 15],        # QRS complex
    "mid": [15, 30],
    "high": [30, 50],
}


def lowpass_filter(signal, cutoff=CUTOFF, fs=FS, order=4):
    # butterworth low-pass filter
    nyq = fs / 2
    b, a = butter(order, cutoff / nyq, btype="low")
    return filtfilt(b, a, signal)


def band_power(signal, fs=FS):
    # power spectral density with Welch method
    freqs, psd = welch(signal, fs=fs, nperseg=64)
    powers = {}
    for name in BANDS:
        low = BANDS[name][0]
        high = BANDS[name][1]
        idx = (freqs >= low) & (freqs < high)
        powers[name] = np.sum(psd[idx]) * (freqs[1] - freqs[0])
    return powers


def beat_length(raw):
    # the dataset pads every beat with zeros at the end, so find the real length
    nz = np.nonzero(raw)[0]
    if len(nz) == 0:
        return 0
    return nz.max() + 1


def extract_features(raw, signal):
    f = {}
    r_pos = int(np.argmax(signal))
    r_amp = signal[r_pos]

    # time domain
    f["std"] = np.std(signal)
    f["skewness"] = skew(signal)
    f["kurtosis"] = kurtosis(signal)
    f["line_length"] = np.sum(np.abs(np.diff(signal)))
    f["energy"] = np.sum(signal ** 2)
    f["beat_length"] = beat_length(raw)
    f["r_pos"] = r_pos
    f["r_width"] = np.sum(signal >= 0.5 * r_amp)     # samples above half of R amplitude

    # peaks: R peak is the highest one, the 2nd highest is usually the T wave
    peaks, props = find_peaks(signal, height=0.1, prominence=0.05)
    f["n_peaks"] = len(peaks)
    others = [p for p in peaks if abs(p - r_pos) > 5]
    if len(others) > 0:
        p2 = max(others, key=lambda p: signal[p])
        f["peak2_amp"] = signal[p2]
        f["peak2_dist"] = abs(p2 - r_pos)
    else:
        f["peak2_amp"] = 0.0
        f["peak2_dist"] = 0
    f["mean_before_r"] = np.mean(signal[:r_pos]) if r_pos > 0 else 0.0
    f["mean_after_r"] = np.mean(signal[r_pos + 1:]) if r_pos < len(signal) - 1 else 0.0

    # frequency domain (log scale because power values are very different)
    powers = band_power(signal)
    total = sum(powers.values())
    for name in powers:
        f["log_" + name] = np.log10(powers[name] + 1e-10)
        f["rel_" + name] = powers[name] / (total + 1e-10)
    return f


def make_features(name):
    raw = pd.read_csv(os.path.join(OUT_DIR, name + "_raw.csv"))
    signal_cols = [c for c in raw.columns if c.startswith("x")]
    print(name, "raw data:", raw.shape)

    rows = []
    for i in range(len(raw)):
        r = raw.loc[i, signal_cols].values.astype(float)
        s = lowpass_filter(r)
        feats = extract_features(r, s)
        feats["id"] = raw.loc[i, "id"]
        feats["label"] = raw.loc[i, "label"]
        rows.append(feats)

    features = pd.DataFrame(rows)
    cols = ["id", "label"] + [c for c in features.columns if c not in ["id", "label"]]
    features = features[cols]
    features.to_csv(os.path.join(OUT_DIR, name + "_features.csv"), index=False)
    print("Saved ->", os.path.join(OUT_DIR, name + "_features.csv"), features.shape)


if __name__ == "__main__":
    make_features("mitbih")
    make_features("ptbdb")
