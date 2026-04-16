"""
train_model_final.py
=====================
Standalone training script — run with: python train_model_final.py
No Streamlit required.

Trains Random Forest on sensor_log.csv using 46 features:
  - Time-domain: RMS, mean, std, kurtosis, skewness, peak-to-peak (x5 signals)
  - Frequency-domain: dominant freq, spectral energy, entropy, top-3 peaks (x2 signals)
  - Window averages: noise, current, voltage, vibration

Saves: rf_model_fft.pkl, scaler_fft.pkl, feature_names.json
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.fft import fft, fftfreq
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import joblib
import json
import warnings
warnings.filterwarnings("ignore")

FILE   = "sensor_log.csv"
WINDOW = 50
STEP   = 10
FS     = 10.0

LABEL_NAMES = {
    0: "Motor OFF",
    1: "Healthy",
    2: "Minor Fault",
    3: "Major Fault",
    4: "Full Fault"
}

# ── Load ──────────────────────────────────────────────────────────────────────
print("=" * 60)
print("TRAIN MODEL — Intelligent Fault Detection System")
print("=" * 60)
print("\nLoading data...")

df = pd.read_csv(FILE, header=None, low_memory=False)
df.columns = ["time", "ax", "ay", "az", "noise", "temp", "current", "voltage"]
df = df.apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
df["vibration"] = np.sqrt(df["ax"]**2 + df["ay"]**2 + df["az"]**2)
print(f"  Rows loaded: {len(df)}")


# ── Labels ────────────────────────────────────────────────────────────────────
def label_row(row):
    c = abs(row["current"])
    n = row["noise"]
    v = row["vibration"]
    if c <= 10:               return 0
    if n < 1850:              return 1
    if n < 2000:              return 2
    if c > 800 or v >= 600:   return 4
    return 3

df["label"] = df.apply(label_row, axis=1)

print("\nRow-level label distribution:")
for lbl, cnt in df["label"].value_counts().sort_index().items():
    print(f"  {lbl} — {LABEL_NAMES[lbl]:<13}: {cnt:>6} rows  ({cnt/len(df)*100:.1f}%)")


# ── Feature extraction ────────────────────────────────────────────────────────
def time_features(signal, name):
    s = signal + np.random.normal(0, 1e-6, len(signal))
    return {
        f"{name}_rms":      np.sqrt(np.mean(s**2)),
        f"{name}_mean":     np.mean(s),
        f"{name}_std":      np.std(s),
        f"{name}_kurtosis": stats.kurtosis(s),
        f"{name}_skewness": stats.skew(s),
        f"{name}_p2p":      np.ptp(s),
    }

def fft_features(signal, fs, name):
    N  = len(signal)
    yf = np.abs(fft(signal - np.mean(signal)))[:N//2]
    xf = fftfreq(N, 1/fs)[:N//2]
    if yf.sum() == 0:
        return {k: 0 for k in [f"{name}_dom_freq", f"{name}_spec_energy",
                                f"{name}_spec_entropy", f"{name}_fft_peak1",
                                f"{name}_fft_peak2", f"{name}_fft_peak3"]}
    psd = yf / (yf.sum() + 1e-10)
    sp  = np.sort(yf)[::-1]
    return {
        f"{name}_dom_freq":     xf[np.argmax(yf)],
        f"{name}_spec_energy":  np.sum(yf**2),
        f"{name}_spec_entropy": -np.sum(psd * np.log(psd + 1e-10)),
        f"{name}_fft_peak1":    sp[0] if len(sp) > 0 else 0,
        f"{name}_fft_peak2":    sp[1] if len(sp) > 1 else 0,
        f"{name}_fft_peak3":    sp[2] if len(sp) > 2 else 0,
    }

def extract_window_features(window_df):
    feats = {}
    for col in ["vibration", "noise", "current", "voltage", "temp"]:
        feats.update(time_features(window_df[col].values, col))
    feats.update(fft_features(window_df["vibration"].values, FS, "vib"))
    feats.update(fft_features(window_df["noise"].values, FS, "noise"))
    feats["avg_noise"]   = window_df["noise"].mean()
    feats["avg_current"] = abs(window_df["current"]).mean()
    feats["avg_voltage"] = window_df["voltage"].mean()
    feats["avg_vib"]     = window_df["vibration"].mean()
    return feats


# ── Sliding window ────────────────────────────────────────────────────────────
print(f"\nExtracting features (window={WINDOW}, step={STEP})...")
feature_rows = []
label_rows   = []

for start in range(0, len(df) - WINDOW + 1, STEP):
    window    = df.iloc[start: start + WINDOW]
    consensus = window["label"].mode()[0]
    feature_rows.append(extract_window_features(window))
    label_rows.append(consensus)

X_df = pd.DataFrame(feature_rows)
y    = np.array(label_rows)

print(f"  Windows extracted : {len(X_df)}")
print(f"  Features per window: {X_df.shape[1]}")

print("\nWindow-level label distribution:")
unique, counts = np.unique(y, return_counts=True)
for lbl, cnt in zip(unique, counts):
    print(f"  {lbl} — {LABEL_NAMES[lbl]:<13}: {cnt:>4} windows ({cnt/len(y)*100:.1f}%)")


# ── Scale + split ─────────────────────────────────────────────────────────────
X      = X_df.values
scaler = StandardScaler()
X_sc   = scaler.fit_transform(X)

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X_sc, y, test_size=0.2, random_state=42, stratify=y)
except ValueError:
    X_train, X_test, y_train, y_test = train_test_split(
        X_sc, y, test_size=0.2, random_state=42)


# ── Train ─────────────────────────────────────────────────────────────────────
print("\nTraining Random Forest (200 trees)...")
model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)


# ── Evaluate ──────────────────────────────────────────────────────────────────
y_pred    = model.predict(X_test)
accuracy  = accuracy_score(y_test, y_pred)
cv_scores = cross_val_score(model, X_sc, y, cv=5, scoring="accuracy")

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)
print(f"Test accuracy      : {accuracy*100:.2f}%")
print(f"5-fold CV accuracy : {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
print(f"CV scores          : {[round(s*100,2) for s in cv_scores]}")

labels_present = sorted(np.unique(y))
target_names   = [LABEL_NAMES[i] for i in labels_present]

print("\nClassification Report:")
print(classification_report(y_test, y_pred,
      labels=labels_present, target_names=target_names, zero_division=0))

print("Confusion Matrix:")
print("Rows = Actual, Columns = Predicted")
print(f"Classes: {target_names}")
cm = confusion_matrix(y_test, y_pred, labels=labels_present)
print(cm)

print("\nTop 15 Most Important Features:")
feat_names  = X_df.columns.tolist()
importances = model.feature_importances_
top_idx     = np.argsort(importances)[::-1][:15]
for rank, i in enumerate(top_idx, 1):
    bar = "█" * int(importances[i] * 60)
    print(f"  {rank:>2}. {feat_names[i]:<28} {importances[i]:.4f}  {bar}")


# ── Save ──────────────────────────────────────────────────────────────────────
joblib.dump(model,  "rf_model_fft.pkl")
joblib.dump(scaler, "scaler_fft.pkl")
with open("feature_names.json", "w") as f:
    json.dump(feat_names, f)

print("\n" + "=" * 60)
print("FILES SAVED")
print("=" * 60)
print("  rf_model_fft.pkl    — trained Random Forest model")
print("  scaler_fft.pkl      — StandardScaler")
print("  feature_names.json  — feature column order")
print(f"\nTotal features: {len(feat_names)}")
print("  Time-domain  (6 stats × 5 signals) = 30")
print("  FFT          (6 feats × 2 signals)  = 12")
print("  Window averages                     =  4")
print("  Total                               = 46")
print("\nDone. You can now run the dashboard:")
print("  streamlit run step3_dashboard_ml.py")
