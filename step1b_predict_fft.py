"""
STEP 1b — Real-Time FFT Prediction
====================================
Loads the trained FFT model and predicts on the latest window
of sensor_log.csv. Called by the dashboard every refresh cycle.

Returns: prediction label, probabilities, extracted features
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.fft import fft, fftfreq
import joblib
import json

# ── Config ────────────────────────────────────────────────────────────────────
FILE    = "sensor_log.csv"
WINDOW  = 50
FS      = 10.0

LABEL_NAMES = {
    0: "Motor OFF",
    1: "Healthy",
    2: "Minor Fault",
    3: "Major Fault",
    4: "Full Fault"
}

LABEL_COLOURS = {
    0: "🟢", 1: "🟢", 2: "🟡", 3: "🔴", 4: "🔴"
}

# ── Load model ────────────────────────────────────────────────────────────────
model   = joblib.load("rf_model_fft.pkl")
scaler  = joblib.load("scaler_fft.pkl")
with open("feature_names.json") as f:
    feat_names = json.load(f)

# ── Feature extraction (same functions as training) ───────────────────────────
def time_features(signal, name):
    return {
        f"{name}_rms":      np.sqrt(np.mean(signal**2)),
        f"{name}_mean":     np.mean(signal),
        f"{name}_std":      np.std(signal),
        f"{name}_kurtosis": stats.kurtosis(signal),
        f"{name}_skewness": stats.skew(signal),
        f"{name}_p2p":      np.ptp(signal),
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

def extract_features(window_df):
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

# ── Load + predict ────────────────────────────────────────────────────────────
df = pd.read_csv(FILE, header=None)
df.columns = ["time", "ax", "ay", "az", "noise", "temp", "current", "voltage"]
df = df.apply(pd.to_numeric, errors="coerce").dropna()
df["vibration"] = np.sqrt(df["ax"]**2 + df["ay"]**2 + df["az"]**2)

if len(df) < WINDOW:
    print(f"⚠ Need at least {WINDOW} rows. Have {len(df)}. Collecting more data...")
else:
    window = df.tail(WINDOW)
    feats  = extract_features(window)

    # Align to training feature order
    X = np.array([[feats.get(f, 0) for f in feat_names]])
    X_scaled = scaler.transform(X)

    prediction  = model.predict(X_scaled)[0]
    proba       = model.predict_proba(X_scaled)[0]
    classes     = model.classes_

    print("\n" + "="*45)
    print(f"{LABEL_COLOURS[prediction]}  Prediction: {LABEL_NAMES[prediction]}")
    print("="*45)

    print("\nProbabilities:")
    for cls, p in sorted(zip(classes, proba), key=lambda x: -x[1]):
        bar = "█" * int(p * 35)
        print(f"  {LABEL_NAMES[cls]:<14} {p*100:5.1f}%  {bar}")

    print(f"\nKey sensor averages (last {WINDOW} rows):")
    L = window.iloc[-1]
    print(f"  Vibration  : {window['vibration'].mean():.1f} RMS")
    print(f"  Noise      : {window['noise'].mean():.1f} ADC")
    print(f"  Current    : {window['current'].mean():.1f} mA")
    print(f"  Voltage    : {window['voltage'].mean():.2f} V")

    print(f"\nFFT features (vibration):")
    print(f"  Dominant frequency : {feats['vib_dom_freq']:.3f} Hz")
    print(f"  Spectral energy    : {feats['vib_spec_energy']:.1f}")
    print(f"  Spectral entropy   : {feats['vib_spec_entropy']:.3f}")
    print(f"  Kurtosis           : {feats['vibration_kurtosis']:.3f}")