import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
from scipy.fft import fft, fftfreq
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('sensor_log.csv', header=None, low_memory=False)
df.columns = ["time", "ax", "ay", "az", "noise", "temp", "current", "voltage"]
df = df.apply(pd.to_numeric, errors='coerce').dropna().reset_index(drop=True)
df['vibration'] = np.sqrt(df['ax']**2 + df['ay']**2 + df['az']**2)
df['current'] = df['current'].abs()

def label_row(row):
    if row['current'] <= 10:           return 0
    elif row['noise'] < 1850:          return 1
    elif row['noise'] < 2000:          return 2
    elif row['current'] > 800:         return 4
    else:                              return 3

df['label'] = df.apply(label_row, axis=1)

WINDOW = 50
STEP   = 10
FS     = 5.0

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
    feats["avg_current"] = window_df["current"].mean()
    feats["avg_voltage"] = window_df["voltage"].mean()
    feats["avg_vib"]     = window_df["vibration"].mean()
    return feats

print("Extracting features...")
feature_rows = []
label_rows   = []
for start in range(0, len(df) - WINDOW + 1, STEP):
    window = df.iloc[start: start + WINDOW]
    feature_rows.append(extract_window_features(window))
    label_rows.append(window["label"].mode()[0])

X_df = pd.DataFrame(feature_rows)
y    = np.array(label_rows)

scaler = StandardScaler()
X_sc   = scaler.fit_transform(X_df.values)

X_train, X_test, y_train, y_test = train_test_split(
    X_sc, y, test_size=0.2, random_state=42, stratify=y)

print("Training model...")
model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

feat_names  = X_df.columns.tolist()
importances = model.feature_importances_
top_idx     = np.argsort(importances)[::-1][:15]
top_names   = [feat_names[i] for i in top_idx]
top_vals    = [importances[i] for i in top_idx]

def get_color(name):
    if 'voltage' in name:   return '#1f77b4'
    elif 'current' in name: return '#ff7f0e'
    elif 'noise'   in name: return '#2ca02c'
    elif 'vib'     in name or 'vibration' in name: return '#d62728'
    elif 'temp'    in name: return '#7f7f7f'
    else:                   return '#9467bd'

colors = [get_color(n) for n in top_names]

plt.figure(figsize=(10, 7))
bars = plt.barh(range(15), top_vals[::-1], color=colors[::-1], edgecolor='white')
plt.yticks(range(15), top_names[::-1], fontsize=10)
plt.xlabel('Feature importance (mean decrease in impurity)', fontsize=11)
plt.title('Top 15 features by Random Forest importance', fontsize=12)

legend_handles = [
    mpatches.Patch(color='#1f77b4', label='Voltage'),
    mpatches.Patch(color='#ff7f0e', label='Current'),
    mpatches.Patch(color='#2ca02c', label='Acoustic noise'),
    mpatches.Patch(color='#d62728', label='Vibration'),
    mpatches.Patch(color='#7f7f7f', label='Temperature'),
]
plt.legend(handles=legend_handles, loc='lower right', fontsize=10)
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('Figure4_6.png', dpi=300)
plt.show()
print("Done — Figure4_6.png saved")