import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq

df = pd.read_csv('sensor_log.csv', header=None, low_memory=False)
df.columns = ["time", "ax", "ay", "az", "noise", "temp", "current", "voltage"]
df = df.apply(pd.to_numeric, errors='coerce').dropna().reset_index(drop=True)
df['vibration'] = np.sqrt(df['ax']**2 + df['ay']**2 + df['az']**2)
df['current'] = df['current'].abs()

def label_row(row):
    if row['current'] <= 10:             return 'Motor OFF'
    elif row['noise'] < 1850:            return 'Healthy'
    elif row['noise'] < 2000:            return 'Minor Fault'
    elif row['current'] > 800:           return 'Full Fault'
    else:                                return 'Major Fault'

df['label'] = df.apply(label_row, axis=1)

WINDOW = 50
FS     = 5.0

healthy_idx = df[df['label'] == 'Healthy'].index[25]
fault_idx   = df[df['label'] == 'Full Fault'].index[25]

w_healthy = df.iloc[healthy_idx: healthy_idx + WINDOW]['vibration'].values
w_fault   = df.iloc[fault_idx:   fault_idx   + WINDOW]['vibration'].values

def get_fft(signal, fs):
    N  = len(signal)
    yf = np.abs(fft(signal - np.mean(signal)))[:N//2]
    xf = fftfreq(N, 1/fs)[:N//2]
    return xf, yf

xf_h, yf_h = get_fft(w_healthy, FS)
xf_f, yf_f = get_fft(w_fault,   FS)

fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)

axes[0].plot(xf_h, yf_h, color='blue', linewidth=1.5)
axes[0].axvline(xf_h[np.argmax(yf_h)], color='blue', linestyle='--', alpha=0.7,
                label=f'Dom. freq = {xf_h[np.argmax(yf_h)]:.2f} Hz')
axes[0].set_title('Healthy condition')
axes[0].set_xlabel('Frequency (Hz)')
axes[0].set_ylabel('Amplitude (ADC units)')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(xf_f, yf_f, color='red', linewidth=1.5)
axes[1].axvline(xf_f[np.argmax(yf_f)], color='red', linestyle='--', alpha=0.7,
                label=f'Dom. freq = {xf_f[np.argmax(yf_f)]:.2f} Hz')
axes[1].set_title('Full Fault condition')
axes[1].set_xlabel('Frequency (Hz)')
axes[1].set_ylabel('Amplitude (ADC units)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

fig.suptitle('FFT spectrum of vibration magnitude: Healthy vs Full Fault', fontsize=13)
plt.tight_layout()
plt.savefig('Figure4_3.png', dpi=300)
plt.show()