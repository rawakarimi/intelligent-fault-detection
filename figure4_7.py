import numpy as np
import matplotlib.pyplot as plt

def trimf(x, a, b, c):
    y = np.zeros_like(x, dtype=float)
    y = np.where((x > a) & (x <= b), (x - a) / (b - a), y)
    y = np.where((x > b) & (x < c), (c - x) / (c - b), y)
    return np.clip(y, 0, 1)

def trapmf(x, a, b, c, d):
    y = np.zeros_like(x, dtype=float)
    y = np.where((x > a) & (x <= b), (x - a) / (b - a), y)
    y = np.where((x > b) & (x <= c), 1.0, y)
    y = np.where((x > c) & (x < d), (d - x) / (d - c), y)
    return np.clip(y, 0, 1)

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle('Mamdani fuzzy inference system: membership functions', fontsize=13, fontweight='bold')

# ── Top-left: Acoustic noise ──────────────────────────────────────────────────
ax = axes[0, 0]
x  = np.linspace(1400, 2300, 500)
ax.plot(x, trapmf(x, 0,    0,    1820, 1900), 'b',  label='LOW',    linewidth=2)
ax.plot(x, trimf (x, 1850, 1980, 2100),       'g',  label='MEDIUM', linewidth=2)
ax.plot(x, trapmf(x, 2050, 2150, 9999, 9999), 'r',  label='HIGH',   linewidth=2)

condition_noise = {'Motor OFF':1493, 'Healthy':1637, 'Minor':1796, 'Major':2063, 'Full':2190}
colors_c = ['blue','green','gold','orange','red']
for (name, val), col in zip(condition_noise.items(), colors_c):
    ax.axvline(val, color=col, linestyle='--', alpha=0.6, linewidth=1)
    ax.text(val+5, 0.85, name, fontsize=7, color=col, rotation=90)

ax.set_xlabel('Acoustic noise (ADC units)', fontsize=10)
ax.set_ylabel('Membership degree', fontsize=10)
ax.set_title('Acoustic noise input', fontsize=11)
ax.legend(fontsize=9); ax.set_ylim(0, 1.1); ax.grid(True, alpha=0.3)

# ── Top-right: Vibration ──────────────────────────────────────────────────────
ax = axes[0, 1]
x  = np.linspace(0, 700, 500)
ax.plot(x, trapmf(x, 0,   0,   80,  280),       'b',  label='LOW',    linewidth=2)
ax.plot(x, trimf (x, 180, 245, 420),             'g',  label='MEDIUM', linewidth=2)
ax.plot(x, trapmf(x, 380, 520, 9999, 9999),      'r',  label='HIGH',   linewidth=2)

condition_vib = {'Motor OFF':7, 'Healthy':238, 'Minor':209, 'Major':440, 'Full':711}
for (name, val), col in zip(condition_vib.items(), colors_c):
    ax.axvline(val, color=col, linestyle='--', alpha=0.6, linewidth=1)
    ax.text(val+3, 0.85, name, fontsize=7, color=col, rotation=90)

ax.set_xlabel('Vibration magnitude (ADC units)', fontsize=10)
ax.set_ylabel('Membership degree', fontsize=10)
ax.set_title('Vibration magnitude input', fontsize=11)
ax.legend(fontsize=9); ax.set_ylim(0, 1.1); ax.grid(True, alpha=0.3)

# ── Bottom-left: Current ──────────────────────────────────────────────────────
ax = axes[1, 0]
x  = np.linspace(0, 1000, 500)
ax.plot(x, trapmf(x, 0,   0,   10,  100),        'b',  label='LOW',    linewidth=2)
ax.plot(x, trimf (x, 50,  490, 650),              'g',  label='NORMAL', linewidth=2)
ax.plot(x, trapmf(x, 580, 750, 9999, 9999),       'r',  label='HIGH',   linewidth=2)

condition_curr = {'Motor OFF':0.2, 'Healthy':497, 'Minor':484, 'Major':624, 'Full':950}
for (name, val), col in zip(condition_curr.items(), colors_c):
    ax.axvline(val, color=col, linestyle='--', alpha=0.6, linewidth=1)
    ax.text(val+5, 0.85, name, fontsize=7, color=col, rotation=90)

ax.set_xlabel('Motor current (mA)', fontsize=10)
ax.set_ylabel('Membership degree', fontsize=10)
ax.set_title('Motor current input', fontsize=11)
ax.legend(fontsize=9); ax.set_ylim(0, 1.1); ax.grid(True, alpha=0.3)

# ── Bottom-right: Severity output ─────────────────────────────────────────────
ax = axes[1, 1]
x  = np.linspace(0, 100, 500)
output_sets = {
    'NONE':     ((0,   0,  10,  25), 'blue'),
    'LOW':      ((10,  25, 35,  50), 'green'),
    'MEDIUM':   ((35,  50, 60,  70), 'gold'),
    'HIGH':     ((55,  70, 80,  88), 'orange'),
    'CRITICAL': ((75,  88, 100, 100),'red'),
}
for name, (params, col) in output_sets.items():
    a, b, c, d = params
    ax.plot(x, trapmf(x, a, b, c, d), color=col, label=name, linewidth=2)

severity_vals = {'Motor OFF':9.4, 'Healthy':16.1, 'Minor':22.5, 'Major':68.1, 'Full':90.2}
for (name, val), col in zip(severity_vals.items(), colors_c):
    ax.axvline(val, color=col, linestyle='--', alpha=0.6, linewidth=1)
    ax.text(val+0.5, 0.85, name, fontsize=7, color=col, rotation=90)

ax.set_xlabel('Fault severity (0–100)', fontsize=10)
ax.set_ylabel('Membership degree', fontsize=10)
ax.set_title('Fault severity output', fontsize=11)
ax.legend(fontsize=9); ax.set_ylim(0, 1.1); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('Figure4_7.png', dpi=300)
plt.show()
print("Done — Figure4_7.png saved")