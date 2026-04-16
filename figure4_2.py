import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('sensor_log.csv', low_memory=False)
df['current'] = pd.to_numeric(df['current'], errors='coerce')
df['noise'] = pd.to_numeric(df['noise'], errors='coerce')
df = df.dropna(subset=['current', 'noise'])

def label_row(row):
    if row['current'] < 10:
        return 'Motor OFF'
    elif row['noise'] < 1850:
        return 'Healthy'
    elif row['noise'] < 2000:
        return 'Minor Fault'
    elif row['noise'] >= 2000 and row['current'] < 800:
        return 'Major Fault'
    else:
        return 'Full Fault'

df['label'] = df.apply(label_row, axis=1)

colors = {
    'Motor OFF':   'blue',
    'Healthy':     'green',
    'Minor Fault': 'gold',
    'Major Fault': 'orange',
    'Full Fault':  'red'
}

plt.figure(figsize=(14, 5))
for condition, color in colors.items():
    mask = df['label'] == condition
    plt.plot(df.index[mask], df['noise'][mask], '.', color=color, markersize=1, label=condition)

plt.xlabel('Sample index')
plt.ylabel('Acoustic noise (ADC units)')
plt.title('Raw acoustic noise signal across all five fault conditions')
plt.legend(markerscale=8)
plt.tight_layout()
plt.savefig('Figure4_2.png', dpi=300)
plt.show()