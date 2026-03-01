import numpy as np

# Parameters
fs = 5000
t = np.linspace(0, 0.2, fs)
f = 50
samples_per_class = 500

X = []
y = []

for _ in range(samples_per_class):

    # Normal
    normal = np.sin(2 * np.pi * f * t)
    X.append(normal)
    y.append(0)

    # Voltage Sag
    sag = np.sin(2 * np.pi * f * t)
    sag[int(0.05*fs):int(0.15*fs)] *= 0.5
    X.append(sag)
    y.append(1)

    # Voltage Swell
    swell = np.sin(2 * np.pi * f * t)
    swell[int(0.05*fs):int(0.15*fs)] *= 1.5
    X.append(swell)
    y.append(2)

    # Harmonics
    harmonics = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * 3 * f * t)
    X.append(harmonics)
    y.append(3)

# Convert to arrays
X = np.array(X)
y = np.array(y)

# Save dataset
np.savez("power_quality_dataset.npz", X=X, y=y)

print("Dataset created successfully!")
print("Signals shape:", X.shape)
print("Labels shape:", y.shape)
