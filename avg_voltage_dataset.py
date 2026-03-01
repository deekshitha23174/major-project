import numpy as np

# Generate training data
avg_voltages = []
labels = []

# Sag (<230)
for v in range(180, 225):
    avg_voltages.append([v])
    labels.append(0)

# Normal (around 230)
for v in range(225, 236):
    avg_voltages.append([v])
    labels.append(1)

# Swell (>230)
for v in range(236, 280):
    avg_voltages.append([v])
    labels.append(2)

X = np.array(avg_voltages)
y = np.array(labels)

np.savez("avg_voltage_ml_dataset.npz", X=X, y=y)

print("Average-voltage ML dataset created")
