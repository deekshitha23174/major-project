import numpy as np

# Load dataset
data = np.load("power_quality_dataset.npz")
X = data["X"]
y = data["y"]

def extract_features(signal):
    mean = np.mean(signal)
    std = np.std(signal)
    rms = np.sqrt(np.mean(signal ** 2))
    peak = np.max(np.abs(signal))
    energy = np.sum(signal ** 2)
    return [mean, std, rms, peak, energy]

X_features = np.array([extract_features(sig) for sig in X])

np.savez("pq_features.npz", X=X_features, y=y)

print("pq_features.npz created successfully")
