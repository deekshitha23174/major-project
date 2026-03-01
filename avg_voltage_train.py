import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import joblib

# Load dataset
data = np.load("avg_voltage_ml_dataset.npz")
X = data["X"]   # average voltage
y = data["y"]   # labels

# Train KNN model
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X, y)

# Save model
joblib.dump(knn, "avg_voltage_knn_model.pkl")

print("Average-voltage ML model trained and saved")
