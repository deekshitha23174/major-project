import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# Load extracted features
data = np.load("pq_features.npz")
X = data["X"]
y = data["y"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature scaling (IMPORTANT for SVM)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------- KNN ----------------
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# ---------------- SVM ----------------
svm = SVC(kernel='rbf')
svm.fit(X_train, y_train)

# Save models
joblib.dump(knn, "knn_model.pkl")
joblib.dump(svm, "svm_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("KNN & SVM models saved successfully")
