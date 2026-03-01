import numpy as np
import joblib
from tensorflow.keras.models import load_model

# ---------------- LOAD MODELS ----------------
cnn_model = load_model("cnn_power_quality_model.h5")
knn = joblib.load("knn_model.pkl")
svm = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")

# CNN expected input length
CNN_INPUT_LENGTH = cnn_model.input_shape[1]

# Label mapping
labels = {
    0: "Normal",
    1: "Voltage Swag",
    2: "Voltage Swell",
    3: "Harmonics"
}

# ---------------- FEATURE EXTRACTION ----------------
def extract_features(signal):
    mean = np.mean(signal)
    std = np.std(signal)
    rms = np.sqrt(np.mean(signal ** 2))
    peak = np.max(np.abs(signal))
    energy = np.sum(signal ** 2)
    return [mean, std, rms, peak, energy]

# ---------------- RESIZE SIGNAL FOR CNN ----------------
def resize_for_cnn(signal, target_len):
    if len(signal) < target_len:
        pad_value = signal[-1]
        signal = np.pad(signal, (0, target_len - len(signal)),
                        constant_values=pad_value)
    else:
        signal = signal[:target_len]
    return signal

# ---------------- MAJORITY VOTING ----------------
def majority_vote(preds):
    return max(set(preds), key=preds.count)

# ---------------- USER INPUT ----------------
num_samples = int(input("Enter number of test samples: "))

for i in range(num_samples):
    print(f"\nSample {i+1}")

    n_vals = int(input("Enter number of voltage values: "))

    values = list(map(float, input(
        f"Enter {n_vals} voltage values (comma separated): "
    ).split(",")))

    values = np.array(values)

    # ---- Convert input to sinusoidal-like signal ----
    t = np.linspace(0, 1, len(values))
    signal = np.mean(values) * np.sin(2 * np.pi * 50 * t)

    # -------- CNN PREDICTION --------
    cnn_signal = resize_for_cnn(signal, CNN_INPUT_LENGTH)
    cnn_input = cnn_signal.reshape(1, CNN_INPUT_LENGTH, 1)
    cnn_pred = np.argmax(cnn_model.predict(cnn_input, verbose=0))

    # -------- KNN & SVM PREDICTION --------
    features = extract_features(signal)
    features_scaled = scaler.transform([features])

    knn_pred = knn.predict(features_scaled)[0]
    svm_pred = svm.predict(features_scaled)[0]

    # -------- FINAL DECISION --------
    final_pred = majority_vote([cnn_pred, knn_pred, svm_pred])

    print("CNN Prediction :", labels[cnn_pred])
    print("KNN Prediction :", labels[knn_pred])
    print("SVM Prediction :", labels[svm_pred])
    print("✅ Final Decision :", labels[final_pred])
