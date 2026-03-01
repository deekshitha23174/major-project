import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense
from tensorflow.keras.utils import to_categorical

# Load dataset
data = np.load("power_quality_dataset.npz")
X = data["X"]
y = data["y"]

# Reshape for 1D CNN
X = X.reshape(X.shape[0], X.shape[1], 1)

# One-hot encode labels
y = to_categorical(y, num_classes=4)

print("Input shape:", X.shape)
print("Output shape:", y.shape)

# CNN Model
model = Sequential([
    Conv1D(16, 3, activation='relu', input_shape=(X.shape[1], 1)),
    MaxPooling1D(2),
    Conv1D(32, 3, activation='relu'),
    MaxPooling1D(2),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(4, activation='softmax')
])

model.summary()
