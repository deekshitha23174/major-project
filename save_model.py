import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# Load dataset
data = np.load("power_quality_dataset.npz")
X = data["X"]
y = data["y"]

# Prepare data
X = X.reshape(X.shape[0], X.shape[1], 1)
y = to_categorical(y, num_classes=4)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# CNN model
model = Sequential([
    Conv1D(16, 3, activation='relu', input_shape=(X.shape[1], 1)),
    MaxPooling1D(2),
    Conv1D(32, 3, activation='relu'),
    MaxPooling1D(2),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(4, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train briefly
model.fit(X_train, y_train, epochs=5, batch_size=32)

# SAVE MODEL (IMPORTANT LINE)
model.save("cnn_power_quality_model.h5")

print("cnn_power_quality_model.h5 saved successfully")
