import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

# Generate sample data
x = np.random.rand(1000, 10)
y = np.sum(x, axis=1)

# Build a simple model
model = keras.Sequential([
    layers.Dense(32, activation='relu', input_shape=(10,)),
    layers.Dense(16, activation='relu'),
    layers.Dense(1)
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# Train the model
model.fit(x, y, epochs=10, batch_size=32, validation_split=0.2)

# Test prediction
sample = np.random.rand(1, 10)
prediction = model.predict(sample)
print("Input:", sample)
print("Predicted sum:", prediction)
print("Actual sum:", np.sum(sample))
