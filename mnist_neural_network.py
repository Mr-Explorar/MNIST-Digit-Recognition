# MNIST Handwritten Digit Recognition using Neural Networks
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

# Load MNIST dataset
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Normalize pixel values
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

# Flatten images
X_train = X_train.reshape(-1, 28*28)
X_test = X_test.reshape(-1, 28*28)

# Convert labels to one-hot encoding
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# Build neural network model
model = keras.Sequential([
      layers.Dense(128, activation='relu', input_shape=(784,)),
      layers.Dropout(0.2),
      layers.Dense(64, activation='relu'),
      layers.Dropout(0.2),
      layers.Dense(32, activation='relu'),
      layers.Dense(10, activation='softmax')
])

# Compile model
model.compile(
      optimizer='adam',
      loss='categorical_crossentropy',
      metrics=['accuracy']
)

# Train model
print("Training MNIST Neural Network...")
history = model.fit(
      X_train, y_train,
      epochs=10,
      batch_size=128,
      validation_split=0.1,
      verbose=1
)

# Evaluate on test set
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy: {test_accuracy:.4f}")
print(f"Test Loss: {test_loss:.4f}")

# Save model
model.save('mnist_model.h5')
print("\nModel saved as mnist_model.h5")

# Make predictions on sample
sample_predictions = model.predict(X_test[:5])
print("\nSample Predictions:")
for i, pred in enumerate(sample_predictions):
      print(f"Image {i}: Predicted digit = {np.argmax(pred)}, Confidence = {np.max(pred):.4f}")
