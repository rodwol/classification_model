# train_proper.py (updated)
import tensorflow as tf
import numpy as np
import os
from datetime import datetime
import json

print("=" * 60)
print("TRAINING NEW MODEL")
print("=" * 60)

# 1. Create new model directory with timestamp
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
run_dir = f"models/run_{timestamp}"
os.makedirs(run_dir, exist_ok=True)
print(f"Model will be saved to: {run_dir}")

# 2. Build the model
print("\nBuilding model architecture...")
def build_respiratory_model():
    """Model for respiratory sound classification"""
    model = tf.keras.Sequential([
        # Input: Mel-spectrogram (224x224x3 for compatibility)
        tf.keras.layers.Input(shape=(224, 224, 3)),
        
        # First conv block
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.25),
        
        # Second conv block
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.25),
        
        # Third conv block
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.25),
        
        # Flatten and dense layers
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.5),
        
        # Output layer: 4 classes (normal, crackle, wheeze, both)
        tf.keras.layers.Dense(4, activation='softmax')
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# 3. Create the model
model = build_respiratory_model()
print("Model architecture:")
model.summary()

# 4. Create dummy data
print("\nCreating training data...")
num_samples = 200
X_train = np.random.randn(num_samples, 224, 224, 3).astype(np.float32)
# Normalize to [0, 1] range
X_train = (X_train - X_train.min()) / (X_train.max() - X_train.min())

# Create labels: 4 classes
y_train = np.random.choice([0, 1, 2, 3], size=num_samples, p=[0.25, 0.25, 0.25, 0.25])
y_train = tf.keras.utils.to_categorical(y_train, 4)

print(f"Training data shape: {X_train.shape}")
print(f"Training labels shape: {y_train.shape}")

# 5. Train the model
print("\nTraining model...")
history = model.fit(
    X_train, y_train,
    epochs=5,  # Reduced for faster training
    batch_size=16,
    validation_split=0.2,
    verbose=1
)

# 6. Save the model in MULTIPLE formats
print("\nSaving model...")

# Save as Keras format (recommended)
keras_model_path = os.path.join(run_dir, "model.keras")
model.save(keras_model_path)
print(f"✓ Saved as Keras format: model.keras")

# Save as H5 format (legacy, but widely supported)
h5_model_path = os.path.join(run_dir, "model.h5")
model.save(h5_model_path)
print(f"✓ Saved as H5 format: model.h5")

# Save weights only (must end with .weights.h5)
weights_path = os.path.join(run_dir, "model.weights.h5")
model.save_weights(weights_path)
print(f"✓ Saved weights: model.weights.h5")

# Save architecture as JSON
model_json = model.to_json()
with open(os.path.join(run_dir, "model_architecture.json"), "w") as json_file:
    json_file.write(model_json)
print(f"✓ Saved architecture: model_architecture.json")

# Save training history
with open(os.path.join(run_dir, "training_history.json"), "w") as f:
    json.dump(history.history, f, indent=2)
print(f"✓ Saved training history: training_history.json")

# 7. Create a README file
readme_content = f"""Model Training Information
{'=' * 40}
Timestamp: {timestamp}
TensorFlow Version: {tf.__version__}
Model Architecture: CNN for audio classification
Input Shape: (224, 224, 3)
Output Classes: 4 (normal, crackle, wheeze, both)
Training Samples: {num_samples}
Epochs: {len(history.history['accuracy'])}
Final Accuracy: {history.history['accuracy'][-1]:.4f}
Final Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}

Files:
- model.keras: Keras format model (recommended)
- model.h5: HDF5 format model (legacy)
- model.weights.h5: Weights only
- model_architecture.json: Architecture definition
- training_history.json: Training metrics
"""

with open(os.path.join(run_dir, "README.txt"), "w") as f:
    f.write(readme_content)
print(f"✓ Created README.txt")

# 8. Test loading the model
print("\nTesting model loading...")
test_models = [
    ("Keras format", keras_model_path),
    ("H5 format", h5_model_path),
    ("Weights only", weights_path)
]

for format_name, model_path in test_models:
    try:
        if format_name == "Weights only":
            # Load weights into new model
            test_model = build_respiratory_model()
            test_model.load_weights(model_path)
        else:
            # Load complete model
            test_model = tf.keras.models.load_model(model_path)
        
        # Test prediction
        test_input = np.random.randn(1, 224, 224, 3).astype(np.float32)
        prediction = test_model.predict(test_input, verbose=0)
        
        print(f"✓ {format_name}: Loads successfully")
        print(f"  Prediction shape: {prediction.shape}")
        print(f"  Class probabilities: {prediction[0]}")
        
    except Exception as e:
        print(f"✗ {format_name}: Failed to load - {str(e)[:100]}")

print(f"\n{'=' * 60}")
print(f"✓ TRAINING COMPLETE!")
print(f"✓ Model saved to: {run_dir}")
print(f"✓ Total files created: {len(os.listdir(run_dir))}")
print("=" * 60)

# 9. Show directory structure
print(f"\nDirectory structure:")
for file in os.listdir(run_dir):
    file_path = os.path.join(run_dir, file)
    size = os.path.getsize(file_path)
    print(f"  - {file} ({size:,} bytes)")
