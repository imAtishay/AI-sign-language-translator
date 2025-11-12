"""
CNN Model Training Script for Sign Language Recognition
Trains a convolutional neural network to classify sign language gestures (A-Z)
"""
import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import matplotlib.pyplot as plt
import pandas as pd
from utils import preprocess_image


def load_data(data_dir="data", img_size=(64, 64)):
    """
    Load training images and labels from the data directory.
    
    Args:
        data_dir: Directory containing alphabet folders (A-Z)
        img_size: Target image size (width, height)
    
    Returns:
        X: Array of preprocessed images
        y: Array of labels (alphabet letters)
    """
    images = []
    labels = []
    
    # Get all alphabet directories
    alphabets = [chr(i) for i in range(ord('A'), ord('Z') + 1)]
    
    print("Loading training data...")
    
    for alphabet in alphabets:
        alphabet_dir = os.path.join(data_dir, alphabet)
        
        if not os.path.exists(alphabet_dir):
            print(f"Warning: Directory {alphabet_dir} does not exist. Skipping...")
            continue
        
        # Get all image files in the directory
        image_files = [f for f in os.listdir(alphabet_dir) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        print(f"Loading {len(image_files)} images for alphabet '{alphabet}'...")
        
        for img_file in image_files:
            img_path = os.path.join(alphabet_dir, img_file)
            
            try:
                # Read image
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                
                if img is None:
                    continue
                
                # Preprocess image
                img = preprocess_image(img)
                
                images.append(img)
                labels.append(alphabet)
            
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
                continue
    
    # Convert to numpy arrays
    X = np.array(images)
    y = np.array(labels)
    
    print(f"\nTotal images loaded: {len(X)}")
    print(f"Image shape: {X[0].shape}")
    print(f"Number of classes: {len(np.unique(y))}")
    
    return X, y


def create_model(input_shape=(64, 64, 1), num_classes=26):
    """
    Create and compile a CNN model for sign language recognition.
    
    Args:
        input_shape: Shape of input images (height, width, channels)
        num_classes: Number of output classes (26 for A-Z)
    
    Returns:
        model: Compiled Keras model
    """
    model = keras.Sequential([
        # First Convolutional Block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.BatchNormalization(),
        
        # Second Convolutional Block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.BatchNormalization(),
        
        # Third Convolutional Block
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.BatchNormalization(),
        
        # Fourth Convolutional Block
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Flatten and Dense Layers
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        
        # Output Layer
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def plot_training_history(history):
    """
    Plot training accuracy and loss curves.
    
    Args:
        history: Training history object from model.fit()
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Training Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    print("\nTraining history plot saved as 'training_history.png'")
    plt.show()


def train_model():
    """
    Main training function
    """
    print("="*60)
    print("SIGN LANGUAGE RECOGNITION - MODEL TRAINING")
    print("="*60)
    
    # Load data
    X, y = load_data()
    
    if len(X) == 0:
        print("\nError: No training data found!")
        print("Please run 'python collect_data.py' first to collect training images.")
        return
    
    # Create models directory (needed before saving label encoder)
    os.makedirs('models', exist_ok=True)
    
    # Encode labels to integers
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Save label encoder for inference
    import pickle
    with open('models/label_encoder.pkl', 'wb') as f:
        pickle.dump(label_encoder, f)
    print("\nLabel encoder saved to 'models/label_encoder.pkl'")
    
    # Split data into training and validation sets
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    print(f"\nTraining samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    
    # Create model
    print("\nCreating CNN model...")
    model = create_model(input_shape=X[0].shape, num_classes=26)
    
    # Display model summary
    model.summary()
    
    # Setup callbacks
    checkpoint = ModelCheckpoint(
        'models/sign_language_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stopping = EarlyStopping(
        monitor='val_accuracy',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )
    
    # Training parameters
    BATCH_SIZE = 32
    EPOCHS = 50
    
    print(f"\nStarting training...")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print("-"*60)
    
    # Train model
    history = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=[checkpoint, early_stopping],
        verbose=1
    )
    
    # Evaluate on validation set
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)
    print(f"Validation Accuracy: {val_accuracy*100:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")
    
    # Plot training history
    plot_training_history(history)
    
    # Save final model (even if not best, for reference)
    model.save('models/sign_language_model_final.h5')
    print("\nFinal model saved to 'models/sign_language_model_final.h5'")
    print("\nBest model saved to 'models/sign_language_model.h5'")
    print("\nTraining completed! You can now run 'python recognize.py' for real-time recognition.")


if __name__ == "__main__":
    # Suppress TensorFlow warnings (optional)
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    train_model()


