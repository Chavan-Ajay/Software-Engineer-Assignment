import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os
import cv2  # OpenCV

# Set random seeds for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

MODEL_PATH = 'mnist_cnn_model.h5'

def load_and_preprocess_data():
    """Load MNIST, normalize, and reshape for CNN."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # Normalize to [0,1]
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    # Add channel dimension (28,28,1)
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    # One-hot encode labels
    y_train = keras.utils.to_categorical(y_train, 10)
    y_test = keras.utils.to_categorical(y_test, 10)

    return (x_train, y_train), (x_test, y_test)

def build_model():
    """Create a simple CNN model."""
    model = keras.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
        layers.MaxPooling2D((2,2)),
        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D((2,2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def train_model(model, x_train, y_train, x_test, y_test, epochs=5):
    """Train the model and print test accuracy."""
    history = model.fit(x_train, y_train,
                        batch_size=128,
                        epochs=epochs,
                        validation_data=(x_test, y_test),
                        verbose=1)
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f'Test accuracy: {test_acc:.4f}')
    return history

def predict_sample(model, x_test, y_test, sample_index=0):
    """Predict and display a single test image using matplotlib."""
    sample_image = x_test[sample_index]
    true_label = np.argmax(y_test[sample_index])

    prediction = model.predict(np.expand_dims(sample_image, axis=0))
    predicted_label = np.argmax(prediction)
    confidence = np.max(prediction)

    # Show the image with matplotlib
    plt.imshow(sample_image.squeeze(), cmap='gray')
    plt.title(f'True label: {true_label}\nPredicted: {predicted_label} (Confidence: {confidence:.2f})')
    plt.axis('off')
    plt.show()

    print(f'Sample image index {sample_index}:')
    print(f'True label: {true_label}')
    print(f'Predicted label: {predicted_label} with confidence {confidence:.4f}')
    return predicted_label, confidence

def preprocess_custom_image(image_path):
    """
    Load an image with OpenCV, preprocess it to match MNIST format.
    Assumes the image contains a single digit on a contrasting background.
    """
    # Read image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # Optional: invert if the digit is black on white (MNIST is white on black)
    # We'll assume the digit is dark on light background; if not, user can invert.
    # Simple heuristic: if mean pixel > 127, invert (light background)
    if np.mean(img) > 127:
        img = cv2.bitwise_not(img)

    # Resize to 28x28
    img_resized = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)

    # Normalize to [0,1]
    img_normalized = img_resized.astype('float32') / 255.0

    # Add batch and channel dimensions
    img_ready = np.expand_dims(img_normalized, axis=-1)  # (28,28,1)
    img_ready = np.expand_dims(img_ready, axis=0)        # (1,28,28,1)

    return img_ready, img_resized

def predict_custom_image(model, image_path):
    """Predict digit from a custom image file using OpenCV preprocessing."""
    img_ready, img_resized = preprocess_custom_image(image_path)

    prediction = model.predict(img_ready)
    predicted_label = np.argmax(prediction)
    confidence = np.max(prediction)

    # Display the preprocessed image using matplotlib (or OpenCV)
    plt.imshow(img_resized, cmap='gray')
    plt.title(f'Custom image: {image_path}\nPredicted: {predicted_label} (Confidence: {confidence:.2f})')
    plt.axis('off')
    plt.show()

    print(f'Custom image {image_path}:')
    print(f'Predicted label: {predicted_label} with confidence {confidence:.4f}')
    return predicted_label, confidence

def main():
    print("Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = load_and_preprocess_data()
    print(f"Training set size: {x_train.shape[0]} images")
    print(f"Test set size: {x_test.shape[0]} images")

    # Load existing model or train a new one
    if os.path.exists(MODEL_PATH):
        print(f"Loading existing model from {MODEL_PATH}")
        model = keras.models.load_model(MODEL_PATH)
    else:
        print("Building and training new model...")
        model = build_model()
        model.summary()
        train_model(model, x_train, y_train, x_test, y_test, epochs=5)
        model.save(MODEL_PATH)
        print(f"Model saved to {MODEL_PATH}")

    # Predict a sample from the test set (using matplotlib)
    sample_index = 0
    predict_sample(model, x_test, y_test, sample_index)

    # Optionally predict a custom image (if provided)
    custom_image_path = input("Enter path to a custom image (or press Enter to skip): ").strip()
    if custom_image_path:
        try:
            predict_custom_image(model, custom_image_path)
        except Exception as e:
            print(f"Error processing custom image: {e}")

    # Interactive prediction from test set
    try:
        idx = input("Enter test image index to predict (0-9999) or press Enter to exit: ")
        if idx.strip():
            sample_index = int(idx)
            predict_sample(model, x_test, y_test, sample_index)
    except:
        pass

if __name__ == "__main__":
    main()