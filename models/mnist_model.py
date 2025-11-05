# models/mnist_model.py
import os
import numpy as np
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "saved_models", "mnist_cnn.h5")
CSV_PATH = os.path.join(BASE_DIR, "datasets", "mnist.csv")


class MNISTModel:
    def __init__(self):
        self.model = None

    def load_or_train(self, force_train: bool = False, epochs: int = 5):
        """
        Load existing model from disk or train a new one.
        """
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

        if os.path.exists(MODEL_PATH) and not force_train:
            print(f"Loading existing MNIST model from {MODEL_PATH}")
            self.model = keras.models.load_model(MODEL_PATH)
            return

        print("Initializing models...")
        X_train, X_test, y_train, y_test = self._load_data()

        # Validate non-empty
        if X_train.size == 0 or X_test.size == 0:
            raise ValueError(
                "Loaded dataset is empty after preprocessing. "
                "Check datasets/mnist.csv or allow fallback to keras.datasets.mnist."
            )

        self.model = self._build_model()
        print("Training model... (this may take a few minutes)")
        self.model.fit(X_train, y_train, epochs=epochs, batch_size=128, validation_split=0.1)

        # Evaluate only if non-empty
        if X_test.size != 0 and y_test.size != 0:
            test_loss, test_acc = self.model.evaluate(X_test, y_test, verbose=0)
            print(f"Test loss: {test_loss:.4f}  Test accuracy: {test_acc:.4f}")
        else:
            print("Skipping evaluation because test set is empty.")

        # Save model
        self.model.save(MODEL_PATH)
        print(f"Saved MNIST model to {MODEL_PATH}")

    def _load_data(self):
        """
        Attempt to read CSV at CSV_PATH. Expected CSV format:
            label,pixel0,pixel1,...,pixel783
        If CSV read fails or is empty, fallback to keras.datasets.mnist.

        Returns:
            X_train, X_test, y_train, y_test
            where X_* shapes are (N,28,28,1), dtype float32 in [0,1]
        """
        # Try CSV read
        if os.path.exists(CSV_PATH):
            try:
                print(f"Loading MNIST data from CSV: {CSV_PATH}")
                df = pd.read_csv(CSV_PATH)
                print(f"CSV shape: {df.shape}")
                if df.shape[0] == 0:
                    raise ValueError("CSV present but empty.")
                # If first column is label (>=785 columns total)
                if df.shape[1] >= 785:
                    labels = df.iloc[:, 0].values
                    pixels = df.iloc[:, 1:].values
                elif df.shape[1] == 784:
                    # maybe no label column — cannot proceed
                    raise ValueError("CSV appears to contain only 784 columns (no label).")
                else:
                    raise ValueError(f"Unexpected CSV shape: {df.shape}")

                # Convert and reshape
                pixels = pixels.astype("float32") / 255.0
                n_samples = pixels.shape[0]
                pixels = pixels.reshape((n_samples, 28, 28, 1))
                X_train, X_test, y_train, y_test = train_test_split(
                    pixels, labels, test_size=0.2, random_state=42
                )
                print(f"After split: X_train {X_train.shape}, X_test {X_test.shape}")
                return X_train, X_test, y_train, y_test
            except Exception as e:
                print(f"CSV load failed or malformed: {e}. Falling back to keras.datasets.mnist.")
        else:
            print(f"No CSV found at {CSV_PATH}; falling back to keras.datasets.mnist.")

        # Fallback to Keras builtin MNIST
        try:
            print("Loading MNIST from keras.datasets.mnist (fallback).")
            (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
            x_train = x_train.astype("float32") / 255.0
            x_test = x_test.astype("float32") / 255.0
            x_train = np.expand_dims(x_train, -1)
            x_test = np.expand_dims(x_test, -1)
            # combine and re-split for consistent test_size
            X = np.concatenate([x_train, x_test], axis=0)
            y = np.concatenate([y_train, y_test], axis=0)
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            print(f"Loaded builtin MNIST. After split: X_train {X_train.shape}, X_test {X_test.shape}")
            return X_train, X_test, y_train, y_test
        except Exception as e:
            print("Failed to load keras.datasets.mnist:", e)
            return (np.array([]), np.array([]), np.array([]), np.array([]))

    def _build_model(self):
        model = models.Sequential(
            [
                layers.Input(shape=(28, 28, 1)),
                layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
                layers.MaxPooling2D(pool_size=(2, 2)),
                layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
                layers.MaxPooling2D(pool_size=(2, 2)),
                layers.Flatten(),
                layers.Dense(128, activation="relu"),
                layers.Dropout(0.5),
                layers.Dense(10, activation="softmax"),
            ]
        )
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return model

    def _preprocess_for_predict(self, arr):
        """
        Convert input `arr` to shape (N,28,28,1) dtype float32 normalized to [0,1].

        Accepted input shapes:
          - (784,)            single flattened image
          - (1,784) or (N,784) batch flattened
          - (28,28)           single 2D image
          - (28,28,1)         single 3D image
          - (N,28,28)         batch of 2D images
          - (N,28,28,1)       already correct

        Returns:
            numpy array shape (N,28,28,1), dtype float32
        """
        arr = np.array(arr, dtype="float32")

        # 1D flattened vector -> (1,28,28,1)
        if arr.ndim == 1 and arr.size == 784:
            return arr.reshape((1, 28, 28, 1))

        # 2D flattened batch (N,784) -> (N,28,28,1)
        if arr.ndim == 2 and arr.shape[1] == 784:
            return arr.reshape((arr.shape[0], 28, 28, 1))

        # single 2D (28,28) -> (1,28,28,1)
        if arr.ndim == 2 and arr.shape == (28, 28):
            arr = np.expand_dims(arr, axis=0)  # -> (1,28,28)
            arr = np.expand_dims(arr, axis=-1)  # -> (1,28,28,1)
            return arr

        # single 3D (28,28,1) -> (1,28,28,1)
        if arr.ndim == 3 and arr.shape == (28, 28, 1):
            return np.expand_dims(arr, axis=0)

        # batch of 2D images (N,28,28) -> (N,28,28,1)
        if arr.ndim == 3 and arr.shape[1:] == (28, 28):
            return np.expand_dims(arr, axis=-1)

        # already batch (N,28,28,1)
        if arr.ndim == 4 and arr.shape[1:] == (28, 28, 1):
            return arr

        # Unexpected shape
        raise ValueError(
            f"Unexpected input shape for predict: {arr.shape}. "
            "Expected 784 or (28,28) or (28,28,1) or batches thereof."
        )

    def predict(self, image_array):
        """
        Predict label(s) for given input(s).

        If input is a single image (e.g., shape (28,28) or (784,)), returns:
            (pred_label:int, probs:np.ndarray shape (10,))

        If input is a batch (e.g., (N,28,28) or (N,784)), returns:
            (list_of_ints, probs_array shape (N,10))
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_or_train() first.")

        arr = self._preprocess_for_predict(image_array)

        # Normalize if values appear to be 0-255
        if arr.max() > 1.0:
            arr = arr / 255.0

        probs = self.model.predict(arr)
        preds = np.argmax(probs, axis=1).astype(int)

        # Return single-friendly or batch-friendly depending on input
        if preds.shape[0] == 1:
            return int(preds[0]), probs[0]
        else:
            return preds.tolist(), probs
