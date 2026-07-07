"""Data loading, preprocessing, and augmentation utilities for wafer defect classification."""

import numpy as np
from sklearn.model_selection import train_test_split


# Default defect label names corresponding to the 8 output neurons
DEFECT_LABELS = [
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Near-full",
    "Random",
    "Scratch",
]


def load_wafer_data(path):
    """Load wafer map data from an ``.npz`` file.

    Parameters
    ----------
    path : str
        Path to the ``.npz`` file containing ``arr_0`` (images) and
        ``arr_1`` (labels).

    Returns
    -------
    X : np.ndarray
        Wafer map images with shape ``(N, 52, 52)``.
    y : np.ndarray
        One-hot encoded labels with shape ``(N, 8)``.
    """
    data = np.load(path)
    X = data["arr_0"]
    y = data["arr_1"]
    return X, y


def preprocess_images(X):
    """Add a channel dimension for CNN input.

    Parameters
    ----------
    X : np.ndarray
        Images with shape ``(N, H, W)``.

    Returns
    -------
    np.ndarray
        Images with shape ``(N, H, W, 1)``.
    """
    if X.ndim == 3:
        return X[..., np.newaxis]
    return X


def split_data(X, y, test_size=0.15, random_state=42):
    """Split data into training and validation sets.

    Parameters
    ----------
    X : np.ndarray
        Input features.
    y : np.ndarray
        Labels.
    test_size : float
        Fraction of data to use for validation.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    tuple
        ``(X_train, X_val, y_train, y_val)``
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def create_data_generators(X_train, y_train, X_val, y_val, batch_size=128, seed=42):
    """Create Keras ``ImageDataGenerator`` flows for training and validation.

    Training data is augmented with small rotations, shifts, flips, and zoom.
    Validation data is left unaugmented.

    Parameters
    ----------
    X_train, y_train : np.ndarray
        Training images and labels.
    X_val, y_val : np.ndarray
        Validation images and labels.
    batch_size : int
        Batch size for generators.
    seed : int
        Random seed.

    Returns
    -------
    tuple
        ``(train_generator, val_generator)``
    """
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    train_datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.05,
        height_shift_range=0.05,
        horizontal_flip=True,
        zoom_range=0.05,
    )
    val_datagen = ImageDataGenerator()

    train_generator = train_datagen.flow(
        X_train, y_train, batch_size=batch_size, seed=seed
    )
    val_generator = val_datagen.flow(
        X_val, y_val, batch_size=batch_size, seed=seed
    )
    return train_generator, val_generator
