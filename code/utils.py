"""
Utility module for Wafer Defect Multi-Label CNN project.

Provides robust, error-handled functions for:
- Data loading and validation
- Model training and prediction
- Evaluation metrics computation
- Visualization (loss/accuracy curves, confusion matrices, sample predictions)
"""

import os
import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class DataLoadError(Exception):
    """Raised when dataset loading or validation fails."""


class ModelError(Exception):
    """Raised when model operations (build, train, predict, save/load) fail."""


class EvaluationError(Exception):
    """Raised when metric computation fails."""


# ---------------------------------------------------------------------------
# Data Loading & Validation
# ---------------------------------------------------------------------------

EXPECTED_IMAGE_SHAPE_SUFFIX = (52, 52)
EXPECTED_NUM_LABELS = 8


def load_wafer_data(filepath: str) -> tuple:
    """Load and validate the wafer map dataset from an .npz file.

    Parameters
    ----------
    filepath : str
        Path to the .npz file containing 'arr_0' (images) and 'arr_1' (labels).

    Returns
    -------
    tuple of (np.ndarray, np.ndarray)
        (X, y) where X has shape (N, 52, 52) and y has shape (N, 8).

    Raises
    ------
    DataLoadError
        If the file does not exist, cannot be read, or contains unexpected data.
    """
    if not os.path.isfile(filepath):
        raise DataLoadError(f"Dataset file not found: {filepath}")

    try:
        data = np.load(filepath, allow_pickle=False)
    except Exception as exc:
        raise DataLoadError(
            f"Failed to load dataset from '{filepath}': {exc}"
        ) from exc

    if "arr_0" not in data or "arr_1" not in data:
        available = list(data.files)
        raise DataLoadError(
            f"Dataset must contain 'arr_0' and 'arr_1'. Found keys: {available}"
        )

    X = data["arr_0"]
    y = data["arr_1"]

    if X.ndim != 3:
        raise DataLoadError(
            f"Expected arr_0 to be 3-D (N, 52, 52), got shape {X.shape}"
        )

    if X.shape[1:] != EXPECTED_IMAGE_SHAPE_SUFFIX:
        raise DataLoadError(
            f"Expected image dimensions (52, 52), got {X.shape[1:]}"
        )

    if y.ndim != 2:
        raise DataLoadError(
            f"Expected arr_1 to be 2-D (N, num_labels), got shape {y.shape}"
        )

    if y.shape[1] != EXPECTED_NUM_LABELS:
        raise DataLoadError(
            f"Expected {EXPECTED_NUM_LABELS} label columns, got {y.shape[1]}"
        )

    if X.shape[0] != y.shape[0]:
        raise DataLoadError(
            f"Sample count mismatch: images={X.shape[0]}, labels={y.shape[0]}"
        )

    if X.shape[0] == 0:
        raise DataLoadError("Dataset is empty (0 samples).")

    logger.info("Loaded dataset: X=%s, y=%s", X.shape, y.shape)
    return X, y


def prepare_data_for_cnn(X: np.ndarray) -> np.ndarray:
    """Add channel dimension for CNN input.

    Parameters
    ----------
    X : np.ndarray
        Image array of shape (N, H, W).

    Returns
    -------
    np.ndarray
        Array of shape (N, H, W, 1).

    Raises
    ------
    DataLoadError
        If input has unexpected dimensions.
    """
    if X.ndim == 4 and X.shape[-1] == 1:
        return X
    if X.ndim != 3:
        raise DataLoadError(
            f"Cannot add channel dimension: expected 3-D array, got {X.ndim}-D"
        )
    return X[..., np.newaxis]


def split_data(X, y, test_size: float = 0.15, random_state: int = 42):
    """Split data into train and validation sets with validation.

    Parameters
    ----------
    X : np.ndarray
    y : np.ndarray
    test_size : float
    random_state : int

    Returns
    -------
    tuple of (X_train, X_val, y_train, y_val)

    Raises
    ------
    DataLoadError
        If parameters are invalid or splitting fails.
    """
    from sklearn.model_selection import train_test_split

    if not 0.0 < test_size < 1.0:
        raise DataLoadError(
            f"test_size must be between 0 and 1 exclusive, got {test_size}"
        )

    n_samples = X.shape[0]
    min_samples = max(2, int(1.0 / min(test_size, 1 - test_size)))
    if n_samples < min_samples:
        raise DataLoadError(
            f"Not enough samples ({n_samples}) for the requested split "
            f"(need at least {min_samples})."
        )

    try:
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
    except Exception as exc:
        raise DataLoadError(f"Data splitting failed: {exc}") from exc

    logger.info(
        "Split: train=%d, val=%d", X_train.shape[0], X_val.shape[0]
    )
    return X_train, X_val, y_train, y_val


# ---------------------------------------------------------------------------
# Model Training
# ---------------------------------------------------------------------------


def train_model(model, X_train, y_train, X_val, y_val, epochs: int = 50,
                batch_size: int = 128, callbacks=None):
    """Train a Keras model with error propagation.

    Parameters
    ----------
    model : tf.keras.Model
    X_train, y_train : training data
    X_val, y_val : validation data
    epochs : int
    batch_size : int
    callbacks : list or None

    Returns
    -------
    tf.keras.callbacks.History

    Raises
    ------
    ModelError
        If training fails for any reason (OOM, shape mismatch, NaN loss, etc.).
    """
    import tensorflow as tf

    if epochs <= 0:
        raise ModelError(f"epochs must be positive, got {epochs}")
    if batch_size <= 0:
        raise ModelError(f"batch_size must be positive, got {batch_size}")

    # Add a NaN-termination callback to avoid silent NaN propagation
    nan_callback = tf.keras.callbacks.TerminateOnNaN()
    all_callbacks = [nan_callback] + (callbacks or [])

    try:
        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_val, y_val),
            callbacks=all_callbacks,
        )
    except Exception as exc:
        raise ModelError(f"Model training failed: {exc}") from exc

    # Check if training was terminated early due to NaN
    final_loss = history.history.get("loss", [None])[-1]
    if final_loss is not None and (np.isnan(final_loss) or np.isinf(final_loss)):
        raise ModelError(
            "Training produced NaN/Inf loss. Consider reducing the learning rate "
            "or checking the data for anomalies."
        )

    return history


def train_model_with_generator(model, train_generator, val_generator,
                               epochs: int = 50, callbacks=None):
    """Train a Keras model using data generators with error propagation.

    Parameters
    ----------
    model : tf.keras.Model
    train_generator : data generator
    val_generator : data generator
    epochs : int
    callbacks : list or None

    Returns
    -------
    tf.keras.callbacks.History

    Raises
    ------
    ModelError
        If training fails.
    """
    import tensorflow as tf

    if epochs <= 0:
        raise ModelError(f"epochs must be positive, got {epochs}")

    nan_callback = tf.keras.callbacks.TerminateOnNaN()
    all_callbacks = [nan_callback] + (callbacks or [])

    try:
        history = model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=all_callbacks,
        )
    except Exception as exc:
        raise ModelError(f"Model training with generator failed: {exc}") from exc

    final_loss = history.history.get("loss", [None])[-1]
    if final_loss is not None and (np.isnan(final_loss) or np.isinf(final_loss)):
        raise ModelError(
            "Training produced NaN/Inf loss. Consider reducing the learning rate "
            "or checking the data for anomalies."
        )

    return history


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------


def predict_with_threshold(model, X, threshold: float = 0.9) -> tuple:
    """Run model prediction and apply threshold.

    Parameters
    ----------
    model : tf.keras.Model
    X : np.ndarray
        Input data.
    threshold : float
        Classification threshold (0, 1).

    Returns
    -------
    tuple of (y_pred_prob, y_pred)
        Raw probabilities and thresholded binary predictions.

    Raises
    ------
    ModelError
        If prediction fails or produces invalid outputs.
    """
    if not 0.0 < threshold < 1.0:
        raise ModelError(
            f"threshold must be between 0 and 1 exclusive, got {threshold}"
        )

    try:
        y_pred_prob = model.predict(X)
    except Exception as exc:
        raise ModelError(f"Model prediction failed: {exc}") from exc

    if np.any(np.isnan(y_pred_prob)):
        raise ModelError(
            "Model produced NaN predictions. The model may not have "
            "converged properly during training."
        )

    if np.any(np.isinf(y_pred_prob)):
        raise ModelError(
            "Model produced Inf predictions. Check for numerical instability."
        )

    y_pred = (y_pred_prob >= threshold).astype(int)
    return y_pred_prob, y_pred


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute multi-label classification metrics.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth binary labels (N, num_classes).
    y_pred : np.ndarray
        Predicted binary labels (N, num_classes).

    Returns
    -------
    dict with keys: macro_precision, macro_recall, macro_f1, subset_accuracy

    Raises
    ------
    EvaluationError
        If inputs are invalid or metric computation fails.
    """
    from sklearn.metrics import (
        precision_score, recall_score, f1_score, accuracy_score
    )

    if y_true.shape != y_pred.shape:
        raise EvaluationError(
            f"Shape mismatch: y_true={y_true.shape}, y_pred={y_pred.shape}"
        )

    if y_true.ndim != 2:
        raise EvaluationError(
            f"Expected 2-D arrays, got y_true.ndim={y_true.ndim}"
        )

    if y_true.shape[0] == 0:
        raise EvaluationError("Cannot evaluate on zero samples.")

    try:
        metrics = {
            "macro_precision": precision_score(
                y_true, y_pred, average="macro", zero_division=0
            ),
            "macro_recall": recall_score(
                y_true, y_pred, average="macro", zero_division=0
            ),
            "macro_f1": f1_score(
                y_true, y_pred, average="macro", zero_division=0
            ),
            "subset_accuracy": accuracy_score(y_true, y_pred),
        }
    except Exception as exc:
        raise EvaluationError(f"Metric computation failed: {exc}") from exc

    return metrics


def print_metrics(metrics: dict, threshold: float = 0.9) -> None:
    """Print evaluation metrics in a formatted way."""
    print(f"\nEvaluation Results (Threshold = {threshold})")
    print(f"Macro Precision: {metrics['macro_precision']:.4f}")
    print(f"Macro Recall:    {metrics['macro_recall']:.4f}")
    print(f"Macro F1-score:  {metrics['macro_f1']:.4f}")
    print(f"Subset Accuracy: {metrics['subset_accuracy']:.4f}")


# ---------------------------------------------------------------------------
# Model Save/Load
# ---------------------------------------------------------------------------


def save_model(model, filepath: str) -> None:
    """Save a Keras model with error handling.

    Parameters
    ----------
    model : tf.keras.Model
    filepath : str
        Destination path (e.g., 'best_model.h5' or 'model_dir/').

    Raises
    ------
    ModelError
        If saving fails (permission denied, disk full, etc.).
    """
    directory = os.path.dirname(filepath)
    if directory and not os.path.isdir(directory):
        try:
            os.makedirs(directory, exist_ok=True)
        except OSError as exc:
            raise ModelError(
                f"Cannot create directory '{directory}': {exc}"
            ) from exc

    try:
        model.save(filepath)
    except Exception as exc:
        raise ModelError(f"Failed to save model to '{filepath}': {exc}") from exc

    logger.info("Model saved to %s", filepath)


def load_saved_model(filepath: str):
    """Load a saved Keras model with error handling.

    Parameters
    ----------
    filepath : str
        Path to the saved model.

    Returns
    -------
    tf.keras.Model

    Raises
    ------
    ModelError
        If the file does not exist or loading fails.
    """
    from tensorflow.keras.models import load_model

    if not os.path.exists(filepath):
        raise ModelError(f"Model file not found: {filepath}")

    try:
        model = load_model(filepath)
    except Exception as exc:
        raise ModelError(
            f"Failed to load model from '{filepath}': {exc}"
        ) from exc

    logger.info("Model loaded from %s", filepath)
    return model


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def plot_training_history(history, save_path: Optional[str] = None) -> None:
    """Plot loss and accuracy curves from training history.

    Parameters
    ----------
    history : tf.keras.callbacks.History
        Training history object.
    save_path : str or None
        If provided, save the figure to this path instead of showing.

    Raises
    ------
    ModelError
        If history object is missing expected keys.
    """
    import matplotlib.pyplot as plt

    hist = history.history

    required_keys = {"loss", "val_loss", "accuracy", "val_accuracy"}
    missing = required_keys - set(hist.keys())
    if missing:
        raise ModelError(
            f"Training history is missing keys: {missing}. "
            f"Available: {list(hist.keys())}"
        )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(hist["loss"], label="Train Loss", marker="o")
    axes[0].plot(hist["val_loss"], label="Val Loss", marker="o")
    axes[0].set_title("Loss Over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Binary Crossentropy")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(hist["accuracy"], label="Train Accuracy", marker="o")
    axes[1].plot(hist["val_accuracy"], label="Val Accuracy", marker="o")
    axes[1].set_title("Accuracy Over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()

    if save_path:
        _save_figure(fig, save_path)
    else:
        plt.show()

    plt.close(fig)


def plot_confusion_matrices(y_true, y_pred, labels, save_dir: Optional[str] = None):
    """Plot per-class confusion matrices.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth (N, num_classes).
    y_pred : np.ndarray
        Predictions (N, num_classes).
    labels : list of str
        Class names.
    save_dir : str or None
        Directory to save individual confusion matrix plots.

    Raises
    ------
    EvaluationError
        If inputs are invalid.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    if y_true.shape != y_pred.shape:
        raise EvaluationError(
            f"Shape mismatch: y_true={y_true.shape}, y_pred={y_pred.shape}"
        )

    num_classes = y_true.shape[1]
    if len(labels) != num_classes:
        raise EvaluationError(
            f"Number of labels ({len(labels)}) != number of classes ({num_classes})"
        )

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    for i, label in enumerate(labels):
        cm = confusion_matrix(y_true[:, i], y_pred[:, i])

        fig, ax = plt.subplots(figsize=(3, 3))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["0", "1"], yticklabels=["0", "1"], ax=ax
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Confusion Matrix - {label}")
        plt.tight_layout()

        if save_dir:
            path = os.path.join(save_dir, f"confusion_matrix_{label}.png")
            _save_figure(fig, path)
        else:
            plt.show()

        plt.close(fig)


def _save_figure(fig, filepath: str) -> None:
    """Save a matplotlib figure with error handling."""
    directory = os.path.dirname(filepath)
    if directory:
        os.makedirs(directory, exist_ok=True)

    try:
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
    except Exception as exc:
        raise ModelError(
            f"Failed to save figure to '{filepath}': {exc}"
        ) from exc

    logger.info("Figure saved to %s", filepath)
