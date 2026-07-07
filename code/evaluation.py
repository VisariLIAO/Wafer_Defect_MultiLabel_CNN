"""Evaluation utilities for multi-label wafer defect classification."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def apply_threshold(y_pred_prob, threshold=0.9):
    """Binarise prediction probabilities using a fixed threshold.

    Parameters
    ----------
    y_pred_prob : np.ndarray
        Predicted probabilities with shape ``(N, num_classes)``.
    threshold : float
        Decision threshold.

    Returns
    -------
    np.ndarray
        Binary predictions with the same shape as *y_pred_prob*.
    """
    return (np.asarray(y_pred_prob) >= threshold).astype(int)


def compute_metrics(y_true, y_pred):
    """Compute macro precision, recall, F1, and subset accuracy.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth binary labels ``(N, num_classes)``.
    y_pred : np.ndarray
        Predicted binary labels ``(N, num_classes)``.

    Returns
    -------
    dict
        Dictionary with keys ``precision``, ``recall``, ``f1``, and
        ``subset_accuracy``.
    """
    return {
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "subset_accuracy": accuracy_score(y_true, y_pred),
    }


def per_class_confusion_matrices(y_true, y_pred, labels=None):
    """Compute a confusion matrix for each class independently.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth binary labels ``(N, num_classes)``.
    y_pred : np.ndarray
        Predicted binary labels ``(N, num_classes)``.
    labels : list of str or None
        Optional class names.  If *None*, integer indices are used.

    Returns
    -------
    dict
        Mapping from label name to its 2x2 confusion matrix.
    """
    num_classes = y_true.shape[1]
    if labels is None:
        labels = [str(i) for i in range(num_classes)]

    result = {}
    for i, label in enumerate(labels):
        result[label] = confusion_matrix(y_true[:, i], y_pred[:, i])
    return result


def decode_labels(one_hot, label_names):
    """Convert a one-hot vector to a list of label name strings.

    Parameters
    ----------
    one_hot : np.ndarray
        1-D binary array of length ``num_classes``.
    label_names : list of str
        Human-readable names for each class.

    Returns
    -------
    list of str
        Names of the active (``== 1``) classes.
    """
    return [label_names[i] for i, v in enumerate(one_hot) if v == 1]
