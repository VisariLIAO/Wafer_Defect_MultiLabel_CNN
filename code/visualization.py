"""Visualization helpers for wafer defect classification results."""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from evaluation import decode_labels


def plot_confusion_matrix(cm, label_name, save_path=None):
    """Plot a single 2x2 confusion matrix heatmap.

    Parameters
    ----------
    cm : np.ndarray
        2x2 confusion matrix.
    label_name : str
        Name of the defect class.
    save_path : str or None
        If provided, save the figure to this path.

    Returns
    -------
    matplotlib.figure.Figure
        The created figure.
    """
    fig, ax = plt.subplots(figsize=(3, 3))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["0", "1"],
        yticklabels=["0", "1"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix - {label_name}")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig


def plot_training_curves(history_dict, save_path=None):
    """Plot training/validation loss and accuracy curves.

    Parameters
    ----------
    history_dict : dict
        Keras ``history.history`` dictionary containing ``loss``,
        ``val_loss``, ``accuracy``, and ``val_accuracy`` keys.
    save_path : str or None
        If provided, save the figure to this path.

    Returns
    -------
    matplotlib.figure.Figure
        The created figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(history_dict["loss"], label="Train Loss", marker="o")
    axes[0].plot(history_dict["val_loss"], label="Val Loss", marker="o")
    axes[0].set_title("Loss Over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Binary Crossentropy")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(history_dict["accuracy"], label="Train Accuracy", marker="o")
    axes[1].plot(history_dict["val_accuracy"], label="Val Accuracy", marker="o")
    axes[1].set_title("Accuracy Over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig


def visualize_prediction(index, X, y_true, y_pred, labels, save_dir="assets"):
    """Render a single wafer map with true/predicted labels and save it.

    Parameters
    ----------
    index : int
        Sample index.
    X : np.ndarray
        Images array (may have channel dim).
    y_true : np.ndarray
        Ground-truth labels ``(N, num_classes)``.
    y_pred : np.ndarray
        Predicted labels ``(N, num_classes)``.
    labels : list of str
        Label names.
    save_dir : str
        Directory to save the figure.

    Returns
    -------
    tuple
        ``(filename, true_labels_list, pred_labels_list)``
    """
    os.makedirs(save_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(3, 3))
    img = X[index]
    if img.ndim == 3:
        img = img[:, :, 0]
    ax.imshow(img, cmap="gray")
    ax.axis("off")

    true_labels = decode_labels(y_true[index], labels)
    pred_labels = decode_labels(y_pred[index], labels)

    ax.set_title(
        f"True: {', '.join(true_labels)}\nPred: {', '.join(pred_labels)}",
        fontsize=8,
    )

    fname = f"sample_{index}.png"
    save_path = os.path.join(save_dir, fname)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)

    return fname, true_labels, pred_labels
