"""Shared utilities for the Wafer Defect multi-label CNN notebook.

This module collects the code patterns that were duplicated across the many
model iterations (model_1 ... model_11) in ``wafer_finish_clear.ipynb``:

* reproducible seed setup,
* dataset loading / reshaping / train-validation splitting,
* the CNN + MLP dual-branch model architecture (used verbatim by
  model_10, model_11 and model_test),
* the sequential CNN builders,
* the standard training callbacks,
* multi-label evaluation (macro precision / recall / F1 + subset accuracy),
* the loss / accuracy history plots.

Heavy imports (TensorFlow / Keras) are done lazily inside the functions that
need them so that the light-weight helpers (seeding, evaluation, plotting) can
be imported without pulling in TensorFlow.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

# Default configuration shared across every experiment in the notebook.
SEED = 42
TEST_SIZE = 0.15
THRESHOLD = 0.9
INPUT_SHAPE = (52, 52, 1)
NUM_CLASSES = 8

# Human readable defect names for the 8 multi-label targets (arr_1).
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


def set_seed(seed: int = SEED) -> None:
    """Seed ``numpy``, ``random`` and TensorFlow for reproducible runs."""
    import random

    import tensorflow as tf

    np.random.seed(seed)
    tf.random.set_seed(seed)
    random.seed(seed)


def load_and_split_data(
    source,
    *,
    add_channel: bool = True,
    to_rgb: bool = False,
    as_float32: bool = False,
    test_size: float = TEST_SIZE,
    seed: int = SEED,
):
    """Load the wafer dataset and split it into train/validation sets.

    Parameters
    ----------
    source:
        Either a path to ``Wafer_Map_Datasets.npz`` or an already-loaded
        mapping (e.g. the object returned by :func:`numpy.load`). Expects
        ``arr_0`` images and ``arr_1`` multi-label targets.
    add_channel:
        Append a trailing channel dimension -> ``(N, 52, 52, 1)`` for CNNs.
    to_rgb:
        Repeat the single channel 3 times -> ``(N, 52, 52, 3)`` (e.g. for
        pretrained VGG16). Takes precedence over ``add_channel``.
    as_float32:
        Cast the images to ``float32``.
    test_size, seed:
        Passed through to :func:`sklearn.model_selection.train_test_split`.

    Returns
    -------
    ``(X_train, X_val, y_train, y_val)``
    """
    from sklearn.model_selection import train_test_split

    data = np.load(source) if isinstance(source, str) else source
    X = data["arr_0"]
    y = data["arr_1"]

    if as_float32:
        X = X.astype("float32")

    if to_rgb:
        X = np.repeat(X[..., np.newaxis], 3, axis=-1)
    elif add_channel:
        X = X[..., np.newaxis]

    return train_test_split(X, y, test_size=test_size, random_state=seed)


def make_callbacks(
    *,
    early_stopping_patience: int = 8,
    lr_factor: float = 0.5,
    lr_patience: int = 2,
    min_lr: float = 1e-6,
    monitor: str = "val_loss",
    print_lr_model=None,
    checkpoint_path: Optional[str] = None,
):
    """Build the training callbacks shared across the experiments.

    Always returns an ``EarlyStopping`` and a ``ReduceLROnPlateau`` callback.
    Optionally adds a per-epoch learning-rate printer (when ``print_lr_model``
    is given) and a ``ModelCheckpoint`` (when ``checkpoint_path`` is given).
    """
    from tensorflow.keras.callbacks import (
        EarlyStopping,
        LambdaCallback,
        ModelCheckpoint,
        ReduceLROnPlateau,
    )

    callbacks = [
        EarlyStopping(
            monitor=monitor,
            patience=early_stopping_patience,
            restore_best_weights=True,
        ),
        ReduceLROnPlateau(
            monitor=monitor,
            factor=lr_factor,
            patience=lr_patience,
            min_lr=min_lr,
            verbose=1,
        ),
    ]

    if print_lr_model is not None:
        import tensorflow as tf

        def _lr_printer(epoch, logs):
            lr = float(tf.keras.backend.get_value(print_lr_model.optimizer.learning_rate))
            print(f"Epoch {epoch + 1}: learning rate = {lr:.6f}")

        callbacks.append(LambdaCallback(on_epoch_end=_lr_printer))

    if checkpoint_path is not None:
        callbacks.append(
            ModelCheckpoint(checkpoint_path, monitor=monitor, save_best_only=True)
        )

    return callbacks


def _conv_block(x, filters, *, alpha: float = 0.1):
    """Conv2D -> BatchNormalization -> LeakyReLU -> MaxPooling2D block."""
    from tensorflow.keras import layers

    x = layers.Conv2D(filters, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=alpha)(x)
    x = layers.MaxPooling2D(2, 2)(x)
    return x


def build_cnn_mlp_model(
    *,
    input_shape: Sequence[int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
    conv_filters: Sequence[int] = (64, 128, 256),
    cnn_dense_units: int = 256,
    mlp_units: Sequence[int] = (512, 256),
    fusion_units: int = 256,
    dropout: float = 0.5,
    l2: float = 0.001,
    learning_rate: float = 1e-3,
    alpha: float = 0.1,
):
    """Build and compile the CNN + MLP dual-branch fusion model.

    This is the architecture used verbatim by model_10, model_11 and
    model_test in the original notebook.
    """
    import tensorflow as tf
    from tensorflow.keras import Input, Model, layers
    from tensorflow.keras.layers import Concatenate

    input_layer = Input(shape=tuple(input_shape))

    # CNN branch.
    cnn = input_layer
    for filters in conv_filters:
        cnn = _conv_block(cnn, filters, alpha=alpha)
    cnn = layers.Flatten()(cnn)
    cnn = layers.Dense(cnn_dense_units, kernel_regularizer=tf.keras.regularizers.l2(l2))(cnn)
    cnn = layers.BatchNormalization()(cnn)
    cnn = layers.LeakyReLU(alpha=alpha)(cnn)
    cnn = layers.Dropout(dropout)(cnn)

    # MLP branch.
    mlp = layers.Flatten()(input_layer)
    for units in mlp_units:
        mlp = layers.Dense(units)(mlp)
        mlp = layers.LeakyReLU(alpha=alpha)(mlp)

    # Fusion.
    merged = Concatenate()([cnn, mlp])
    merged = layers.Dense(fusion_units)(merged)
    merged = layers.LeakyReLU(alpha=alpha)(merged)
    merged = layers.Dropout(dropout)(merged)
    output = layers.Dense(num_classes, activation="sigmoid")(merged)

    model = Model(inputs=input_layer, outputs=output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_sequential_cnn(
    *,
    input_shape: Sequence[int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
    conv_filters: Sequence[int] = (64, 128, 256),
    dense_units: int = 256,
    dropout: float = 0.5,
    l2: Optional[float] = 0.001,
    learning_rate: float = 1e-3,
    alpha: float = 0.1,
):
    """Build and compile the sequential BatchNorm + LeakyReLU CNN.

    Covers the model_4_upgraded / model_8 style architectures and the
    ``create_model_9_variant*`` ensemble members (vary via ``conv_filters``,
    ``dense_units`` and ``dropout``).
    """
    import tensorflow as tf
    from tensorflow.keras import layers, models

    model = models.Sequential()
    model.add(layers.Input(shape=tuple(input_shape)))
    for filters in conv_filters:
        model.add(layers.Conv2D(filters, (3, 3), padding="same"))
        model.add(layers.BatchNormalization())
        model.add(layers.LeakyReLU(alpha=alpha))
        model.add(layers.MaxPooling2D(2, 2))

    model.add(layers.Flatten())
    regularizer = tf.keras.regularizers.l2(l2) if l2 else None
    model.add(layers.Dense(dense_units, kernel_regularizer=regularizer))
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU(alpha=alpha))
    model.add(layers.Dropout(dropout))
    model.add(layers.Dense(num_classes, activation="sigmoid"))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def evaluate_multilabel(
    y_true,
    y_pred_prob,
    *,
    threshold: float = THRESHOLD,
    title: Optional[str] = None,
    verbose: bool = True,
):
    """Compute macro precision/recall/F1 and subset accuracy for multi-label.

    Thresholds ``y_pred_prob`` at ``threshold``, computes the standard metrics
    and (optionally) prints them in the same format used throughout the
    notebook. Returns a dict of the four metrics.
    """
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
    )

    y_pred = (np.asarray(y_pred_prob) >= threshold).astype(int)

    metrics = {
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "subset_accuracy": accuracy_score(y_true, y_pred),
    }

    if verbose:
        if title:
            print(f"\n📊 {title}（Threshold = {threshold}）")
        print(f"Macro Precision: {metrics['macro_precision']:.4f}")
        print(f"Macro Recall:    {metrics['macro_recall']:.4f}")
        print(f"Macro F1-score:  {metrics['macro_f1']:.4f}")
        print(f"Subset Accuracy: {metrics['subset_accuracy']:.4f}")

    return metrics


def plot_history(history, *, markers: bool = True, figsize=(12, 5)):
    """Plot training/validation loss and accuracy curves side by side.

    Accepts a Keras ``History`` object or its ``.history`` dict.
    """
    import matplotlib.pyplot as plt

    hist = getattr(history, "history", history)
    marker = "o" if markers else None

    plt.figure(figsize=figsize)

    plt.subplot(1, 2, 1)
    plt.plot(hist["loss"], label="Train Loss", marker=marker)
    plt.plot(hist["val_loss"], label="Val Loss", marker=marker)
    plt.title("Loss Over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Binary Crossentropy")
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(hist["accuracy"], label="Train Accuracy", marker=marker)
    plt.plot(hist["val_accuracy"], label="Val Accuracy", marker=marker)
    plt.title("Accuracy Over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.show()
