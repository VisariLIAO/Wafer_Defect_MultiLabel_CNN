"""Model architecture builders for wafer defect multi-label classification."""

import tensorflow as tf
from tensorflow.keras import layers, Input, Model
from tensorflow.keras.layers import BatchNormalization, LeakyReLU, Concatenate


def build_cnn_mlp_model(
    input_shape=(52, 52, 1),
    num_classes=8,
    cnn_filters=(64, 128, 256),
    mlp_units=(512, 256),
    fusion_units=256,
    dropout_rate=0.5,
    l2_reg=0.001,
    leaky_alpha=0.1,
    learning_rate=1e-3,
):
    """Build the hybrid CNN + MLP model used in model10 / model11.

    Parameters
    ----------
    input_shape : tuple
        Shape of a single input image, e.g. ``(52, 52, 1)``.
    num_classes : int
        Number of output labels (defect types).
    cnn_filters : tuple of int
        Number of filters for each convolutional block.
    mlp_units : tuple of int
        Number of units for each MLP dense layer.
    fusion_units : int
        Number of units in the fusion dense layer.
    dropout_rate : float
        Dropout rate applied after CNN and fusion layers.
    l2_reg : float
        L2 regularization factor for the CNN dense layer.
    leaky_alpha : float
        Negative slope for ``LeakyReLU``.
    learning_rate : float
        Initial learning rate for the Adam optimiser.

    Returns
    -------
    tensorflow.keras.Model
        Compiled Keras model ready for training.
    """
    input_layer = Input(shape=input_shape)

    # --- CNN branch ---
    cnn = input_layer
    for n_filters in cnn_filters:
        cnn = layers.Conv2D(n_filters, (3, 3), padding="same")(cnn)
        cnn = BatchNormalization()(cnn)
        cnn = LeakyReLU(negative_slope=leaky_alpha)(cnn)
        cnn = layers.MaxPooling2D(2, 2)(cnn)

    cnn = layers.Flatten()(cnn)
    cnn = layers.Dense(
        fusion_units, kernel_regularizer=tf.keras.regularizers.l2(l2_reg)
    )(cnn)
    cnn = BatchNormalization()(cnn)
    cnn = LeakyReLU(negative_slope=leaky_alpha)(cnn)
    cnn = layers.Dropout(dropout_rate)(cnn)

    # --- MLP branch ---
    mlp = layers.Flatten()(input_layer)
    for units in mlp_units:
        mlp = layers.Dense(units)(mlp)
        mlp = LeakyReLU(negative_slope=leaky_alpha)(mlp)

    # --- Fusion ---
    merged = Concatenate()([cnn, mlp])
    merged = layers.Dense(fusion_units)(merged)
    merged = LeakyReLU(negative_slope=leaky_alpha)(merged)
    merged = layers.Dropout(dropout_rate)(merged)
    output = layers.Dense(num_classes, activation="sigmoid")(merged)

    model = Model(inputs=input_layer, outputs=output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_callbacks(patience_early=8, patience_lr=2, lr_factor=0.5, min_lr=1e-6):
    """Return standard training callbacks.

    Parameters
    ----------
    patience_early : int
        ``EarlyStopping`` patience (epochs).
    patience_lr : int
        ``ReduceLROnPlateau`` patience.
    lr_factor : float
        Factor by which the learning rate is reduced.
    min_lr : float
        Lower bound on learning rate.

    Returns
    -------
    list
        List of Keras callbacks.
    """
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

    early_stop = EarlyStopping(
        monitor="val_loss", patience=patience_early, restore_best_weights=True
    )
    lr_scheduler = ReduceLROnPlateau(
        monitor="val_loss", factor=lr_factor, patience=patience_lr,
        min_lr=min_lr, verbose=1,
    )
    return [early_stop, lr_scheduler]
