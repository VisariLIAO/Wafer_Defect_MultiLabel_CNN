"""Unit tests for code/model_builder.py."""

import numpy as np
import pytest
import tensorflow as tf

import model_builder


class TestBuildCnnMlpModel:
    def test_output_shape(self):
        model = model_builder.build_cnn_mlp_model(
            input_shape=(52, 52, 1), num_classes=8
        )
        assert model.output_shape == (None, 8)

    def test_input_shape(self):
        model = model_builder.build_cnn_mlp_model()
        assert model.input_shape == (None, 52, 52, 1)

    def test_custom_num_classes(self):
        model = model_builder.build_cnn_mlp_model(num_classes=4)
        assert model.output_shape == (None, 4)

    def test_custom_input_shape(self):
        model = model_builder.build_cnn_mlp_model(input_shape=(28, 28, 1))
        assert model.input_shape == (None, 28, 28, 1)

    def test_model_is_compiled(self):
        model = model_builder.build_cnn_mlp_model()
        assert model.optimizer is not None
        assert model.loss is not None

    def test_predict_output_range(self):
        model = model_builder.build_cnn_mlp_model()
        dummy = np.random.rand(2, 52, 52, 1).astype(np.float32)
        preds = model.predict(dummy, verbose=0)
        assert preds.shape == (2, 8)
        assert np.all(preds >= 0) and np.all(preds <= 1)

    def test_custom_filters(self):
        model = model_builder.build_cnn_mlp_model(cnn_filters=(32, 64))
        assert model.output_shape == (None, 8)

    def test_custom_mlp_units(self):
        model = model_builder.build_cnn_mlp_model(mlp_units=(128,))
        assert model.output_shape == (None, 8)

    def test_trainable_parameters_positive(self):
        model = model_builder.build_cnn_mlp_model()
        assert model.count_params() > 0


class TestGetCallbacks:
    def test_returns_list(self):
        cbs = model_builder.get_callbacks()
        assert isinstance(cbs, list)
        assert len(cbs) == 2

    def test_callback_types(self):
        cbs = model_builder.get_callbacks()
        types = {type(cb).__name__ for cb in cbs}
        assert "EarlyStopping" in types
        assert "ReduceLROnPlateau" in types

    def test_custom_patience(self):
        cbs = model_builder.get_callbacks(patience_early=3, patience_lr=1)
        for cb in cbs:
            if type(cb).__name__ == "EarlyStopping":
                assert cb.patience == 3
