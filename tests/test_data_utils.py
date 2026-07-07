"""Unit tests for code/data_utils.py."""

import numpy as np
import pytest

import data_utils


class TestLoadWaferData:
    def test_returns_two_arrays(self, tmp_npz):
        X, y = data_utils.load_wafer_data(tmp_npz)
        assert isinstance(X, np.ndarray)
        assert isinstance(y, np.ndarray)

    def test_shapes(self, tmp_npz):
        X, y = data_utils.load_wafer_data(tmp_npz)
        assert X.shape == (30, 52, 52)
        assert y.shape == (30, 8)

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            data_utils.load_wafer_data("/nonexistent/path.npz")


class TestPreprocessImages:
    def test_adds_channel_dim(self, synthetic_images):
        out = data_utils.preprocess_images(synthetic_images)
        assert out.ndim == 4
        assert out.shape == (20, 52, 52, 1)

    def test_idempotent_on_4d(self, synthetic_images_4d):
        out = data_utils.preprocess_images(synthetic_images_4d)
        assert out.shape == synthetic_images_4d.shape
        np.testing.assert_array_equal(out, synthetic_images_4d)

    def test_preserves_values(self, synthetic_images):
        out = data_utils.preprocess_images(synthetic_images)
        np.testing.assert_array_equal(out[:, :, :, 0], synthetic_images)


class TestSplitData:
    def test_default_split_sizes(self, synthetic_images_4d, synthetic_labels):
        X_tr, X_val, y_tr, y_val = data_utils.split_data(
            synthetic_images_4d, synthetic_labels
        )
        total = len(X_tr) + len(X_val)
        assert total == 20
        assert len(X_val) == pytest.approx(20 * 0.15, abs=1)

    def test_custom_test_size(self, synthetic_images_4d, synthetic_labels):
        X_tr, X_val, y_tr, y_val = data_utils.split_data(
            synthetic_images_4d, synthetic_labels, test_size=0.5
        )
        assert len(X_tr) == 10
        assert len(X_val) == 10

    def test_reproducibility(self, synthetic_images_4d, synthetic_labels):
        split1 = data_utils.split_data(
            synthetic_images_4d, synthetic_labels, random_state=7
        )
        split2 = data_utils.split_data(
            synthetic_images_4d, synthetic_labels, random_state=7
        )
        np.testing.assert_array_equal(split1[0], split2[0])
        np.testing.assert_array_equal(split1[1], split2[1])


class TestDefectLabels:
    def test_count(self):
        assert len(data_utils.DEFECT_LABELS) == 8

    def test_known_labels(self):
        assert "Center" in data_utils.DEFECT_LABELS
        assert "Scratch" in data_utils.DEFECT_LABELS


class TestCreateDataGenerators:
    def test_generators_yield_correct_shapes(
        self, synthetic_images_4d, synthetic_labels
    ):
        X_tr, X_val, y_tr, y_val = data_utils.split_data(
            synthetic_images_4d, synthetic_labels
        )
        train_gen, val_gen = data_utils.create_data_generators(
            X_tr, y_tr, X_val, y_val, batch_size=4
        )
        bx, by = next(train_gen)
        assert bx.shape[0] == 4
        assert bx.shape[1:] == (52, 52, 1)
        assert by.shape == (4, 8)

    def test_val_generator_no_augmentation(
        self, synthetic_images_4d, synthetic_labels
    ):
        X_tr, X_val, y_tr, y_val = data_utils.split_data(
            synthetic_images_4d, synthetic_labels
        )
        _, val_gen = data_utils.create_data_generators(
            X_tr, y_tr, X_val, y_val, batch_size=len(X_val)
        )
        bx, _ = next(val_gen)
        # Without augmentation the first batch should match the input
        np.testing.assert_array_almost_equal(bx, X_val, decimal=5)
