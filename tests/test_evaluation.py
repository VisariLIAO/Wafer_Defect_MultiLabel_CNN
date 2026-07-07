"""Unit tests for code/evaluation.py."""

import numpy as np
import pytest

import evaluation


class TestApplyThreshold:
    def test_basic(self):
        probs = np.array([[0.1, 0.95], [0.9, 0.89]])
        result = evaluation.apply_threshold(probs, threshold=0.9)
        expected = np.array([[0, 1], [1, 0]])
        np.testing.assert_array_equal(result, expected)

    def test_all_zeros(self):
        probs = np.zeros((3, 4))
        result = evaluation.apply_threshold(probs, threshold=0.5)
        np.testing.assert_array_equal(result, np.zeros((3, 4), dtype=int))

    def test_all_ones(self):
        probs = np.ones((3, 4))
        result = evaluation.apply_threshold(probs, threshold=0.5)
        np.testing.assert_array_equal(result, np.ones((3, 4), dtype=int))

    def test_boundary_included(self):
        probs = np.array([[0.9]])
        result = evaluation.apply_threshold(probs, threshold=0.9)
        assert result[0, 0] == 1

    def test_just_below_boundary(self):
        probs = np.array([[0.8999]])
        result = evaluation.apply_threshold(probs, threshold=0.9)
        assert result[0, 0] == 0

    def test_output_dtype(self):
        probs = np.array([[0.5]])
        result = evaluation.apply_threshold(probs, threshold=0.5)
        assert result.dtype == int


class TestComputeMetrics:
    def test_perfect_predictions(self):
        y = np.array([[1, 0, 1], [0, 1, 0]])
        metrics = evaluation.compute_metrics(y, y)
        assert metrics["precision"] == pytest.approx(1.0)
        assert metrics["recall"] == pytest.approx(1.0)
        assert metrics["f1"] == pytest.approx(1.0)
        assert metrics["subset_accuracy"] == pytest.approx(1.0)

    def test_all_wrong(self):
        y_true = np.array([[1, 0], [0, 1]])
        y_pred = np.array([[0, 1], [1, 0]])
        metrics = evaluation.compute_metrics(y_true, y_pred)
        assert metrics["precision"] == pytest.approx(0.0)
        assert metrics["recall"] == pytest.approx(0.0)

    def test_partial_match(self):
        y_true = np.array([[1, 1, 0], [0, 0, 1]])
        y_pred = np.array([[1, 0, 0], [0, 0, 1]])
        metrics = evaluation.compute_metrics(y_true, y_pred)
        assert 0.0 < metrics["f1"] < 1.0

    def test_returns_dict_keys(self):
        y = np.array([[1, 0]])
        metrics = evaluation.compute_metrics(y, y)
        assert set(metrics.keys()) == {"precision", "recall", "f1", "subset_accuracy"}

    def test_zero_division_safe(self):
        y_true = np.array([[0, 0]])
        y_pred = np.array([[0, 0]])
        metrics = evaluation.compute_metrics(y_true, y_pred)
        # precision_score with zero_division=0 should not raise
        assert isinstance(metrics["precision"], float)


class TestPerClassConfusionMatrices:
    def test_returns_dict(self):
        y_true = np.array([[1, 0], [0, 1], [1, 1]])
        y_pred = np.array([[1, 0], [0, 0], [1, 1]])
        cms = evaluation.per_class_confusion_matrices(y_true, y_pred)
        assert isinstance(cms, dict)
        assert len(cms) == 2

    def test_custom_labels(self):
        y_true = np.array([[1, 0], [0, 1]])
        y_pred = np.array([[1, 0], [0, 1]])
        cms = evaluation.per_class_confusion_matrices(
            y_true, y_pred, labels=["A", "B"]
        )
        assert "A" in cms and "B" in cms

    def test_matrix_shape(self):
        y_true = np.array([[1, 0], [0, 1], [1, 1]])
        y_pred = np.array([[1, 0], [0, 0], [1, 1]])
        cms = evaluation.per_class_confusion_matrices(y_true, y_pred)
        for cm in cms.values():
            assert cm.shape == (2, 2)

    def test_perfect_class(self):
        y_true = np.array([[1], [0], [1]])
        y_pred = np.array([[1], [0], [1]])
        cms = evaluation.per_class_confusion_matrices(y_true, y_pred)
        cm = cms["0"]
        # No misclassifications: off-diagonal should be zero
        assert cm[0, 1] == 0
        assert cm[1, 0] == 0


class TestDecodeLabels:
    def test_single_label(self):
        labels = ["A", "B", "C"]
        assert evaluation.decode_labels([0, 1, 0], labels) == ["B"]

    def test_multi_label(self):
        labels = ["A", "B", "C"]
        assert evaluation.decode_labels([1, 0, 1], labels) == ["A", "C"]

    def test_no_labels(self):
        labels = ["A", "B"]
        assert evaluation.decode_labels([0, 0], labels) == []

    def test_all_labels(self):
        labels = ["X", "Y"]
        assert evaluation.decode_labels([1, 1], labels) == ["X", "Y"]
