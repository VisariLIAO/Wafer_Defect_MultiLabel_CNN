"""Unit tests for code/visualization.py."""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import visualization


@pytest.fixture(autouse=True)
def _close_figures():
    """Close all matplotlib figures after each test to avoid resource leaks."""
    yield
    plt.close("all")


class TestPlotConfusionMatrix:
    def test_returns_figure(self):
        cm = np.array([[10, 2], [1, 15]])
        fig = visualization.plot_confusion_matrix(cm, "Center")
        assert isinstance(fig, plt.Figure)

    def test_saves_file(self, tmp_path):
        cm = np.array([[5, 0], [0, 5]])
        path = str(tmp_path / "cm.png")
        visualization.plot_confusion_matrix(cm, "Donut", save_path=path)
        assert os.path.isfile(path)

    def test_title_contains_label(self):
        cm = np.array([[1, 0], [0, 1]])
        fig = visualization.plot_confusion_matrix(cm, "Edge-Loc")
        ax = fig.axes[0]
        assert "Edge-Loc" in ax.get_title()


class TestPlotTrainingCurves:
    @pytest.fixture()
    def history_dict(self):
        return {
            "loss": [0.5, 0.3, 0.2],
            "val_loss": [0.6, 0.4, 0.35],
            "accuracy": [0.7, 0.8, 0.9],
            "val_accuracy": [0.65, 0.75, 0.85],
        }

    def test_returns_figure(self, history_dict):
        fig = visualization.plot_training_curves(history_dict)
        assert isinstance(fig, plt.Figure)

    def test_two_subplots(self, history_dict):
        fig = visualization.plot_training_curves(history_dict)
        assert len(fig.axes) == 2

    def test_saves_file(self, history_dict, tmp_path):
        path = str(tmp_path / "curves.png")
        visualization.plot_training_curves(history_dict, save_path=path)
        assert os.path.isfile(path)


class TestVisualizePrediction:
    def test_returns_tuple(self, synthetic_images_4d, synthetic_labels, tmp_path):
        y_pred = np.zeros_like(synthetic_labels, dtype=int)
        result = visualization.visualize_prediction(
            0,
            synthetic_images_4d,
            synthetic_labels.astype(int),
            y_pred,
            ["A", "B", "C", "D", "E", "F", "G", "H"],
            save_dir=str(tmp_path / "assets"),
        )
        assert len(result) == 3
        fname, true_labels, pred_labels = result
        assert fname == "sample_0.png"
        assert isinstance(true_labels, list)
        assert isinstance(pred_labels, list)

    def test_creates_image_file(self, synthetic_images_4d, synthetic_labels, tmp_path):
        y_pred = np.zeros_like(synthetic_labels, dtype=int)
        save_dir = str(tmp_path / "vis_assets")
        visualization.visualize_prediction(
            0,
            synthetic_images_4d,
            synthetic_labels.astype(int),
            y_pred,
            ["A", "B", "C", "D", "E", "F", "G", "H"],
            save_dir=save_dir,
        )
        assert os.path.isfile(os.path.join(save_dir, "sample_0.png"))

    def test_handles_3d_images(self, synthetic_images, synthetic_labels, tmp_path):
        """Should work even when images have no channel dim."""
        y_pred = np.zeros_like(synthetic_labels, dtype=int)
        visualization.visualize_prediction(
            1,
            synthetic_images,
            synthetic_labels.astype(int),
            y_pred,
            ["A", "B", "C", "D", "E", "F", "G", "H"],
            save_dir=str(tmp_path / "vis3d"),
        )
        assert os.path.isfile(os.path.join(str(tmp_path / "vis3d"), "sample_1.png"))
