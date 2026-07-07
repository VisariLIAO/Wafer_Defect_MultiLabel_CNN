"""Shared fixtures for the wafer defect test suite."""

import sys
import os

import numpy as np
import pytest

# Make the ``code/`` package importable without installing it.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir, "code"))


@pytest.fixture()
def synthetic_images():
    """Return a small batch of random 52x52 grayscale images (no channel dim)."""
    rng = np.random.RandomState(0)
    return rng.rand(20, 52, 52).astype(np.float32)


@pytest.fixture()
def synthetic_labels():
    """Return random binary multi-label targets for 20 samples, 8 classes."""
    rng = np.random.RandomState(0)
    return rng.randint(0, 2, size=(20, 8)).astype(np.float32)


@pytest.fixture()
def synthetic_images_4d(synthetic_images):
    """Images with an explicit channel dimension ``(N, 52, 52, 1)``."""
    return synthetic_images[..., np.newaxis]


@pytest.fixture(scope="session")
def tmp_npz(tmp_path_factory):
    """Write a tiny ``.npz`` file and return its path."""
    path = tmp_path_factory.mktemp("data") / "test_wafer.npz"
    rng = np.random.RandomState(42)
    arr_0 = rng.rand(30, 52, 52).astype(np.float32)
    arr_1 = rng.randint(0, 2, size=(30, 8)).astype(np.float32)
    np.savez(str(path), arr_0=arr_0, arr_1=arr_1)
    return str(path)
