import numpy as np
import pytest

from oracle_q.circuits import random_circuit
from oracle_q.dataset import Dataset, generate_dataset
from oracle_q.device import DeviceProfile
from oracle_q.models import FidelityPredictor


@pytest.fixture(scope="module")
def small_dataset():
    return generate_dataset(
        80,
        qubit_range=(2, 4),
        depth_range=(2, 12),
        num_trajectories=25,
        seed=123,
    )


def test_dataset_shapes(small_dataset):
    assert small_dataset.features.shape[0] == 80
    assert small_dataset.labels.shape == (80,)
    assert np.all((small_dataset.labels >= 0) & (small_dataset.labels <= 1))


def test_dataset_save_load_roundtrip(small_dataset, tmp_path):
    path = tmp_path / "data.npz"
    small_dataset.save(str(path))
    loaded = Dataset.load(str(path))
    np.testing.assert_array_equal(loaded.features, small_dataset.features)
    np.testing.assert_array_equal(loaded.labels, small_dataset.labels)


def test_predictor_learns_signal(small_dataset):
    predictor = FidelityPredictor(n_estimators=150)
    metrics = predictor.fit(small_dataset)
    # The physics-informed features carry strong signal; even a small
    # dataset should beat predicting the mean by a wide margin.
    assert metrics.r2 > 0.3
    assert metrics.mae < 0.2


def test_predictor_output_in_unit_interval(small_dataset):
    predictor = FidelityPredictor(n_estimators=100)
    predictor.fit(small_dataset)
    circuit = random_circuit(3, 8, seed=1)
    device = DeviceProfile.superconducting_like(3)
    value = predictor.predict(circuit, device)
    assert 0.0 <= value <= 1.0


def test_predictor_save_load_roundtrip(small_dataset, tmp_path):
    predictor = FidelityPredictor(n_estimators=100)
    predictor.fit(small_dataset)
    path = tmp_path / "model.pkl"
    predictor.save(path)
    restored = FidelityPredictor.load(path)
    circuit = random_circuit(3, 6, seed=2)
    device = DeviceProfile.superconducting_like(3)
    assert restored.predict(circuit, device) == pytest.approx(
        predictor.predict(circuit, device)
    )


def test_unfitted_predictor_raises():
    predictor = FidelityPredictor()
    with pytest.raises(RuntimeError):
        predictor.predict(random_circuit(2, 2, seed=0), DeviceProfile.ideal(2))


def test_feature_importances_sum_to_one(small_dataset):
    predictor = FidelityPredictor(n_estimators=100)
    predictor.fit(small_dataset)
    importances = predictor.feature_importances()
    assert sum(importances.values()) == pytest.approx(1.0)
