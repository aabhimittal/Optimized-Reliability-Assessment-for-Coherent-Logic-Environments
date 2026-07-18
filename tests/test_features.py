import numpy as np

from oracle_q.circuits import QuantumCircuit, random_circuit
from oracle_q.device import DeviceProfile
from oracle_q.features import FEATURE_NAMES, analytic_fidelity_estimate, extract_features


def test_feature_vector_matches_names():
    qc = random_circuit(4, 8, seed=0)
    device = DeviceProfile.superconducting_like(4)
    features = extract_features(qc, device)
    assert features.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(features))


def test_feature_values_for_known_circuit():
    qc = QuantumCircuit(2).add("h", 0).add("cx", 0, 1).add("x", 1)
    device = DeviceProfile.superconducting_like(2)
    features = dict(zip(FEATURE_NAMES, extract_features(qc, device), strict=True))
    assert features["num_qubits"] == 2
    assert features["num_gates"] == 3
    assert features["num_1q_gates"] == 2
    assert features["num_2q_gates"] == 1
    assert features["depth"] == 3
    expected_err = 2 * device.gate_error_1q + device.gate_error_2q
    np.testing.assert_allclose(features["expected_gate_error_sum"], expected_err)


def test_analytic_estimate_bounds():
    qc = random_circuit(3, 10, seed=1)
    device = DeviceProfile.superconducting_like(3)
    est = analytic_fidelity_estimate(qc, device)
    assert 0.0 < est <= 1.0


def test_analytic_estimate_ideal_device_is_one():
    qc = random_circuit(3, 10, seed=2)
    est = analytic_fidelity_estimate(qc, DeviceProfile.ideal(3))
    np.testing.assert_allclose(est, 1.0, atol=1e-6)


def test_deeper_circuit_lower_analytic_estimate():
    device = DeviceProfile.superconducting_like(3)
    shallow = analytic_fidelity_estimate(random_circuit(3, 3, seed=3), device)
    deep = analytic_fidelity_estimate(random_circuit(3, 40, seed=3), device)
    assert deep < shallow
