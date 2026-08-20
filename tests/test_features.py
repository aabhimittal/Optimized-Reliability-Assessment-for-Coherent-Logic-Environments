import math

import numpy as np
import pytest

from oracle_q.circuits import QuantumCircuit, random_circuit
from oracle_q.device import DeviceProfile
from oracle_q.features import (
    FEATURE_NAMES,
    analytic_fidelity_estimate,
    analytic_success_probability,
    circuit_duration_us,
    extract_features,
    log_analytic_fidelity,
    noise_budget,
)


def named(circuit, device) -> dict[str, float]:
    return dict(zip(FEATURE_NAMES, extract_features(circuit, device), strict=True))


def test_feature_vector_matches_names():
    qc = random_circuit(4, 8, seed=0)
    features = extract_features(qc, DeviceProfile.superconducting_like(4))
    assert features.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(features))


def test_feature_names_are_unique():
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)


def test_feature_values_for_a_known_circuit():
    qc = QuantumCircuit(2).add("h", 0).add("cx", 0, 1).add("x", 1)
    device = DeviceProfile.superconducting_like(2)
    features = named(qc, device)
    assert features["num_qubits"] == 2
    assert features["num_gates"] == 3
    assert features["num_1q_gates"] == 2
    assert features["num_2q_gates"] == 1
    assert features["depth"] == 3
    expected_err = 2 * device.gate_error_1q + device.gate_error_2q
    assert features["expected_gate_error_sum"] == pytest.approx(expected_err)


def test_analytic_estimate_bounds():
    qc = random_circuit(3, 10, seed=1)
    assert 0.0 < analytic_fidelity_estimate(qc, DeviceProfile.superconducting_like(3)) <= 1.0


def test_analytic_estimate_ideal_device_is_one():
    qc = random_circuit(3, 10, seed=2)
    assert analytic_fidelity_estimate(qc, DeviceProfile.ideal(3)) == pytest.approx(1.0, abs=1e-6)


def test_deeper_circuit_lower_analytic_estimate():
    device = DeviceProfile.superconducting_like(3)
    shallow = analytic_fidelity_estimate(random_circuit(3, 3, seed=3), device)
    deep = analytic_fidelity_estimate(random_circuit(3, 40, seed=3), device)
    assert deep < shallow


# -- duration and layering ----------------------------------------------------


def test_duration_matches_the_layer_schedule():
    device = DeviceProfile.superconducting_like(3)
    # Three parallel single-qubit gates form one layer.
    parallel = QuantumCircuit(3).add("h", 0).add("h", 1).add("h", 2)
    assert parallel.depth() == 1
    assert circuit_duration_us(parallel, device) == pytest.approx(device.gate_time_1q)

    # A layer containing a two-qubit gate costs the two-qubit gate time.
    mixed = QuantumCircuit(3).add("cx", 0, 1).add("h", 2)
    assert mixed.depth() == 1
    assert circuit_duration_us(mixed, device) == pytest.approx(device.gate_time_2q)


def test_layers_partition_every_gate_exactly_once():
    circuit = random_circuit(4, 12, two_qubit_prob=0.4, seed=4)
    layers = circuit.layers()
    assert len(layers) == circuit.depth()
    assert sum(len(layer) for layer in layers) == circuit.num_gates
    for layer in layers:
        touched = [q for gate in layer for q in gate.qubits]
        assert len(touched) == len(set(touched))  # no overlap within a layer


# -- log-space consistency ----------------------------------------------------


def test_log_and_linear_estimates_agree_where_both_are_representable():
    circuit = random_circuit(3, 12, seed=5)
    device = DeviceProfile.random(3, seed=5)
    assert math.exp(log_analytic_fidelity(circuit, device)) == pytest.approx(
        analytic_fidelity_estimate(circuit, device)
    )


def test_success_probability_is_fidelity_times_readout_survival():
    circuit = random_circuit(3, 8, seed=6)
    device = DeviceProfile.random(3, seed=6)
    budget = noise_budget(circuit, device)
    readout_survival = math.exp(-budget.readout)
    assert analytic_success_probability(circuit, device) == pytest.approx(
        analytic_fidelity_estimate(circuit, device) * readout_survival
    )
    # Readout can only cost, never help.
    assert analytic_success_probability(circuit, device) <= analytic_fidelity_estimate(
        circuit, device
    )


# -- per-qubit physics --------------------------------------------------------


def test_budget_costs_are_additive_and_consistent():
    circuit = random_circuit(4, 10, two_qubit_prob=0.4, seed=7)
    budget = noise_budget(circuit, DeviceProfile.random(4, seed=7))
    assert budget.gate_total == pytest.approx(budget.gate_1q + budget.gate_2q)
    assert budget.decoherence_total == pytest.approx(
        budget.amplitude_damping + budget.dephasing
    )
    assert budget.state_cost == pytest.approx(budget.gate_total + budget.decoherence_total)
    assert budget.total_cost == pytest.approx(budget.state_cost + budget.readout)
    # Per-qubit costs account for everything except readout.
    assert sum(budget.per_qubit.values()) == pytest.approx(budget.state_cost)


def test_bottleneck_qubit_drives_the_estimate_not_the_average():
    """One short-T1 qubit must dominate, which an averaged model would miss."""
    circuit = QuantumCircuit(3)
    for _ in range(20):
        circuit.add("h", 0).add("h", 1).add("h", 2)

    uniform = DeviceProfile(
        name="uniform", num_qubits=3, t1=[70.0] * 3, t2=[60.0] * 3,
        readout_error=[0.0] * 3, gate_error_1q=0.0, gate_error_2q=0.0,
    )
    # Same mean T1, but concentrated badness on one qubit.
    lopsided = DeviceProfile(
        name="lopsided", num_qubits=3, t1=[100.0, 100.0, 10.0], t2=[60.0] * 3,
        readout_error=[0.0] * 3, gate_error_1q=0.0, gate_error_2q=0.0,
    )
    assert np.mean(lopsided.t1) == pytest.approx(70.0)
    assert analytic_fidelity_estimate(circuit, lopsided) < analytic_fidelity_estimate(
        circuit, uniform
    )


def test_per_pair_errors_change_the_feature_vector():
    circuit = QuantumCircuit(3).add("cx", 0, 1).add("cx", 1, 2)
    clean_pair = DeviceProfile(
        name="d", num_qubits=3, t1=[100.0] * 3, t2=[80.0] * 3,
        readout_error=[0.01] * 3, gate_error_1q=1e-3, gate_error_2q=0.02,
        coupling_map=[(0, 1), (1, 2)],
        gate_error_2q_per_pair={(0, 1): 0.001, (1, 2): 0.001},
    )
    dirty_pair = DeviceProfile(
        name="d", num_qubits=3, t1=[100.0] * 3, t2=[80.0] * 3,
        readout_error=[0.01] * 3, gate_error_1q=1e-3, gate_error_2q=0.02,
        coupling_map=[(0, 1), (1, 2)],
        gate_error_2q_per_pair={(0, 1): 0.001, (1, 2): 0.10},
    )
    clean = named(circuit, clean_pair)
    dirty = named(circuit, dirty_pair)
    assert dirty["max_gate_error_2q"] > clean["max_gate_error_2q"]
    assert dirty["gate_error_2q_spread"] > clean["gate_error_2q_spread"]
    assert analytic_fidelity_estimate(circuit, dirty_pair) < analytic_fidelity_estimate(
        circuit, clean_pair
    )


def test_gate_free_of_a_kind_reports_zero_rather_than_nan():
    device = DeviceProfile.random(3, seed=8)
    only_1q = QuantumCircuit(3).add("h", 0).add("h", 1)
    features = named(only_1q, device)
    assert features["num_2q_gates"] == 0
    assert features["mean_gate_error_2q"] == 0.0
    assert features["max_gate_error_2q"] == 0.0
    assert features["gate_error_2q_spread"] == 0.0
    assert np.all(np.isfinite(extract_features(only_1q, device)))
