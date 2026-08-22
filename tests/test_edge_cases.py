"""Industrial edge cases.

Everything here is a condition a deployed reliability pipeline actually meets:
a circuit that compiled to nothing, a qubit that died between calibrations, a
workload deep enough to underflow double precision, a model artifact left over
from a previous release. The unifying requirement is that ORACLE either
produces a correct answer or fails loudly — never a plausible-looking wrong
number.
"""

import pickle

import numpy as np
import pytest

from oracle_q.attribution import attribute_errors
from oracle_q.circuits import QuantumCircuit, random_circuit
from oracle_q.dataset import Dataset, generate_dataset
from oracle_q.decoder import (
    MajorityVoteDecoder,
    NeuralDecoder,
    RepetitionCode,
    logical_error_rate,
)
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
from oracle_q.fleet import rank_devices
from oracle_q.layout import optimize_layout
from oracle_q.models import FidelityPredictor, StaleModelError
from oracle_q.simulator import NoisySimulator, simulate_ideal
from oracle_q.validation import validate_device

# -- gateless and minimal circuits --------------------------------------------


def test_gateless_circuit_flows_through_the_whole_pipeline():
    """A circuit that compiled down to nothing must not divide by zero anywhere."""
    empty = QuantumCircuit(3)
    device = DeviceProfile.superconducting_like(3)

    assert empty.depth() == 0
    assert empty.num_gates == 0
    assert empty.layers() == []
    assert circuit_duration_us(empty, device) == 0.0

    features = extract_features(empty, device)
    assert features.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(features))

    assert analytic_fidelity_estimate(empty, device) == pytest.approx(1.0)
    assert log_analytic_fidelity(empty, device) == pytest.approx(0.0)

    result = NoisySimulator(device, seed=0).estimate_fidelity(empty, 5)
    assert result.fidelity == pytest.approx(1.0)

    attribution = attribute_errors(empty, device)
    assert attribution.estimated_fidelity < 1.0  # readout still costs something
    assert sum(attribution.channel_shares().values()) == pytest.approx(1.0)


def test_single_qubit_device_and_circuit():
    device = DeviceProfile(
        name="solo", num_qubits=1, t1=[100.0], t2=[80.0],
        readout_error=[0.01], gate_error_1q=1e-3, gate_error_2q=1e-2,
    )
    assert device.coupling_map == []
    assert validate_device(device).is_valid

    circuit = QuantumCircuit(1).add("h", 0).add("t", 0)
    assert np.all(np.isfinite(extract_features(circuit, device)))
    assert 0 < analytic_fidelity_estimate(circuit, device) <= 1

    result = optimize_layout(circuit, device, seed=0)
    assert result.best.mapping == (0,)
    assert result.best.feasible

    counts = NoisySimulator(device, seed=0).sample_counts(circuit, shots=50)
    assert sum(counts.values()) == 50


def test_circuit_wider_than_device_fails_with_a_clear_message():
    circuit = random_circuit(5, 3, seed=0)
    device = DeviceProfile.superconducting_like(3)
    with pytest.raises(ValueError, match="circuit needs 5 qubits"):
        extract_features(circuit, device)
    with pytest.raises(ValueError, match="circuit needs 5 qubits"):
        analytic_fidelity_estimate(circuit, device)


def test_zero_shot_sampling_returns_empty_counts():
    device = DeviceProfile.superconducting_like(2)
    assert NoisySimulator(device, seed=0).sample_counts(QuantumCircuit(2), shots=0) == {}


def test_zero_trajectories_is_rejected():
    device = DeviceProfile.superconducting_like(2)
    with pytest.raises(ValueError, match="num_trajectories"):
        NoisySimulator(device, seed=0).estimate_fidelity(QuantumCircuit(2), 0)


def test_single_trajectory_reports_zero_standard_error():
    result = NoisySimulator(DeviceProfile.superconducting_like(2), seed=0).estimate_fidelity(
        random_circuit(2, 4, seed=1), num_trajectories=1
    )
    assert result.fidelity_std_error == 0.0
    assert 0.0 <= result.fidelity <= 1.0


# -- numerical extremes -------------------------------------------------------


def deep_circuit(num_gates: int) -> QuantumCircuit:
    circuit = QuantumCircuit(1)
    for _ in range(num_gates):
        circuit.add("h", 0)
    return circuit


def test_log_space_survives_depths_that_underflow_linear_space():
    """Deep workloads must stay rankable after the linear estimate hits zero."""
    device = DeviceProfile(
        name="short-lived", num_qubits=1, t1=[0.5], t2=[0.4],
        readout_error=[0.01], gate_error_1q=1e-3, gate_error_2q=1e-2,
    )
    shallower, deeper = deep_circuit(20_000), deep_circuit(40_000)

    # Both underflow to exactly zero in linear space...
    assert analytic_fidelity_estimate(shallower, device) == 0.0
    assert analytic_fidelity_estimate(deeper, device) == 0.0

    # ...but remain finite, distinct and correctly ordered in log space.
    log_shallow = log_analytic_fidelity(shallower, device)
    log_deep = log_analytic_fidelity(deeper, device)
    assert np.isfinite(log_shallow) and np.isfinite(log_deep)
    assert log_deep < log_shallow

    features = extract_features(deeper, device)
    assert np.all(np.isfinite(features))


def test_fully_depolarizing_gates_give_finite_cost_not_infinity():
    """A 100% error rate is log(0); it must be clamped, not propagated."""
    device = DeviceProfile(
        name="broken-gates", num_qubits=2, t1=[100.0, 100.0], t2=[80.0, 80.0],
        readout_error=[0.0, 0.0], gate_error_1q=1.0, gate_error_2q=1.0,
    )
    circuit = QuantumCircuit(2).add("h", 0).add("cx", 0, 1)
    budget = noise_budget(circuit, device)
    assert np.isfinite(budget.gate_total)
    assert budget.gate_total > 0
    assert np.all(np.isfinite(extract_features(circuit, device)))
    assert analytic_fidelity_estimate(circuit, device) == pytest.approx(0.0, abs=1e-9)


def test_certain_readout_error_gives_finite_cost():
    device = DeviceProfile(
        name="dead-readout", num_qubits=1, t1=[100.0], t2=[80.0],
        readout_error=[1.0], gate_error_1q=1e-3, gate_error_2q=1e-2,
    )
    circuit = QuantumCircuit(1).add("h", 0)
    assert np.isfinite(noise_budget(circuit, device).readout)
    assert analytic_success_probability(circuit, device) == pytest.approx(0.0, abs=1e-9)
    # And the sampled bits really are all flipped.
    counts = NoisySimulator(device, seed=0).sample_counts(QuantumCircuit(1), shots=100)
    assert counts == {"1": 100}


def test_fidelity_stays_in_the_unit_interval_under_extreme_noise():
    """Monte Carlo averaging must never emit a probability outside [0, 1]."""
    device = DeviceProfile(
        name="hostile", num_qubits=3, t1=[1.0] * 3, t2=[0.8] * 3,
        readout_error=[0.4] * 3, gate_error_1q=0.4, gate_error_2q=0.6,
    )
    simulator = NoisySimulator(device, seed=0)
    for depth in (1, 5, 20):
        result = simulator.estimate_fidelity(
            random_circuit(3, depth, two_qubit_prob=0.5, seed=depth), num_trajectories=40
        )
        assert 0.0 <= result.fidelity <= 1.0
        assert np.isfinite(result.fidelity_std_error)


def test_trajectories_stay_normalized_under_extreme_noise():
    device = DeviceProfile(
        name="hostile", num_qubits=3, t1=[0.5] * 3, t2=[0.4] * 3,
        readout_error=[0.4] * 3, gate_error_1q=0.5, gate_error_2q=0.7,
    )
    simulator = NoisySimulator(device, seed=1)
    for _ in range(15):
        state = simulator._run_trajectory(random_circuit(3, 8, seed=2)).reshape(-1)
        assert np.vdot(state, state).real == pytest.approx(1.0, abs=1e-9)


def test_dead_qubit_yields_near_zero_fidelity_without_nan():
    """A qubit whose T1 is shorter than the circuit still produces a number."""
    device = DeviceProfile(
        name="dead-qubit", num_qubits=2, t1=[100.0, 0.05], t2=[80.0, 0.04],
        readout_error=[0.01, 0.01], gate_error_1q=1e-4, gate_error_2q=1e-3,
    )
    assert "dead_qubit" in validate_device(device).codes()

    circuit = random_circuit(2, 10, seed=3)
    fidelity = analytic_fidelity_estimate(circuit, device)
    assert np.isfinite(fidelity)
    assert fidelity < 1e-6

    result = NoisySimulator(device, seed=0).estimate_fidelity(circuit, 30)
    assert np.isfinite(result.fidelity)
    assert 0.0 <= result.fidelity < 0.5


def test_t2_exactly_twice_t1_gives_zero_dephasing():
    device = DeviceProfile(
        name="t2-limit", num_qubits=1, t1=[50.0], t2=[100.0],
        readout_error=[0.0], gate_error_1q=0.0, gate_error_2q=0.0,
    )
    assert device.dephasing_rate(0) == 0.0
    budget = noise_budget(QuantumCircuit(1).add("h", 0), device)
    assert budget.dephasing == 0.0
    assert budget.amplitude_damping > 0


def test_perfect_device_gives_unit_fidelity_everywhere():
    circuit = random_circuit(3, 10, seed=4)
    ideal = DeviceProfile.ideal(3)
    assert analytic_fidelity_estimate(circuit, ideal) == pytest.approx(1.0, abs=1e-6)
    assert analytic_success_probability(circuit, ideal) == pytest.approx(1.0, abs=1e-6)
    result = NoisySimulator(ideal, seed=0).estimate_fidelity(circuit, 10)
    assert result.fidelity == pytest.approx(1.0, abs=1e-6)


def test_ideal_statevector_stays_normalized_for_deep_circuits():
    state = simulate_ideal(random_circuit(4, 60, two_qubit_prob=0.5, seed=5))
    assert np.vdot(state, state).real == pytest.approx(1.0, abs=1e-9)


# -- degenerate datasets and models -------------------------------------------


def test_empty_dataset_generation_produces_well_shaped_arrays():
    dataset = generate_dataset(0, seed=0)
    assert len(dataset) == 0
    assert dataset.features.shape == (0, len(FEATURE_NAMES))
    assert dataset.labels.shape == (0,)


def test_training_on_an_empty_dataset_raises_rather_than_silently_succeeding():
    with pytest.raises(ValueError):
        FidelityPredictor(n_estimators=5).fit(generate_dataset(0, seed=0))


def test_tiny_dataset_trains_without_splitting():
    dataset = generate_dataset(3, qubit_range=(2, 2), depth_range=(2, 4),
                               num_trajectories=5, seed=1)
    metrics = FidelityPredictor(n_estimators=10).fit(dataset)
    assert metrics.num_test_samples == 0  # too small to hold anything out


def test_single_sample_dataset_trains_and_reports_nan_r2():
    dataset = generate_dataset(1, qubit_range=(2, 2), depth_range=(2, 3),
                               num_trajectories=5, seed=2)
    metrics = FidelityPredictor(n_estimators=5).fit(dataset)
    assert np.isnan(metrics.r2)  # R^2 is undefined for one point
    assert metrics.mae >= 0


def test_constant_labels_train_without_crashing():
    """A dataset where every circuit has the same fidelity has no signal."""
    rng = np.random.default_rng(0)
    dataset = Dataset(
        features=rng.normal(size=(40, len(FEATURE_NAMES))),
        labels=np.full(40, 0.75),
    )
    predictor = FidelityPredictor(n_estimators=20)
    predictor.fit(dataset)
    predictions = predictor.predict_features(dataset.features)
    assert np.allclose(predictions, 0.75)


def test_feature_dimension_mismatch_is_rejected():
    predictor = FidelityPredictor(n_estimators=5)
    with pytest.raises(ValueError, match=f"expected {len(FEATURE_NAMES)} features"):
        predictor.fit_arrays(np.zeros((10, 3)), np.zeros(10))


def test_labels_from_generated_datasets_are_valid_probabilities():
    dataset = generate_dataset(30, qubit_range=(2, 4), depth_range=(2, 15),
                               num_trajectories=15, seed=6)
    assert np.all(dataset.labels >= 0.0)
    assert np.all(dataset.labels <= 1.0)
    assert np.all(np.isfinite(dataset.features))


# -- model artifact compatibility ---------------------------------------------


def test_stale_model_artifact_is_rejected(tmp_path):
    """A model trained on a different feature schema must not load silently."""
    dataset = generate_dataset(10, qubit_range=(2, 3), depth_range=(2, 5),
                               num_trajectories=5, seed=7)
    predictor = FidelityPredictor(n_estimators=10)
    predictor.fit(dataset)

    path = tmp_path / "stale.pkl"
    with open(path, "wb") as fh:
        pickle.dump(
            {
                "model": predictor.model,
                "feature_names": ("num_qubits", "depth"),
                "feature_schema_version": 1,
            },
            fh,
        )
    with pytest.raises(StaleModelError, match="feature schema v1"):
        FidelityPredictor.load(path)


def test_legacy_bare_pickle_is_rejected(tmp_path):
    """Pre-versioning artifacts were bare estimators; refuse them explicitly."""
    dataset = generate_dataset(10, qubit_range=(2, 3), depth_range=(2, 5),
                               num_trajectories=5, seed=8)
    predictor = FidelityPredictor(n_estimators=10)
    predictor.fit(dataset)

    path = tmp_path / "legacy.pkl"
    with open(path, "wb") as fh:
        pickle.dump(predictor.model, fh)
    with pytest.raises(StaleModelError, match="not an ORACLE model artifact"):
        FidelityPredictor.load(path)


def test_current_artifact_round_trips(tmp_path):
    dataset = generate_dataset(20, qubit_range=(2, 3), depth_range=(2, 6),
                               num_trajectories=8, seed=9)
    predictor = FidelityPredictor(n_estimators=20)
    predictor.fit(dataset)
    path = tmp_path / "model.pkl"
    predictor.save(path)

    restored = FidelityPredictor.load(path)
    circuit, device = random_circuit(3, 5, seed=10), DeviceProfile.superconducting_like(3)
    assert restored.predict(circuit, device) == pytest.approx(predictor.predict(circuit, device))


# -- reproducibility ----------------------------------------------------------


def test_dataset_generation_is_reproducible():
    a = generate_dataset(12, qubit_range=(2, 4), num_trajectories=8, seed=42)
    b = generate_dataset(12, qubit_range=(2, 4), num_trajectories=8, seed=42)
    np.testing.assert_array_equal(a.features, b.features)
    np.testing.assert_array_equal(a.labels, b.labels)


def test_simulation_is_reproducible_across_instances():
    circuit = random_circuit(3, 10, seed=11)
    device = DeviceProfile.random(3, seed=11)
    first = NoisySimulator(device, seed=5).estimate_fidelity(circuit, 40)
    second = NoisySimulator(device, seed=5).estimate_fidelity(circuit, 40)
    assert first.fidelity == second.fidelity


def test_random_device_generation_is_reproducible():
    a, b = DeviceProfile.random(5, seed=3), DeviceProfile.random(5, seed=3)
    assert a.t1 == b.t1 and a.t2 == b.t2
    assert a.gate_error_2q_per_pair == b.gate_error_2q_per_pair


def test_heterogeneous_and_homogeneous_devices_both_work():
    circuit = random_circuit(4, 8, seed=12)
    heterogeneous = DeviceProfile.random(4, seed=12, heterogeneous=True)
    homogeneous = DeviceProfile.random(4, seed=12, heterogeneous=False)
    assert heterogeneous.gate_error_1q_per_qubit is not None
    assert homogeneous.gate_error_1q_per_qubit is None
    for device in (heterogeneous, homogeneous):
        assert np.all(np.isfinite(extract_features(circuit, device)))
        assert 0 < analytic_fidelity_estimate(circuit, device) <= 1


def test_unknown_pair_falls_back_to_the_device_default():
    device = DeviceProfile(
        name="partial", num_qubits=3, t1=[100.0] * 3, t2=[80.0] * 3,
        readout_error=[0.01] * 3, gate_error_1q=1e-3, gate_error_2q=0.02,
        coupling_map=[(0, 1), (1, 2)],
        gate_error_2q_per_pair={(0, 1): 0.005},
    )
    assert device.error_2q(0, 1) == 0.005
    assert device.error_2q(1, 0) == 0.005  # symmetric lookup
    assert device.error_2q(1, 2) == 0.02  # falls back to the default


# -- fleet and decoder boundaries ---------------------------------------------


def test_ranking_an_empty_fleet_returns_an_empty_list():
    assert rank_devices(random_circuit(2, 3, seed=13), [], seed=0) == []


def test_noiseless_repetition_code_never_fails():
    code = RepetitionCode(3)
    assert logical_error_rate(MajorityVoteDecoder(code), code, 0.0, 5000, seed=0) == 0.0


def test_repetition_code_at_maximum_entropy_is_no_better_than_chance():
    """At p=0.5 the syndrome carries no information about the logical class."""
    code = RepetitionCode(5)
    rate = logical_error_rate(MajorityVoteDecoder(code), code, 0.5, 40000, seed=0)
    assert rate == pytest.approx(0.5, abs=0.02)


def test_all_qubits_flipped_is_decoded_as_a_logical_flip():
    code = RepetitionCode(5)
    errors = np.ones((1, 5), dtype=np.int8)
    assert code.coset_class(errors)[0] == 1
    # An all-ones error has a trivial syndrome, so min-weight decoding picks
    # the identity and necessarily misses it: an undetectable logical error.
    np.testing.assert_array_equal(code.syndrome(errors), [[0, 0, 0, 0]])
    assert MajorityVoteDecoder(code).predict(code.syndrome(errors))[0] == 0


def test_neural_decoder_needs_both_classes_in_training():
    code = RepetitionCode(3)
    with pytest.raises(ValueError, match="single class"):
        NeuralDecoder(code).fit(num_samples=200, error_probs=0.0, seed=0)


def test_minimum_distance_code_works_end_to_end():
    code = RepetitionCode(3)
    decoder = NeuralDecoder(code).fit(num_samples=5000, error_probs=0.1, seed=0)
    rate = logical_error_rate(decoder, code, 0.1, 5000, seed=1)
    assert 0.0 <= rate < 0.5
