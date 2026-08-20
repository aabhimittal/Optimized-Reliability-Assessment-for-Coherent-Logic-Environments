import numpy as np
import pytest

from oracle_q.circuits import QuantumCircuit, random_circuit
from oracle_q.device import DeviceProfile
from oracle_q.fleet import (
    detect_drift,
    rank_devices,
    required_shots,
    select_device,
)


def good_device(n: int = 4) -> DeviceProfile:
    return DeviceProfile(
        name="good",
        num_qubits=n,
        t1=[300.0] * n,
        t2=[250.0] * n,
        readout_error=[0.002] * n,
        gate_error_1q=1e-4,
        gate_error_2q=2e-3,
    )


def bad_device(n: int = 4) -> DeviceProfile:
    return DeviceProfile(
        name="bad",
        num_qubits=n,
        t1=[15.0] * n,
        t2=[10.0] * n,
        readout_error=[0.08] * n,
        gate_error_1q=5e-3,
        gate_error_2q=6e-2,
    )


# -- ranking and selection ----------------------------------------------------


def test_ranking_puts_the_better_device_first():
    circuit = random_circuit(3, 8, seed=0)
    ranked = rank_devices(circuit, [bad_device(), good_device()], seed=0)
    assert [s.device_name for s in ranked] == ["good", "bad"]
    assert ranked[0].predicted_fidelity > ranked[1].predicted_fidelity
    assert all(s.usable for s in ranked)


def test_ranking_marks_too_small_devices_unusable_and_sorts_them_last():
    circuit = random_circuit(4, 5, seed=1)
    ranked = rank_devices(circuit, [DeviceProfile.superconducting_like(2), good_device(4)], seed=0)
    assert ranked[0].device_name == "good"
    assert not ranked[-1].usable
    assert "needs 4 qubits, has 2" in ranked[-1].note
    assert "unusable" in str(ranked[-1])


def test_ranking_marks_unroutable_devices_unusable():
    triangle = QuantumCircuit(3).add("cx", 0, 1).add("cx", 1, 2).add("cx", 0, 2)
    ranked = rank_devices(triangle, [DeviceProfile.superconducting_like(3)], seed=0)
    assert not ranked[0].usable
    assert "connectivity-respecting" in ranked[0].note


def test_layout_aware_ranking_beats_layout_blind_ranking():
    """Scoring at the best placement is the point of a scheduler."""
    device = DeviceProfile(
        name="split",
        num_qubits=6,
        t1=[5.0, 5.0, 5.0, 400.0, 400.0, 400.0],
        t2=[4.0, 4.0, 4.0, 300.0, 300.0, 300.0],
        readout_error=[0.15] * 3 + [0.002] * 3,
        gate_error_1q=1e-3,
        gate_error_2q=1e-2,
    )
    circuit = QuantumCircuit(2).add("h", 0).add("cx", 0, 1)
    with_layout = rank_devices(circuit, [device], use_layout=True, seed=0)[0]
    without = rank_devices(circuit, [device], use_layout=False, seed=0)[0]
    assert with_layout.predicted_fidelity > without.predicted_fidelity
    assert with_layout.layout is not None and all(q >= 3 for q in with_layout.layout)
    assert without.layout is None


def test_ranking_uses_the_model_when_supplied():
    from oracle_q.dataset import generate_dataset
    from oracle_q.models import FidelityPredictor

    predictor = FidelityPredictor(n_estimators=60)
    predictor.fit(generate_dataset(40, qubit_range=(2, 3), depth_range=(2, 8),
                                   num_trajectories=10, seed=4))
    ranked = rank_devices(random_circuit(3, 6, seed=2), [good_device()], predictor=predictor, seed=0)
    assert ranked[0].source == "model"
    assert 0.0 <= ranked[0].predicted_fidelity <= 1.0


def test_select_device_picks_the_best():
    circuit = random_circuit(3, 6, seed=3)
    chosen = select_device(circuit, [bad_device(), good_device()], seed=0)
    assert chosen is not None and chosen.device_name == "good"


def test_select_device_respects_a_fidelity_floor():
    circuit = random_circuit(3, 20, two_qubit_prob=0.6, seed=4)
    assert select_device(circuit, [bad_device()], min_fidelity=0.99, seed=0) is None
    assert select_device(circuit, [bad_device()], min_fidelity=0.0, seed=0) is not None


def test_select_device_on_an_empty_fleet_returns_none():
    assert select_device(random_circuit(2, 3, seed=5), [], seed=0) is None


def test_select_device_returns_none_when_nothing_fits():
    circuit = random_circuit(5, 3, seed=6)
    assert select_device(circuit, [DeviceProfile.superconducting_like(2)], seed=0) is None


# -- shot planning ------------------------------------------------------------


def test_required_shots_scales_with_precision():
    coarse = required_shots(0.5, 0.05)
    fine = required_shots(0.5, 0.005)
    assert fine == pytest.approx(coarse * 100, rel=0.02)


def test_required_shots_peaks_at_maximum_variance():
    at_half = required_shots(0.5, 0.01)
    assert required_shots(0.9, 0.01) < at_half
    assert required_shots(0.1, 0.01) < at_half
    # p and 1-p need the same number of shots.
    assert required_shots(0.2, 0.01) == required_shots(0.8, 0.01)


def test_required_shots_is_at_least_one_for_degenerate_probabilities():
    assert required_shots(0.0, 0.01) == 1
    assert required_shots(1.0, 0.01) == 1


def test_required_shots_grows_with_confidence():
    assert required_shots(0.5, 0.01, 0.80) < required_shots(0.5, 0.01, 0.99)


def test_required_shots_rejects_invalid_input():
    with pytest.raises(ValueError, match="success_probability"):
        required_shots(1.5, 0.01)
    with pytest.raises(ValueError, match="target_absolute_error"):
        required_shots(0.5, 0.0)
    with pytest.raises(ValueError, match="confidence"):
        required_shots(0.5, 0.01, confidence=0.42)


# -- drift detection ----------------------------------------------------------


def test_identical_snapshots_show_no_drift():
    device = DeviceProfile.random(4, seed=7)
    report = detect_drift(device, device)
    assert not report.has_drift
    assert report.severity == "none"
    assert report.max_relative_change == 0.0
    assert "no metric moved" in report.report()


def test_degraded_coherence_is_detected_and_labelled_worse():
    reference = DeviceProfile.superconducting_like(3)
    current = DeviceProfile(
        name="day-2",
        num_qubits=3,
        t1=[100.0, 40.0, 100.0],  # qubit 1 lost 60% of its T1
        t2=[80.0, 80.0, 80.0],
        readout_error=[0.015] * 3,
        gate_error_1q=3e-4,
        gate_error_2q=8e-3,
    )
    report = detect_drift(reference, current)
    assert report.has_drift
    assert report.severity == "major"
    t1_items = [i for i in report.items if i.metric == "T1"]
    assert len(t1_items) == 1
    assert t1_items[0].location == "qubit 1"
    assert t1_items[0].degraded
    assert t1_items[0].relative_change == pytest.approx(-0.6)


def test_improvement_is_detected_but_not_flagged_as_degradation():
    reference = DeviceProfile.superconducting_like(2)
    improved = DeviceProfile(
        name="recalibrated",
        num_qubits=2,
        t1=[200.0, 200.0],  # doubled
        t2=[80.0, 80.0],
        readout_error=[0.015, 0.015],
        gate_error_1q=3e-4,
        gate_error_2q=8e-3,
    )
    report = detect_drift(reference, improved)
    assert report.has_drift
    assert not report.degradations
    assert all(not i.degraded for i in report.items)


def test_error_rate_increase_counts_as_degradation():
    reference = DeviceProfile.superconducting_like(2)
    worse = DeviceProfile(
        name="worse",
        num_qubits=2,
        t1=[100.0, 100.0],
        t2=[80.0, 80.0],
        readout_error=[0.05, 0.015],  # qubit 0 readout tripled
        gate_error_1q=3e-4,
        gate_error_2q=8e-3,
    )
    report = detect_drift(reference, worse)
    readout_items = [i for i in report.items if i.metric == "readout"]
    assert len(readout_items) == 1
    assert readout_items[0].degraded


def test_threshold_controls_sensitivity():
    reference = DeviceProfile.superconducting_like(2)
    slightly_worse = DeviceProfile(
        name="slight",
        num_qubits=2,
        t1=[100.0, 90.0],  # 10% drop
        t2=[80.0, 80.0],
        readout_error=[0.015, 0.015],
        gate_error_1q=3e-4,
        gate_error_2q=8e-3,
    )
    assert not detect_drift(reference, slightly_worse, relative_threshold=0.2).has_drift
    assert detect_drift(reference, slightly_worse, relative_threshold=0.05).has_drift


def test_minor_versus_major_severity():
    reference = DeviceProfile.superconducting_like(2)

    def with_t1(value):
        return DeviceProfile(
            name="x", num_qubits=2, t1=[100.0, value], t2=[80.0, 80.0],
            readout_error=[0.015] * 2, gate_error_1q=3e-4, gate_error_2q=8e-3,
        )

    # 25% change against a 20% threshold -> minor; 60% -> major (>= 2x).
    assert detect_drift(reference, with_t1(75.0)).severity == "minor"
    assert detect_drift(reference, with_t1(40.0)).severity == "major"


def test_probe_circuit_quantifies_the_impact():
    reference = DeviceProfile.superconducting_like(3)
    current = DeviceProfile(
        name="drifted", num_qubits=3, t1=[100.0, 20.0, 100.0], t2=[80.0, 15.0, 80.0],
        readout_error=[0.015] * 3, gate_error_1q=3e-4, gate_error_2q=8e-3,
    )
    probe = random_circuit(3, 12, seed=8)
    report = detect_drift(reference, current, probe_circuit=probe)
    assert report.fidelity_shift is not None
    assert report.fidelity_shift < 0  # drift made the probe circuit worse
    assert "probe circuit fidelity" in report.report()


def test_drift_without_probe_reports_no_fidelity_shift():
    device = DeviceProfile.superconducting_like(2)
    assert detect_drift(device, device).fidelity_shift is None


def test_per_pair_gate_error_drift_is_detected():
    def device(pair_error):
        return DeviceProfile(
            name="p", num_qubits=3, t1=[100.0] * 3, t2=[80.0] * 3,
            readout_error=[0.01] * 3, gate_error_1q=3e-4, gate_error_2q=8e-3,
            coupling_map=[(0, 1), (1, 2)],
            gate_error_2q_per_pair={(0, 1): 0.008, (1, 2): pair_error},
        )

    report = detect_drift(device(0.008), device(0.030))
    pair_items = [i for i in report.items if i.metric == "err_2q"]
    assert len(pair_items) == 1
    assert pair_items[0].location == "pair (1, 2)"
    assert pair_items[0].degraded


def test_mismatched_snapshot_sizes_are_rejected():
    with pytest.raises(ValueError, match="different sizes"):
        detect_drift(DeviceProfile.superconducting_like(3), DeviceProfile.superconducting_like(4))


def test_invalid_threshold_is_rejected():
    device = DeviceProfile.superconducting_like(2)
    with pytest.raises(ValueError, match="relative_threshold"):
        detect_drift(device, device, relative_threshold=0.0)


def test_drift_ignores_nonfinite_metrics_rather_than_crashing():
    reference = DeviceProfile.superconducting_like(2)
    broken = DeviceProfile(
        name="broken", num_qubits=2, t1=[100.0, float("nan")], t2=[80.0, 80.0],
        readout_error=[0.015] * 2, gate_error_1q=3e-4, gate_error_2q=8e-3,
    )
    report = detect_drift(reference, broken)
    assert all(np.isfinite(i.relative_change) for i in report.items)
