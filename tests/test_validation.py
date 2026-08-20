import numpy as np
import pytest

from oracle_q.device import DeviceProfile
from oracle_q.validation import (
    CalibrationError,
    sanitize_device,
    validate_device,
)


def make_device(**overrides) -> DeviceProfile:
    params = dict(
        name="test",
        num_qubits=3,
        t1=[100.0, 100.0, 100.0],
        t2=[80.0, 80.0, 80.0],
        readout_error=[0.02, 0.02, 0.02],
        gate_error_1q=1e-3,
        gate_error_2q=1e-2,
    )
    params.update(overrides)
    return DeviceProfile(**params)


def test_healthy_device_passes():
    report = validate_device(make_device())
    assert report.is_valid
    assert not report.issues
    assert "OK" in str(report)


def test_random_devices_are_always_valid():
    for seed in range(20):
        assert validate_device(DeviceProfile.random(4, seed=seed)).is_valid


def test_t2_exceeding_2t1_is_an_error():
    report = validate_device(make_device(t1=[100.0, 100.0, 100.0], t2=[80.0, 250.0, 80.0]))
    assert not report.is_valid
    assert "t2_exceeds_2t1" in report.codes()
    with pytest.raises(CalibrationError, match="t2_exceeds_2t1"):
        report.raise_if_invalid()


def test_t2_exactly_at_the_bound_is_accepted():
    # T2 == 2*T1 is physically allowed (pure dephasing rate zero).
    assert validate_device(make_device(t2=[200.0, 200.0, 200.0])).is_valid


def test_nan_and_inf_calibration_are_errors():
    nan_report = validate_device(make_device(t1=[100.0, float("nan"), 100.0]))
    assert "nonfinite_t1" in nan_report.codes()

    inf_report = validate_device(make_device(readout_error=[0.02, float("inf"), 0.02]))
    assert "nonfinite_readout_error" in inf_report.codes()
    assert not inf_report.is_valid


def test_out_of_range_probabilities_are_errors():
    report = validate_device(make_device(readout_error=[0.02, -0.1, 0.02]))
    assert "readout_error_out_of_range" in report.codes()

    report = validate_device(make_device(gate_error_1q=1.5))
    assert "gate_error_out_of_range" in report.codes()


def test_readout_above_half_is_a_warning_not_an_error():
    report = validate_device(make_device(readout_error=[0.02, 0.7, 0.02]))
    assert report.is_valid  # usable, but suspicious
    assert "readout_error_above_half" in report.codes()
    assert len(report.warnings) == 1


def test_dead_qubit_is_flagged():
    # T1 of 1us against a 0.3us two-qubit gate: nothing survives.
    report = validate_device(make_device(t1=[100.0, 1.0, 100.0], t2=[80.0, 0.5, 80.0]))
    assert "dead_qubit" in report.codes()


def test_nonpositive_gate_time_is_an_error():
    assert "nonpositive_gate_time" in validate_device(make_device(gate_time_2q=0.0)).codes()
    assert "nonfinite_gate_time" in validate_device(make_device(gate_time_1q=float("nan"))).codes()


def test_malformed_coupling_map_is_caught():
    report = validate_device(make_device(coupling_map=[(0, 0), (1, 2)]))
    assert "coupling_self_loop" in report.codes()

    report = validate_device(make_device(coupling_map=[(0, 9)]))
    assert "coupling_index_out_of_range" in report.codes()

    report = validate_device(make_device(coupling_map=[(0, 1), (1, 0)]))
    assert "coupling_duplicate" in report.codes()


def test_disconnected_coupling_map_is_a_warning():
    report = validate_device(make_device(coupling_map=[(0, 1)]))
    assert "disconnected_coupling_map" in report.codes()
    assert report.is_valid


def test_single_qubit_device_has_no_connectivity_warning():
    device = DeviceProfile(
        name="one",
        num_qubits=1,
        t1=[100.0],
        t2=[80.0],
        readout_error=[0.01],
        gate_error_1q=1e-3,
        gate_error_2q=1e-2,
    )
    assert validate_device(device).is_valid
    assert "disconnected_coupling_map" not in validate_device(device).codes()


def test_per_pair_errors_are_validated():
    device = make_device(
        coupling_map=[(0, 1), (1, 2)],
        gate_error_2q_per_pair={(0, 1): 0.01, (1, 2): float("nan")},
    )
    assert "nonfinite_gate_error" in validate_device(device).codes()


# -- sanitization -------------------------------------------------------------


def test_sanitize_repairs_an_unusable_profile():
    broken = make_device(
        t1=[100.0, float("nan"), 100.0],
        t2=[80.0, 80.0, 500.0],  # third violates T2 <= 2*T1
        readout_error=[0.02, 1.4, 0.02],
        coupling_map=[(0, 1), (0, 0), (9, 2), (1, 0)],
    )
    assert not validate_device(broken).is_valid

    fixed, report = sanitize_device(broken)
    assert validate_device(fixed).is_valid
    # The repairs are reported, not silent.
    assert report.issues
    assert "repaired_coherence_time" in report.codes()
    assert "repaired_t2_bound" in report.codes()
    assert "repaired_probability" in report.codes()
    assert "dropped_coupling_entry" in report.codes()
    assert fixed.coupling_map == [(0, 1)]


def test_sanitize_is_idempotent():
    broken = make_device(t2=[500.0, 80.0, 80.0], readout_error=[2.0, 0.02, 0.02])
    once, _ = sanitize_device(broken)
    twice, report = sanitize_device(once)
    assert not report.issues
    assert twice.t1 == once.t1 and twice.t2 == once.t2


def test_sanitize_leaves_a_healthy_device_untouched():
    healthy = DeviceProfile.random(4, seed=3)
    fixed, report = sanitize_device(healthy)
    assert not report.issues
    np.testing.assert_allclose(fixed.t1, healthy.t1)
    np.testing.assert_allclose(fixed.t2, healthy.t2)


def test_sanitize_falls_back_when_every_coherence_time_is_broken():
    broken = make_device(t1=[float("nan")] * 3, t2=[float("nan")] * 3)
    fixed, _ = sanitize_device(broken, fallback_t1=50.0, fallback_t2=25.0)
    assert fixed.t1 == [50.0] * 3
    assert fixed.t2 == [25.0] * 3
    assert validate_device(fixed).is_valid


def test_sanitize_can_produce_an_empty_coupling_map():
    # All entries invalid: the result must record "no connectivity", not
    # silently resurrect a default linear chain that does not exist.
    broken = make_device(coupling_map=[(0, 0), (5, 6)])
    fixed, _ = sanitize_device(broken)
    assert fixed.coupling_map == []
