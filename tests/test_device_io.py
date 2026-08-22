import json

import numpy as np
import pytest

from oracle_q.device import DeviceProfile


def test_round_trip_preserves_everything():
    original = DeviceProfile.random(5, seed=4)
    restored = DeviceProfile.from_dict(original.to_dict())

    np.testing.assert_allclose(restored.t1, original.t1)
    np.testing.assert_allclose(restored.t2, original.t2)
    np.testing.assert_allclose(restored.readout_error, original.readout_error)
    assert restored.coupling_map == original.coupling_map
    assert restored.gate_error_2q_per_pair == original.gate_error_2q_per_pair
    np.testing.assert_allclose(
        restored.gate_error_1q_per_qubit, original.gate_error_1q_per_qubit
    )
    for pair in original.coupling_map:
        assert restored.error_2q(*pair) == pytest.approx(original.error_2q(*pair))


def test_json_file_round_trip(tmp_path):
    original = DeviceProfile.random(4, seed=6)
    path = tmp_path / "cal.json"
    original.save_json(path)
    restored = DeviceProfile.load_json(path)
    assert restored.to_dict() == original.to_dict()


def test_serialized_pairs_are_undirected():
    """The in-memory map is symmetric; the file must not duplicate each pair."""
    device = DeviceProfile.random(4, seed=7)
    pairs = device.to_dict()["gate_error_2q_per_pair"]
    assert len(pairs) == len(device.coupling_map)
    assert all(a < b for a, b, _ in pairs)


def test_homogeneous_device_serializes_null_overrides():
    device = DeviceProfile.superconducting_like(3)
    data = device.to_dict()
    assert data["gate_error_1q_per_qubit"] is None
    assert data["gate_error_2q_per_pair"] is None
    assert DeviceProfile.from_dict(data).error_1q(0) == device.error_1q(0)


def test_minimal_vendor_export_loads_with_defaults():
    """A feed carrying only the essentials must not require the full schema."""
    device = DeviceProfile.from_dict({
        "name": "minimal",
        "num_qubits": 3,
        "t1": [90.0, 95.0, 88.0],
        "t2": [70.0, 60.0, 75.0],
        "readout_error": [0.01, 0.02, 0.015],
    })
    assert device.num_qubits == 3
    assert device.coupling_map == [(0, 1), (1, 2)]  # default linear chain
    assert device.gate_time_1q == 0.035
    assert device.error_1q(0) == 0.0


def test_missing_required_fields_are_reported():
    with pytest.raises(ValueError, match=r"missing required fields: \['readout_error', 't2'\]"):
        DeviceProfile.from_dict({"name": "x", "num_qubits": 1, "t1": [10.0]})


def test_empty_coupling_map_survives_the_round_trip():
    device = DeviceProfile(
        name="isolated", num_qubits=3, t1=[100.0] * 3, t2=[80.0] * 3,
        readout_error=[0.01] * 3, gate_error_1q=1e-3, gate_error_2q=1e-2,
        coupling_map=[],
    )
    assert DeviceProfile.from_dict(device.to_dict()).coupling_map == []


def test_file_is_valid_json(tmp_path):
    path = tmp_path / "cal.json"
    DeviceProfile.random(3, seed=8).save_json(path)
    with open(path) as fh:
        data = json.load(fh)
    assert data["num_qubits"] == 3
    assert isinstance(data["t1"], list)
