import json

import numpy as np
import pytest

from oracle_q.cli import main
from oracle_q.dataset import Dataset
from oracle_q.device import DeviceProfile


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "oracle-q" in capsys.readouterr().out


def test_assess_smoke(capsys):
    rc = main([
        "assess", "--qubits", "3", "--depth", "5", "--device", "superconducting",
        "--simulate", "--trajectories", "20", "--attribute", "--seed", "0",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Analytic first-order fidelity estimate" in out
    assert "Analytic end-to-end success probability" in out
    assert "Simulated fidelity" in out
    assert "Error budget" in out


def test_full_pipeline_dataset_train_assess(tmp_path, capsys):
    dataset_path = str(tmp_path / "data.npz")
    model_path = str(tmp_path / "model.pkl")

    rc = main([
        "generate-dataset", "--samples", "40", "--out", dataset_path,
        "--trajectories", "15", "--min-qubits", "2", "--max-qubits", "3",
        "--max-depth", "8", "--seed", "1",
    ])
    assert rc == 0
    dataset = Dataset.load(dataset_path)
    assert len(dataset) == 40
    assert np.all((dataset.labels >= 0) & (dataset.labels <= 1))

    rc = main(["train", "--dataset", dataset_path, "--out", model_path, "--seed", "0"])
    assert rc == 0
    assert "Held-out metrics" in capsys.readouterr().out

    rc = main(["assess", "--qubits", "3", "--depth", "5", "--model", model_path, "--seed", "2"])
    assert rc == 0
    assert "ML-predicted fidelity" in capsys.readouterr().out


def test_train_with_conformal_calibration(tmp_path, capsys):
    dataset_path = str(tmp_path / "data.npz")
    main([
        "generate-dataset", "--samples", "60", "--out", dataset_path,
        "--trajectories", "10", "--min-qubits", "2", "--max-qubits", "3",
        "--max-depth", "8", "--seed", "3",
    ])
    capsys.readouterr()

    rc = main([
        "train", "--dataset", dataset_path, "--out", str(tmp_path / "m.pkl"),
        "--calibrate", "--seed", "0",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Conformal calibration" in out
    assert "empirical" in out


def test_attribute_command(capsys):
    rc = main(["attribute", "--qubits", "3", "--depth", "8", "--seed", "0"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "by channel" in out
    assert "worst qubits" in out


def test_decoder_benchmark_smoke(capsys):
    rc = main([
        "decoder-benchmark", "--distance", "3", "--error-prob", "0.1",
        "--train-samples", "4000", "--trials", "5000", "--seed", "0",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "majority-vote decoder logical error rate" in out
    assert "neural decoder logical error rate" in out


# -- calibration file workflows ----------------------------------------------


def test_validate_accepts_a_healthy_profile(capsys):
    rc = main(["validate", "--device", "superconducting", "--qubits", "3"])
    assert rc == 0
    assert "OK" in capsys.readouterr().out


def test_validate_rejects_a_broken_profile_and_can_repair_it(tmp_path, capsys):
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps({
        "name": "broken", "num_qubits": 2,
        "t1": [100.0, 100.0], "t2": [80.0, 500.0],  # second violates T2 <= 2*T1
        "readout_error": [0.02, 0.02],
        "gate_error_1q": 1e-3, "gate_error_2q": 1e-2,
    }))

    assert main(["validate", "--device-file", str(broken)]) == 1
    assert "t2_exceeds_2t1" in capsys.readouterr().out

    repaired = tmp_path / "fixed.json"
    rc = main([
        "validate", "--device-file", str(broken), "--sanitize", "--out", str(repaired)
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Sanitized" in out
    assert "After sanitization: valid" in out
    assert DeviceProfile.load_json(repaired).t2[1] == pytest.approx(200.0)


def test_drift_command(tmp_path, capsys):
    reference = DeviceProfile.superconducting_like(3)
    reference.save_json(tmp_path / "ref.json")
    drifted = DeviceProfile(
        name="drifted", num_qubits=3, t1=[100.0, 30.0, 100.0], t2=[80.0, 25.0, 80.0],
        readout_error=[0.015] * 3, gate_error_1q=3e-4, gate_error_2q=8e-3,
    )
    drifted.save_json(tmp_path / "cur.json")

    rc = main([
        "drift", "--reference", str(tmp_path / "ref.json"),
        "--current", str(tmp_path / "cur.json"), "--qubits", "3",
    ])
    assert rc == 1  # major drift is a non-zero exit for CI gating
    out = capsys.readouterr().out
    assert "Drift report" in out
    assert "major" in out
    assert "probe circuit fidelity" in out


def test_drift_command_reports_stability(tmp_path, capsys):
    device = DeviceProfile.superconducting_like(3)
    device.save_json(tmp_path / "a.json")
    device.save_json(tmp_path / "b.json")
    rc = main([
        "drift", "--reference", str(tmp_path / "a.json"),
        "--current", str(tmp_path / "b.json"), "--probe-depth", "0",
    ])
    assert rc == 0
    assert "no metric moved" in capsys.readouterr().out


# -- layout and fleet ---------------------------------------------------------


def test_layout_command(capsys):
    rc = main([
        "layout", "--qubits", "2", "--depth", "6", "--device", "random",
        "--device-qubits", "6", "--seed", "0",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Layout search" in out
    assert "optimized" in out


def test_layout_command_with_simulation(capsys):
    rc = main([
        "layout", "--qubits", "2", "--depth", "4", "--device", "random",
        "--device-qubits", "5", "--simulate", "--trajectories", "30", "--seed", "0",
    ])
    assert rc == 0
    assert "Simulated verification" in capsys.readouterr().out


def test_fleet_command(capsys):
    rc = main([
        "fleet", "--qubits", "3", "--depth", "6", "--num-devices", "3",
        "--device-qubits", "5", "--seed", "0",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Ranking" in out
    assert "Selected:" in out
    assert "Shots for" in out


def test_fleet_command_flags_an_unmet_fidelity_floor(capsys):
    rc = main([
        "fleet", "--qubits", "3", "--depth", "25", "--two-qubit-prob", "0.6",
        "--num-devices", "2", "--device-qubits", "4", "--min-fidelity", "0.999",
        "--seed", "0",
    ])
    assert rc == 1
    assert "below the requested floor" in capsys.readouterr().out


def test_fleet_command_reads_calibration_files(tmp_path, capsys):
    for index in range(2):
        DeviceProfile.random(4, seed=index).save_json(tmp_path / f"d{index}.json")
    rc = main([
        "fleet", "--qubits", "2", "--depth", "4",
        "--device-files", str(tmp_path / "d0.json"), str(tmp_path / "d1.json"),
        "--seed", "0",
    ])
    assert rc == 0
    assert "Ranking 2 device(s)" in capsys.readouterr().out
