import numpy as np

from oracle_q.cli import main
from oracle_q.dataset import Dataset


def test_version(capsys):
    try:
        main(["--version"])
    except SystemExit as exc:
        assert exc.code == 0
    assert "oracle-q" in capsys.readouterr().out


def test_assess_smoke(capsys):
    rc = main(
        [
            "assess",
            "--qubits", "3",
            "--depth", "5",
            "--device", "superconducting",
            "--simulate",
            "--trajectories", "20",
            "--seed", "0",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Analytic first-order fidelity estimate" in out
    assert "Simulated fidelity" in out


def test_full_pipeline_dataset_train_assess(tmp_path, capsys):
    dataset_path = str(tmp_path / "data.npz")
    model_path = str(tmp_path / "model.pkl")

    rc = main(
        [
            "generate-dataset",
            "--samples", "40",
            "--out", dataset_path,
            "--trajectories", "15",
            "--min-qubits", "2",
            "--max-qubits", "3",
            "--max-depth", "8",
            "--seed", "1",
        ]
    )
    assert rc == 0
    dataset = Dataset.load(dataset_path)
    assert len(dataset) == 40
    assert np.all((dataset.labels >= 0) & (dataset.labels <= 1))

    rc = main(["train", "--dataset", dataset_path, "--out", model_path, "--seed", "0"])
    assert rc == 0
    assert "Held-out metrics" in capsys.readouterr().out

    rc = main(
        [
            "assess",
            "--qubits", "3",
            "--depth", "5",
            "--model", model_path,
            "--seed", "2",
        ]
    )
    assert rc == 0
    assert "ML-predicted fidelity" in capsys.readouterr().out


def test_decoder_benchmark_smoke(capsys):
    rc = main(
        [
            "decoder-benchmark",
            "--distance", "3",
            "--error-prob", "0.1",
            "--train-samples", "4000",
            "--trials", "5000",
            "--seed", "0",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "majority-vote decoder logical error rate" in out
    assert "neural decoder logical error rate" in out
