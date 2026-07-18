"""Labeled dataset generation: (circuit, device) features -> simulated fidelity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from oracle_q.circuits import random_circuit
from oracle_q.device import DeviceProfile
from oracle_q.features import FEATURE_NAMES, extract_features
from oracle_q.simulator import NoisySimulator


@dataclass
class Dataset:
    features: np.ndarray  # shape (n_samples, n_features)
    labels: np.ndarray  # shape (n_samples,), trajectory-estimated fidelities

    def save(self, path: str) -> None:
        np.savez_compressed(path, features=self.features, labels=self.labels)

    @classmethod
    def load(cls, path: str) -> Dataset:
        data = np.load(path)
        return cls(features=data["features"], labels=data["labels"])

    def __len__(self) -> int:
        return len(self.labels)


def generate_dataset(
    num_samples: int,
    *,
    qubit_range: tuple[int, int] = (2, 6),
    depth_range: tuple[int, int] = (2, 20),
    num_trajectories: int = 60,
    seed: int | None = None,
    progress: bool = False,
) -> Dataset:
    """Generate ``num_samples`` random (circuit, device) pairs with fidelity labels.

    Each sample draws a fresh random device profile and a random circuit, then
    estimates the circuit fidelity with the trajectory simulator.
    """
    rng = np.random.default_rng(seed)
    features = np.empty((num_samples, len(FEATURE_NAMES)))
    labels = np.empty(num_samples)

    for i in range(num_samples):
        n = int(rng.integers(qubit_range[0], qubit_range[1] + 1))
        depth = int(rng.integers(depth_range[0], depth_range[1] + 1))
        device = DeviceProfile.random(n, seed=rng)
        circuit = random_circuit(
            n,
            depth,
            two_qubit_prob=float(rng.uniform(0.1, 0.6)),
            seed=rng,
        )
        sim = NoisySimulator(device, seed=rng)
        result = sim.estimate_fidelity(circuit, num_trajectories=num_trajectories)
        features[i] = extract_features(circuit, device)
        labels[i] = result.fidelity
        if progress and (i + 1) % max(num_samples // 10, 1) == 0:
            print(f"  generated {i + 1}/{num_samples} samples")

    return Dataset(features=features, labels=labels)
