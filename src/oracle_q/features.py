"""Physics-informed feature extraction for circuit + device pairs.

The features summarise everything the ML model needs to know about how a
circuit will interact with a device's noise: error accumulation, decoherence
exposure, entangling structure, and readout quality.
"""

from __future__ import annotations

import numpy as np

from oracle_q.circuits import QuantumCircuit
from oracle_q.device import DeviceProfile

FEATURE_NAMES = (
    "num_qubits",
    "depth",
    "num_gates",
    "num_1q_gates",
    "num_2q_gates",
    "entangling_density",
    "expected_gate_error_sum",
    "analytic_gate_survival",
    "total_duration_us",
    "duration_over_mean_t1",
    "duration_over_mean_t2",
    "analytic_decoherence_survival",
    "mean_readout_error",
    "max_readout_error",
    "gate_error_1q",
    "gate_error_2q",
)


def _circuit_duration_us(circuit: QuantumCircuit, device: DeviceProfile) -> float:
    """Total wall-clock duration: sum of per-layer durations."""
    frontier = [0] * circuit.num_qubits
    layer_has_2q: list[bool] = []
    for gate in circuit.gates:
        layer_idx = max(frontier[q] for q in gate.qubits)
        while len(layer_has_2q) <= layer_idx:
            layer_has_2q.append(False)
        if gate.num_qubits == 2:
            layer_has_2q[layer_idx] = True
        for q in gate.qubits:
            frontier[q] = layer_idx + 1
    return sum(
        device.gate_time_2q if has_2q else device.gate_time_1q for has_2q in layer_has_2q
    )


def extract_features(circuit: QuantumCircuit, device: DeviceProfile) -> np.ndarray:
    """Return the feature vector (aligned with :data:`FEATURE_NAMES`)."""
    n = circuit.num_qubits
    depth = circuit.depth()
    n_2q = circuit.num_two_qubit_gates
    n_1q = circuit.num_gates - n_2q

    err_sum = n_1q * device.gate_error_1q + n_2q * device.gate_error_2q
    gate_survival = (1.0 - device.gate_error_1q) ** n_1q * (1.0 - device.gate_error_2q) ** n_2q

    duration = _circuit_duration_us(circuit, device)
    mean_t1 = float(np.mean(device.t1))
    mean_t2 = float(np.mean(device.t2))
    # Each of the n qubits idles for the full circuit duration.
    decoherence_survival = float(
        np.exp(-n * duration / mean_t1) * np.exp(-n * duration * max(1 / mean_t2 - 0.5 / mean_t1, 0.0))
    )

    entangling_density = n_2q / max(n * depth, 1)

    return np.array(
        [
            float(n),
            float(depth),
            float(circuit.num_gates),
            float(n_1q),
            float(n_2q),
            entangling_density,
            err_sum,
            gate_survival,
            duration,
            duration / mean_t1,
            duration / mean_t2,
            decoherence_survival,
            float(np.mean(device.readout_error)),
            float(np.max(device.readout_error)),
            device.gate_error_1q,
            device.gate_error_2q,
        ]
    )


def analytic_fidelity_estimate(circuit: QuantumCircuit, device: DeviceProfile) -> float:
    """Closed-form first-order fidelity estimate (the non-ML baseline).

    Multiplies independent survival probabilities of every gate and of
    decoherence over the circuit duration. Ignores error correlations,
    error cancellation, and state-dependence - exactly the effects the
    ML model learns to correct for.
    """
    features = extract_features(circuit, device)
    gate_survival = features[list(FEATURE_NAMES).index("analytic_gate_survival")]
    decoherence_survival = features[list(FEATURE_NAMES).index("analytic_decoherence_survival")]
    return float(gate_survival * decoherence_survival)
