"""Statevector simulation with Monte Carlo quantum-trajectory noise.

The noisy simulator models three physical error mechanisms derived from a
:class:`~oracle_q.device.DeviceProfile`:

* **Gate errors** - depolarizing noise after every gate (per involved qubit).
* **Decoherence** - amplitude damping (T1) and pure dephasing (T2) applied to
  every qubit for the duration of each circuit layer, via proper Kraus
  quantum trajectories (jump / no-jump branching).
* **Readout errors** - classical bit flips on measurement outcomes.

Averaging ``|<psi_ideal|psi_traj>|^2`` over trajectories gives an unbiased
estimate of the circuit fidelity ``<psi_ideal| rho |psi_ideal>``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from oracle_q.circuits import Gate, QuantumCircuit
from oracle_q.device import DeviceProfile

_PAULIS = {
    "x": np.array([[0, 1], [1, 0]], dtype=complex),
    "y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def _apply_1q(state: np.ndarray, matrix: np.ndarray, qubit: int) -> np.ndarray:
    """Apply a 2x2 matrix to ``qubit`` of a statevector shaped (2,)*n."""
    state = np.tensordot(matrix, state, axes=([1], [qubit]))
    return np.moveaxis(state, 0, qubit)


def _apply_2q(state: np.ndarray, matrix: np.ndarray, q0: int, q1: int) -> np.ndarray:
    """Apply a 4x4 matrix to qubits (q0, q1) of a statevector shaped (2,)*n."""
    tensor = matrix.reshape(2, 2, 2, 2)
    state = np.tensordot(tensor, state, axes=([2, 3], [q0, q1]))
    return np.moveaxis(state, [0, 1], [q0, q1])


def _apply_gate(state: np.ndarray, gate: Gate) -> np.ndarray:
    if gate.num_qubits == 1:
        return _apply_1q(state, gate.matrix(), gate.qubits[0])
    return _apply_2q(state, gate.matrix(), gate.qubits[0], gate.qubits[1])


def _initial_state(num_qubits: int) -> np.ndarray:
    state = np.zeros((2,) * num_qubits, dtype=complex)
    state[(0,) * num_qubits] = 1.0
    return state


def simulate_ideal(circuit: QuantumCircuit) -> np.ndarray:
    """Noiseless statevector of ``circuit`` starting from |0...0>, shape (2**n,)."""
    state = _initial_state(circuit.num_qubits)
    for gate in circuit.gates:
        state = _apply_gate(state, gate)
    return state.reshape(-1)


@dataclass
class SimulationResult:
    fidelity: float
    fidelity_std_error: float
    num_trajectories: int
    counts: dict[str, int] | None = None

    def success_probability(self, ideal_state: np.ndarray) -> float:
        """Probability that a sampled (noisy) outcome is one the ideal circuit
        could produce with probability > 1e-9."""
        if not self.counts:
            raise ValueError("result has no measurement counts")
        probs = np.abs(ideal_state) ** 2
        total = sum(self.counts.values())
        good = sum(
            c for bits, c in self.counts.items() if probs[int(bits, 2)] > 1e-9
        )
        return good / total


class NoisySimulator:
    """Monte Carlo trajectory simulator for a circuit on a given device."""

    def __init__(self, device: DeviceProfile, seed: int | np.random.Generator | None = None):
        self.device = device
        self.rng = np.random.default_rng(seed)

    # -- noise primitives -----------------------------------------------------

    def _depolarize(self, state: np.ndarray, qubit: int, prob: float) -> np.ndarray:
        if prob > 0 and self.rng.random() < prob:
            pauli = _PAULIS[self.rng.choice(("x", "y", "z"))]
            state = _apply_1q(state, pauli, qubit)
        return state

    def _kraus_trajectory(
        self, state: np.ndarray, kraus_ops: list[np.ndarray], qubit: int
    ) -> np.ndarray:
        """Pick a Kraus branch with its Born probability and renormalize."""
        branches = [_apply_1q(state, k, qubit) for k in kraus_ops]
        norms = np.array([float(np.vdot(b, b).real) for b in branches])
        total = norms.sum()
        if total <= 0:
            return state
        idx = self.rng.choice(len(branches), p=norms / total)
        return branches[idx] / np.sqrt(norms[idx])

    def _amplitude_damp(self, state: np.ndarray, qubit: int, gamma: float) -> np.ndarray:
        if gamma <= 0:
            return state
        k0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
        k1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
        return self._kraus_trajectory(state, [k0, k1], qubit)

    def _dephase(self, state: np.ndarray, qubit: int, prob: float) -> np.ndarray:
        if prob > 0 and self.rng.random() < prob:
            state = _apply_1q(state, _PAULIS["z"], qubit)
        return state

    # -- trajectory execution -------------------------------------------------

    def _run_trajectory(self, circuit: QuantumCircuit) -> np.ndarray:
        dev = self.device
        state = _initial_state(circuit.num_qubits)
        for layer in circuit.layers():
            has_2q = any(g.num_qubits == 2 for g in layer)
            duration = dev.gate_time_2q if has_2q else dev.gate_time_1q
            for gate in layer:
                state = _apply_gate(state, gate)
                # Per-qubit / per-pair calibration where available, else the
                # device-wide default.
                p_err = (
                    dev.error_2q(*gate.qubits)
                    if gate.num_qubits == 2
                    else dev.error_1q(gate.qubits[0])
                )
                for q in gate.qubits:
                    state = self._depolarize(state, q, p_err)
            for q in range(circuit.num_qubits):
                p_amp, p_phase = dev.idle_error_probs(q, duration)
                state = self._amplitude_damp(state, q, p_amp)
                state = self._dephase(state, q, p_phase)
        return state

    # -- public API -----------------------------------------------------------

    def estimate_fidelity(
        self, circuit: QuantumCircuit, num_trajectories: int = 100
    ) -> SimulationResult:
        """Estimate ``<psi_ideal| rho_noisy |psi_ideal>`` by trajectory averaging."""
        if num_trajectories < 1:
            raise ValueError("num_trajectories must be >= 1")
        ideal = simulate_ideal(circuit)
        overlaps = np.empty(num_trajectories)
        for i in range(num_trajectories):
            traj = self._run_trajectory(circuit).reshape(-1)
            overlaps[i] = np.abs(np.vdot(ideal, traj)) ** 2
        # An overlap is a probability, but finite-precision arithmetic over a
        # long trajectory can land a hair outside [0, 1]. Left unclamped those
        # excursions propagate into labels and break downstream invariants.
        np.clip(overlaps, 0.0, 1.0, out=overlaps)
        std_err = (
            float(overlaps.std(ddof=1) / np.sqrt(num_trajectories))
            if num_trajectories > 1
            else 0.0
        )
        return SimulationResult(
            fidelity=float(np.clip(overlaps.mean(), 0.0, 1.0)),
            fidelity_std_error=std_err,
            num_trajectories=num_trajectories,
        )

    def sample_counts(self, circuit: QuantumCircuit, shots: int = 1024) -> dict[str, int]:
        """Sample measurement outcomes (with readout error), one trajectory per shot."""
        n = circuit.num_qubits
        counts: dict[str, int] = {}
        for _ in range(shots):
            state = self._run_trajectory(circuit).reshape(-1)
            probs = np.abs(state) ** 2
            probs = probs / probs.sum()
            outcome = int(self.rng.choice(len(probs), p=probs))
            bits = list(format(outcome, f"0{n}b"))
            for q in range(n):
                if self.rng.random() < self.device.readout_error[q]:
                    bits[q] = "1" if bits[q] == "0" else "0"
            key = "".join(bits)
            counts[key] = counts.get(key, 0) + 1
        return counts
