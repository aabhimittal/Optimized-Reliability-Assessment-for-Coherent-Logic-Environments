"""Physics-informed feature extraction for circuit + device pairs.

The features summarise everything the ML model needs to know about how a
circuit will interact with a device's noise: error accumulation, decoherence
exposure, entangling structure, hardware heterogeneity, and readout quality.

Two design decisions matter for industrial use:

* **Per-qubit, not averaged.** Survival probabilities are accumulated over the
  actual qubits and coupled pairs a circuit touches. A single bad qubit
  dominates a circuit's fidelity, and an average over the device hides it.
* **Log-space alongside linear.** For deep circuits the linear survival
  probability underflows to exactly ``0.0``, destroying the gradient the model
  needs. Every survival feature therefore has a log-space twin that stays
  finite and informative no matter how deep the circuit is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from oracle_q.circuits import QuantumCircuit
from oracle_q.device import DeviceProfile

#: Bumped whenever :data:`FEATURE_NAMES` changes. Model artifacts record the
#: version they were trained against so stale models fail loudly.
FEATURE_SCHEMA_VERSION = 2

FEATURE_NAMES = (
    # -- circuit size and shape
    "num_qubits",
    "depth",
    "num_gates",
    "num_1q_gates",
    "num_2q_gates",
    "entangling_density",
    # -- gate error budget
    "expected_gate_error_sum",
    "mean_gate_error_1q",
    "mean_gate_error_2q",
    "max_gate_error_2q",
    "gate_error_2q_spread",
    "analytic_gate_survival",
    "log_gate_survival",
    # -- decoherence exposure
    "total_duration_us",
    "duration_over_mean_t1",
    "duration_over_min_t1",
    "duration_over_mean_t2",
    "analytic_decoherence_survival",
    "log_decoherence_survival",
    # -- combined analytic baseline
    "analytic_fidelity",
    "log_analytic_fidelity",
    # -- readout and coherence quality
    "mean_readout_error",
    "max_readout_error",
    "mean_t2_over_t1",
)

# Probabilities are clamped away from 1 before taking logs so a fully
# depolarizing gate yields a large finite penalty instead of -inf.
_MAX_ERROR = 1.0 - 1e-12


def _log1m(prob: float) -> float:
    """``log(1 - prob)``, clamped to stay finite for ``prob -> 1``."""
    return math.log1p(-min(max(prob, 0.0), _MAX_ERROR))


@dataclass(frozen=True)
class NoiseBudget:
    """Log-space decomposition of a circuit's expected infidelity.

    Every field is a non-negative "cost" in nats: the negative log of that
    channel's survival probability. Costs are additive, which is what makes
    attribution (:mod:`oracle_q.attribution`) well defined.
    """

    gate_1q: float
    gate_2q: float
    amplitude_damping: float
    dephasing: float
    readout: float
    per_qubit: dict[int, float]
    duration_us: float

    @property
    def gate_total(self) -> float:
        return self.gate_1q + self.gate_2q

    @property
    def decoherence_total(self) -> float:
        return self.amplitude_damping + self.dephasing

    @property
    def state_cost(self) -> float:
        """Total cost of everything that degrades the state before measurement."""
        return self.gate_total + self.decoherence_total

    @property
    def total_cost(self) -> float:
        """State cost plus readout, i.e. the end-to-end measurement cost."""
        return self.state_cost + self.readout

    def channel_costs(self) -> dict[str, float]:
        return {
            "gate_1q": self.gate_1q,
            "gate_2q": self.gate_2q,
            "amplitude_damping": self.amplitude_damping,
            "dephasing": self.dephasing,
            "readout": self.readout,
        }


def _check_fits(circuit: QuantumCircuit, device: DeviceProfile) -> None:
    if circuit.num_qubits > device.num_qubits:
        raise ValueError(
            f"circuit needs {circuit.num_qubits} qubits but device "
            f"{device.name!r} has only {device.num_qubits}; "
            "map the circuit onto the device first (see oracle_q.layout)"
        )


def circuit_duration_us(circuit: QuantumCircuit, device: DeviceProfile) -> float:
    """Wall-clock duration of ``circuit`` on ``device``.

    Each layer costs the two-qubit gate time if it contains any two-qubit
    gate, otherwise the single-qubit gate time — the same schedule the
    simulator uses.
    """
    return sum(
        device.gate_time_2q
        if any(g.num_qubits == 2 for g in layer)
        else device.gate_time_1q
        for layer in circuit.layers()
    )


def noise_budget(circuit: QuantumCircuit, device: DeviceProfile) -> NoiseBudget:
    """Accumulate the per-channel, per-qubit log-space error budget.

    This is the physical core shared by the analytic baseline, the feature
    vector, and error attribution.
    """
    _check_fits(circuit, device)

    per_qubit: dict[int, float] = dict.fromkeys(range(circuit.num_qubits), 0.0)
    gate_1q_cost = 0.0
    gate_2q_cost = 0.0

    for gate in circuit.gates:
        if gate.num_qubits == 2:
            error = device.error_2q(*gate.qubits)
            cost = -_log1m(error)
            gate_2q_cost += cost
            # Split a two-qubit gate's cost evenly between its endpoints.
            for q in gate.qubits:
                per_qubit[q] += cost / 2
        else:
            error = device.error_1q(gate.qubits[0])
            cost = -_log1m(error)
            gate_1q_cost += cost
            per_qubit[gate.qubits[0]] += cost

    duration = circuit_duration_us(circuit, device)
    amplitude_cost = 0.0
    dephasing_cost = 0.0
    readout_cost = 0.0
    for q in range(circuit.num_qubits):
        amp = duration / device.t1[q]
        deph = duration * device.dephasing_rate(q)
        ro = -_log1m(device.readout_error[q])
        amplitude_cost += amp
        dephasing_cost += deph
        readout_cost += ro
        per_qubit[q] += amp + deph

    return NoiseBudget(
        gate_1q=gate_1q_cost,
        gate_2q=gate_2q_cost,
        amplitude_damping=amplitude_cost,
        dephasing=dephasing_cost,
        readout=readout_cost,
        per_qubit=per_qubit,
        duration_us=duration,
    )


def extract_features(circuit: QuantumCircuit, device: DeviceProfile) -> np.ndarray:
    """Return the feature vector (aligned with :data:`FEATURE_NAMES`)."""
    _check_fits(circuit, device)
    budget = noise_budget(circuit, device)

    n = circuit.num_qubits
    depth = circuit.depth()
    n_2q = circuit.num_two_qubit_gates
    n_1q = circuit.num_gates - n_2q

    errors_1q = [device.error_1q(g.qubits[0]) for g in circuit.gates if g.num_qubits == 1]
    errors_2q = [device.error_2q(*g.qubits) for g in circuit.gates if g.num_qubits == 2]
    # Circuits with no gates of a kind contribute no error of that kind.
    mean_1q = float(np.mean(errors_1q)) if errors_1q else 0.0
    mean_2q = float(np.mean(errors_2q)) if errors_2q else 0.0
    max_2q = float(np.max(errors_2q)) if errors_2q else 0.0
    spread_2q = float(np.std(errors_2q)) if errors_2q else 0.0

    log_gate_survival = -budget.gate_total
    log_decoherence_survival = -budget.decoherence_total
    log_fidelity = log_gate_survival + log_decoherence_survival

    t1 = np.asarray(device.t1[:n], dtype=float)
    t2 = np.asarray(device.t2[:n], dtype=float)
    readout = np.asarray(device.readout_error[:n], dtype=float)
    duration = budget.duration_us

    return np.array(
        [
            float(n),
            float(depth),
            float(circuit.num_gates),
            float(n_1q),
            float(n_2q),
            n_2q / max(n * depth, 1),
            n_1q * mean_1q + n_2q * mean_2q,
            mean_1q,
            mean_2q,
            max_2q,
            spread_2q,
            math.exp(log_gate_survival),
            log_gate_survival,
            duration,
            duration / float(t1.mean()),
            duration / float(t1.min()),
            duration / float(t2.mean()),
            math.exp(log_decoherence_survival),
            log_decoherence_survival,
            math.exp(log_fidelity),
            log_fidelity,
            float(readout.mean()),
            float(readout.max()),
            float(np.mean(t2 / t1)),
        ]
    )


def analytic_fidelity_estimate(circuit: QuantumCircuit, device: DeviceProfile) -> float:
    """Closed-form first-order fidelity estimate (the non-ML baseline).

    Multiplies independent survival probabilities of every gate and of
    decoherence over the circuit duration, accumulated per qubit. Ignores
    error correlations, error cancellation, and state-dependence — exactly the
    effects the ML model learns to correct for.

    Readout error is deliberately excluded: the target label is the
    pre-measurement state fidelity. Use
    :func:`analytic_success_probability` for the end-to-end quantity.
    """
    budget = noise_budget(circuit, device)
    return math.exp(-budget.state_cost)


def analytic_success_probability(circuit: QuantumCircuit, device: DeviceProfile) -> float:
    """End-to-end estimate including readout: state fidelity times readout survival."""
    budget = noise_budget(circuit, device)
    return math.exp(-budget.total_cost)


def log_analytic_fidelity(circuit: QuantumCircuit, device: DeviceProfile) -> float:
    """Log of :func:`analytic_fidelity_estimate`, finite even when it underflows.

    A 100k-gate circuit has a fidelity far below the smallest representable
    float. In linear space that is ``0.0`` for every such circuit; in log space
    they remain distinguishable and rankable.
    """
    return -noise_budget(circuit, device).state_cost
