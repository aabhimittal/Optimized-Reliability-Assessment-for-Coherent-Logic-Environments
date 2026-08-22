"""Lightweight quantum circuit representation and random circuit generation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# Gate matrices ---------------------------------------------------------------

_SQRT2_INV = 1.0 / math.sqrt(2.0)

_FIXED_1Q = {
    "i": np.eye(2, dtype=complex),
    "x": np.array([[0, 1], [1, 0]], dtype=complex),
    "y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "z": np.array([[1, 0], [0, -1]], dtype=complex),
    "h": np.array([[_SQRT2_INV, _SQRT2_INV], [_SQRT2_INV, -_SQRT2_INV]], dtype=complex),
    "s": np.array([[1, 0], [0, 1j]], dtype=complex),
    "t": np.array([[1, 0], [0, np.exp(1j * math.pi / 4)]], dtype=complex),
    "sx": 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex),
}

_FIXED_2Q = {
    "cx": np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex
    ),
    "cz": np.diag([1, 1, 1, -1]).astype(complex),
    "swap": np.array(
        [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex
    ),
}

_ROTATIONS = {"rx", "ry", "rz"}

SINGLE_QUBIT_GATES = tuple(sorted(_FIXED_1Q)) + tuple(sorted(_ROTATIONS))
TWO_QUBIT_GATES = tuple(sorted(_FIXED_2Q))


def _rotation_matrix(name: str, theta: float) -> np.ndarray:
    c, s = math.cos(theta / 2.0), math.sin(theta / 2.0)
    if name == "rx":
        return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    if name == "ry":
        return np.array([[c, -s], [s, c]], dtype=complex)
    if name == "rz":
        return np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]], dtype=complex)
    raise ValueError(f"unknown rotation gate: {name}")


@dataclass(frozen=True)
class Gate:
    """A single gate instance in a circuit.

    ``qubits`` holds the target qubit indices (one for single-qubit gates,
    ``(control, target)`` for two-qubit gates). ``param`` is the rotation
    angle for parameterised gates, otherwise ``None``.
    """

    name: str
    qubits: tuple[int, ...]
    param: float | None = None

    def __post_init__(self) -> None:
        if self.name in _FIXED_1Q or self.name in _ROTATIONS:
            if len(self.qubits) != 1:
                raise ValueError(f"gate {self.name!r} expects 1 qubit, got {self.qubits}")
        elif self.name in _FIXED_2Q:
            if len(self.qubits) != 2 or self.qubits[0] == self.qubits[1]:
                raise ValueError(f"gate {self.name!r} expects 2 distinct qubits, got {self.qubits}")
        else:
            raise ValueError(f"unknown gate: {self.name!r}")
        if self.name in _ROTATIONS and self.param is None:
            raise ValueError(f"rotation gate {self.name!r} requires a parameter")

    @property
    def num_qubits(self) -> int:
        return len(self.qubits)

    def matrix(self) -> np.ndarray:
        if self.name in _FIXED_1Q:
            return _FIXED_1Q[self.name]
        if self.name in _ROTATIONS:
            return _rotation_matrix(self.name, float(self.param))
        return _FIXED_2Q[self.name]


@dataclass
class QuantumCircuit:
    """An ordered list of gates acting on ``num_qubits`` qubits."""

    num_qubits: int
    gates: list[Gate] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.num_qubits < 1:
            raise ValueError("num_qubits must be >= 1")
        for gate in self.gates:
            self._check_gate(gate)

    def _check_gate(self, gate: Gate) -> None:
        for q in gate.qubits:
            if not 0 <= q < self.num_qubits:
                raise ValueError(
                    f"gate {gate.name!r} targets qubit {q}, "
                    f"but circuit has {self.num_qubits} qubits"
                )

    def add(self, name: str, *qubits: int, param: float | None = None) -> QuantumCircuit:
        gate = Gate(name, tuple(qubits), param)
        self._check_gate(gate)
        self.gates.append(gate)
        return self

    @property
    def num_gates(self) -> int:
        return len(self.gates)

    @property
    def num_two_qubit_gates(self) -> int:
        return sum(1 for g in self.gates if g.num_qubits == 2)

    def depth(self) -> int:
        """Circuit depth: length of the longest path of dependent gates."""
        frontier = [0] * self.num_qubits
        for gate in self.gates:
            layer = 1 + max(frontier[q] for q in gate.qubits)
            for q in gate.qubits:
                frontier[q] = layer
        return max(frontier, default=0)

    def layers(self) -> list[list[Gate]]:
        """Greedy as-soon-as-possible partition into non-overlapping gate layers.

        ``len(circuit.layers()) == circuit.depth()``. Simulation and timing
        both schedule against this partition, so they stay consistent.
        """
        layers: list[list[Gate]] = []
        frontier = [0] * self.num_qubits
        for gate in self.gates:
            layer_idx = max(frontier[q] for q in gate.qubits)
            while len(layers) <= layer_idx:
                layers.append([])
            layers[layer_idx].append(gate)
            for q in gate.qubits:
                frontier[q] = layer_idx + 1
        return layers

    def gate_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for gate in self.gates:
            counts[gate.name] = counts.get(gate.name, 0) + 1
        return counts

    def __repr__(self) -> str:
        return f"QuantumCircuit(num_qubits={self.num_qubits}, num_gates={self.num_gates}, depth={self.depth()})"


def random_circuit(
    num_qubits: int,
    depth: int,
    *,
    two_qubit_prob: float = 0.3,
    coupling_map: list[tuple[int, int]] | None = None,
    seed: int | np.random.Generator | None = None,
) -> QuantumCircuit:
    """Generate a random circuit of roughly the requested depth.

    Each layer places gates on as many qubits as possible: with probability
    ``two_qubit_prob`` a two-qubit gate on an available coupled pair,
    otherwise a random single-qubit gate.
    """
    if num_qubits < 1:
        raise ValueError("num_qubits must be >= 1")
    rng = np.random.default_rng(seed)
    if coupling_map is None:
        coupling_map = [(i, i + 1) for i in range(num_qubits - 1)]

    one_q_choices = ("h", "x", "y", "z", "s", "t", "sx", "rx", "ry", "rz")
    two_q_choices = ("cx", "cz")

    circuit = QuantumCircuit(num_qubits)
    for _ in range(depth):
        free = set(range(num_qubits))
        while free:
            pairs = [p for p in coupling_map if p[0] in free and p[1] in free]
            if pairs and num_qubits >= 2 and rng.random() < two_qubit_prob:
                a, b = pairs[rng.integers(len(pairs))]
                circuit.add(str(rng.choice(two_q_choices)), int(a), int(b))
                free -= {a, b}
            else:
                q = int(rng.choice(sorted(free)))
                name = str(rng.choice(one_q_choices))
                param = float(rng.uniform(0, 2 * math.pi)) if name in _ROTATIONS else None
                circuit.add(name, q, param=param)
                free.discard(q)
    return circuit
