"""Noise-aware qubit layout selection.

A logical circuit needing ``n`` qubits can be placed on an ``N``-qubit device
in ``N!/(N-n)!`` ways. On a heterogeneous device those placements differ
enormously in reliability: the best two-qubit link on a chip is routinely an
order of magnitude cleaner than the worst, and one short-T1 qubit can dominate
a circuit's whole error budget. Choosing the placement is one of the highest
leverage decisions in a compilation pipeline, and it is pure software — no
extra shots, no hardware changes.

:func:`optimize_layout` searches the placement space against the same
log-space cost model the rest of ORACLE uses, exhaustively when the space is
small and by simulated annealing when it is not. Connectivity is enforced:
every two-qubit gate must land on a coupled pair.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import permutations

import numpy as np

from oracle_q.circuits import QuantumCircuit
from oracle_q.device import DeviceProfile
from oracle_q.features import circuit_duration_us

#: Cost in nats charged per two-qubit gate that lands on an uncoupled pair.
#: Large enough to dominate any real noise cost, so the search always prefers
#: a feasible layout when one exists, but finite so annealing can traverse
#: infeasible regions on the way to a good solution.
CONNECTIVITY_PENALTY = 100.0


class LayoutError(ValueError):
    """Raised when no valid placement of a circuit on a device exists."""


@dataclass(frozen=True)
class Layout:
    """A placement of logical qubits onto physical qubits.

    ``mapping[i]`` is the physical qubit hosting logical qubit ``i``.
    """

    mapping: tuple[int, ...]
    cost: float
    num_violations: int

    @property
    def feasible(self) -> bool:
        """Whether every two-qubit gate lands on a coupled pair."""
        return self.num_violations == 0

    @property
    def estimated_fidelity(self) -> float:
        """Fidelity implied by the layout's error cost (0 if infeasible)."""
        if not self.feasible:
            return 0.0
        return math.exp(-self.cost)

    def __str__(self) -> str:
        status = "feasible" if self.feasible else f"{self.num_violations} violation(s)"
        return f"Layout(mapping={self.mapping}, fidelity~{self.estimated_fidelity:.4f}, {status})"


@dataclass
class LayoutResult:
    """Outcome of a layout search, including the baseline it improved on."""

    best: Layout
    trivial: Layout
    search_method: str
    num_candidates_evaluated: int

    @property
    def fidelity_gain(self) -> float:
        """Absolute estimated-fidelity improvement over the trivial layout."""
        return self.best.estimated_fidelity - self.trivial.estimated_fidelity

    @property
    def error_reduction(self) -> float:
        """Fraction of the trivial layout's infidelity removed, in ``[0, 1]``.

        Zero when the trivial layout is already optimal (or already perfect).
        """
        baseline = 1.0 - self.trivial.estimated_fidelity
        if baseline <= 0:
            return 0.0
        return max(0.0, self.fidelity_gain / baseline)

    def report(self) -> str:
        lines = [
            f"Layout search ({self.search_method}, "
            f"{self.num_candidates_evaluated} candidates evaluated)",
            f"  trivial   : {self.trivial}",
            f"  optimized : {self.best}",
        ]
        if self.best.feasible and self.trivial.feasible:
            lines.append(
                f"  gain      : +{self.fidelity_gain:.4f} fidelity "
                f"({100 * self.error_reduction:.1f}% of the error removed)"
            )
        return "\n".join(lines)


def interaction_pairs(circuit: QuantumCircuit) -> list[tuple[int, int]]:
    """Distinct logical qubit pairs connected by a two-qubit gate."""
    seen: set[tuple[int, int]] = set()
    for gate in circuit.gates:
        if gate.num_qubits == 2:
            a, b = gate.qubits
            seen.add((min(a, b), max(a, b)))
    return sorted(seen)


def layout_cost(
    circuit: QuantumCircuit,
    device: DeviceProfile,
    mapping: tuple[int, ...] | list[int],
    *,
    include_readout: bool = True,
) -> tuple[float, int]:
    """Log-space error cost of placing ``circuit`` on ``device`` via ``mapping``.

    Returns ``(cost, num_violations)``. The cost counts gate errors on the
    mapped qubits, decoherence on the *used* physical qubits only, and
    optionally readout. Idle physical qubits outside the mapping stay in
    ``|0>``, where neither damping nor dephasing does anything, so they are
    correctly excluded.
    """
    if len(mapping) != circuit.num_qubits:
        raise ValueError(
            f"mapping has {len(mapping)} entries but circuit has {circuit.num_qubits} qubits"
        )
    if len(set(mapping)) != len(mapping):
        raise ValueError("mapping must be injective (no two logical qubits share a physical one)")
    for physical in mapping:
        if not 0 <= physical < device.num_qubits:
            raise ValueError(
                f"mapping references physical qubit {physical}, "
                f"but device {device.name!r} has {device.num_qubits} qubits"
            )

    cost = 0.0
    violations = 0
    for gate in circuit.gates:
        if gate.num_qubits == 2:
            p0, p1 = mapping[gate.qubits[0]], mapping[gate.qubits[1]]
            if not device.is_coupled(p0, p1):
                violations += 1
                cost += CONNECTIVITY_PENALTY
            error = device.error_2q(p0, p1)
        else:
            error = device.error_1q(mapping[gate.qubits[0]])
        cost += -math.log1p(-min(max(error, 0.0), 1.0 - 1e-12))

    duration = circuit_duration_us(circuit, device)
    for physical in mapping:
        cost += duration / device.t1[physical]
        cost += duration * device.dephasing_rate(physical)
        if include_readout:
            cost += -math.log1p(
                -min(max(device.readout_error[physical], 0.0), 1.0 - 1e-12)
            )
    return cost, violations


def remap_circuit(
    circuit: QuantumCircuit,
    mapping: tuple[int, ...] | list[int],
    num_qubits: int | None = None,
) -> QuantumCircuit:
    """Rewrite ``circuit`` onto physical qubits according to ``mapping``.

    The result acts on ``num_qubits`` qubits (default: one more than the
    largest physical index used), so it can be simulated directly on the
    device to verify a layout's predicted advantage.
    """
    if len(mapping) != circuit.num_qubits:
        raise ValueError(
            f"mapping has {len(mapping)} entries but circuit has {circuit.num_qubits} qubits"
        )
    width = num_qubits if num_qubits is not None else max(mapping) + 1
    remapped = QuantumCircuit(width)
    for gate in circuit.gates:
        remapped.add(gate.name, *(mapping[q] for q in gate.qubits), param=gate.param)
    return remapped


def trivial_layout(circuit: QuantumCircuit) -> tuple[int, ...]:
    """The identity placement: logical qubit ``i`` on physical qubit ``i``."""
    return tuple(range(circuit.num_qubits))


def _evaluate(
    circuit: QuantumCircuit,
    device: DeviceProfile,
    mapping: tuple[int, ...],
    include_readout: bool,
) -> Layout:
    cost, violations = layout_cost(circuit, device, mapping, include_readout=include_readout)
    return Layout(mapping=tuple(mapping), cost=cost, num_violations=violations)


def _anneal(
    circuit: QuantumCircuit,
    device: DeviceProfile,
    *,
    include_readout: bool,
    iterations: int,
    restarts: int,
    rng: np.random.Generator,
) -> tuple[Layout, int]:
    """Simulated annealing over injective logical->physical mappings."""
    n, total = circuit.num_qubits, device.num_qubits
    best: Layout | None = None
    evaluated = 0

    for _ in range(restarts):
        current = tuple(rng.permutation(total)[:n].tolist())
        current_layout = _evaluate(circuit, device, current, include_readout)
        evaluated += 1
        if best is None or current_layout.cost < best.cost:
            best = current_layout

        for step in range(iterations):
            # Geometric cooling from a temperature that accepts most moves to
            # one that accepts almost none.
            temperature = 2.0 * (0.001 / 2.0) ** (step / max(iterations - 1, 1))
            unused = [p for p in range(total) if p not in current]
            can_relocate, can_swap = bool(unused), n >= 2
            if not (can_relocate or can_swap):
                break  # one logical qubit on a one-qubit device: nothing to search
            candidate = list(current)
            if can_relocate and (not can_swap or rng.random() < 0.5):
                # Relocate one logical qubit to an unused physical qubit.
                candidate[int(rng.integers(n))] = int(rng.choice(unused))
            else:
                # Swap the physical qubits of two logical qubits.
                i, j = rng.choice(n, size=2, replace=False)
                candidate[i], candidate[j] = candidate[j], candidate[i]

            candidate_layout = _evaluate(circuit, device, tuple(candidate), include_readout)
            evaluated += 1
            delta = candidate_layout.cost - current_layout.cost
            if delta < 0 or rng.random() < math.exp(-delta / temperature):
                current, current_layout = tuple(candidate), candidate_layout
                if current_layout.cost < best.cost:
                    best = current_layout

    assert best is not None
    return best, evaluated


def optimize_layout(
    circuit: QuantumCircuit,
    device: DeviceProfile,
    *,
    include_readout: bool = True,
    max_exhaustive: int = 50_000,
    iterations: int = 3000,
    restarts: int = 3,
    seed: int | np.random.Generator | None = None,
) -> LayoutResult:
    """Find the most reliable placement of ``circuit`` on ``device``.

    Enumerates every placement when there are at most ``max_exhaustive`` of
    them (guaranteeing the optimum), and otherwise runs simulated annealing
    with ``restarts`` random restarts.

    Raises :class:`LayoutError` if the circuit does not fit on the device, or
    if no placement satisfies the device's connectivity — the latter means the
    circuit needs routing (SWAP insertion), which ORACLE does not perform.
    """
    if circuit.num_qubits > device.num_qubits:
        raise LayoutError(
            f"circuit needs {circuit.num_qubits} qubits but device "
            f"{device.name!r} has only {device.num_qubits}"
        )

    trivial = _evaluate(circuit, device, trivial_layout(circuit), include_readout)
    num_placements = math.perm(device.num_qubits, circuit.num_qubits)

    if num_placements <= max_exhaustive:
        method = "exhaustive"
        best = trivial
        evaluated = 0
        for mapping in permutations(range(device.num_qubits), circuit.num_qubits):
            candidate = _evaluate(circuit, device, mapping, include_readout)
            evaluated += 1
            if candidate.cost < best.cost:
                best = candidate
    else:
        method = "annealing"
        rng = np.random.default_rng(seed)
        best, evaluated = _anneal(
            circuit,
            device,
            include_readout=include_readout,
            iterations=iterations,
            restarts=restarts,
            rng=rng,
        )
        if trivial.cost < best.cost:
            best = trivial

    if not best.feasible:
        raise LayoutError(
            f"no connectivity-respecting placement of {circuit} exists on "
            f"{device.name!r}; the circuit's interaction graph "
            f"{interaction_pairs(circuit)} is not a subgraph of the coupling map. "
            "Route the circuit (insert SWAPs) before assessing it."
        )

    return LayoutResult(
        best=best,
        trivial=trivial,
        search_method=method,
        num_candidates_evaluated=evaluated,
    )
