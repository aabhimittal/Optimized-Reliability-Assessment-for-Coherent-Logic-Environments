import numpy as np
import pytest

from oracle_q.circuits import QuantumCircuit, random_circuit
from oracle_q.device import DeviceProfile
from oracle_q.layout import (
    LayoutError,
    interaction_pairs,
    layout_cost,
    optimize_layout,
    remap_circuit,
    trivial_layout,
)
from oracle_q.simulator import NoisySimulator


def two_region_device(num_qubits: int = 6) -> DeviceProfile:
    """A device with a terrible low half and a pristine high half."""
    half = num_qubits // 2
    return DeviceProfile(
        name="two-region",
        num_qubits=num_qubits,
        t1=[8.0] * half + [200.0] * (num_qubits - half),
        t2=[6.0] * half + [160.0] * (num_qubits - half),
        readout_error=[0.12] * half + [0.004] * (num_qubits - half),
        gate_error_1q=1e-3,
        gate_error_2q=2e-2,
        coupling_map=[(i, i + 1) for i in range(num_qubits - 1)],
        gate_error_1q_per_qubit=[6e-3] * half + [2e-4] * (num_qubits - half),
        gate_error_2q_per_pair={
            (i, i + 1): (0.09 if i + 1 < half else 0.004) for i in range(num_qubits - 1)
        },
    )


def chain_circuit(num_qubits: int = 3, repeats: int = 3) -> QuantumCircuit:
    qc = QuantumCircuit(num_qubits).add("h", 0)
    for _ in range(repeats):
        for q in range(num_qubits - 1):
            qc.add("cx", q, q + 1)
    return qc


def test_interaction_pairs():
    qc = QuantumCircuit(3).add("h", 0).add("cx", 0, 1).add("cx", 1, 0).add("cx", 1, 2)
    assert interaction_pairs(qc) == [(0, 1), (1, 2)]


def test_trivial_layout_is_the_identity():
    assert trivial_layout(QuantumCircuit(4)) == (0, 1, 2, 3)


def test_optimizer_moves_the_circuit_to_the_good_region():
    device = two_region_device(6)
    result = optimize_layout(chain_circuit(3), device, seed=0)
    assert result.best.feasible
    assert result.best.estimated_fidelity > result.trivial.estimated_fidelity
    # The clean half is qubits 3-5.
    assert all(q >= 3 for q in result.best.mapping)
    assert result.error_reduction > 0.5


def test_optimized_layout_really_is_better_under_simulation():
    """The cost model's claim must hold up against the trajectory simulator."""
    device = two_region_device(6)
    circuit = chain_circuit(3, repeats=3)
    result = optimize_layout(circuit, device, seed=0)

    sim = NoisySimulator(device, seed=0)
    trivial_fidelity = sim.estimate_fidelity(
        remap_circuit(circuit, result.trivial.mapping, device.num_qubits), 300
    ).fidelity
    best_fidelity = sim.estimate_fidelity(
        remap_circuit(circuit, result.best.mapping, device.num_qubits), 300
    ).fidelity
    assert best_fidelity > trivial_fidelity


def test_exhaustive_search_is_used_for_small_spaces_and_finds_the_optimum():
    device = two_region_device(6)
    circuit = chain_circuit(3)
    result = optimize_layout(circuit, device, seed=0)
    assert result.search_method == "exhaustive"

    # Brute-force confirmation over every feasible placement.
    from itertools import permutations

    best_cost = min(
        cost
        for mapping in permutations(range(device.num_qubits), circuit.num_qubits)
        for cost, violations in [layout_cost(circuit, device, mapping)]
        if violations == 0
    )
    assert result.best.cost == pytest.approx(best_cost)


def test_annealing_is_used_for_large_spaces():
    device = two_region_device(12)
    result = optimize_layout(chain_circuit(4), device, max_exhaustive=100, seed=1)
    assert result.search_method == "annealing"
    assert result.best.feasible
    assert result.best.cost <= result.trivial.cost


def test_annealing_is_reproducible_for_a_fixed_seed():
    device = two_region_device(12)
    a = optimize_layout(chain_circuit(4), device, max_exhaustive=100, seed=7)
    b = optimize_layout(chain_circuit(4), device, max_exhaustive=100, seed=7)
    assert a.best.mapping == b.best.mapping


def test_connectivity_is_enforced():
    # A triangle interaction graph cannot embed in a linear chain.
    device = DeviceProfile.superconducting_like(3)  # coupling 0-1, 1-2
    triangle = QuantumCircuit(3).add("cx", 0, 1).add("cx", 1, 2).add("cx", 0, 2)
    with pytest.raises(LayoutError, match="connectivity-respecting"):
        optimize_layout(triangle, device)


def test_layout_cost_penalizes_uncoupled_pairs():
    device = DeviceProfile.superconducting_like(3)
    circuit = QuantumCircuit(2).add("cx", 0, 1)
    coupled_cost, coupled_violations = layout_cost(circuit, device, (0, 1))
    split_cost, split_violations = layout_cost(circuit, device, (0, 2))
    assert coupled_violations == 0
    assert split_violations == 1
    assert split_cost > coupled_cost


def test_circuit_too_wide_for_device_is_rejected():
    with pytest.raises(LayoutError, match="needs 5 qubits"):
        optimize_layout(random_circuit(5, 3, seed=0), DeviceProfile.superconducting_like(3))


def test_layout_cost_rejects_malformed_mappings():
    device = DeviceProfile.superconducting_like(4)
    circuit = QuantumCircuit(2).add("cx", 0, 1)
    with pytest.raises(ValueError, match="mapping has 3 entries"):
        layout_cost(circuit, device, (0, 1, 2))
    with pytest.raises(ValueError, match="injective"):
        layout_cost(circuit, device, (1, 1))
    with pytest.raises(ValueError, match="physical qubit 9"):
        layout_cost(circuit, device, (0, 9))


def test_remap_circuit_preserves_structure():
    circuit = QuantumCircuit(2).add("h", 0).add("rx", 1, param=0.4).add("cx", 0, 1)
    remapped = remap_circuit(circuit, (3, 1), num_qubits=5)
    assert remapped.num_qubits == 5
    assert [g.name for g in remapped.gates] == ["h", "rx", "cx"]
    assert remapped.gates[0].qubits == (3,)
    assert remapped.gates[1].param == pytest.approx(0.4)
    assert remapped.gates[2].qubits == (3, 1)
    assert remapped.depth() == circuit.depth()


def test_remap_circuit_infers_width():
    remapped = remap_circuit(QuantumCircuit(2).add("cx", 0, 1), (2, 4))
    assert remapped.num_qubits == 5


def test_remap_rejects_wrong_sized_mapping():
    with pytest.raises(ValueError, match="mapping has 1 entries"):
        remap_circuit(QuantumCircuit(2).add("cx", 0, 1), (0,))


def test_layout_on_a_uniform_device_gains_nothing_but_stays_feasible():
    device = DeviceProfile.superconducting_like(5)
    result = optimize_layout(chain_circuit(3), device, seed=0)
    assert result.best.feasible
    assert result.fidelity_gain == pytest.approx(0.0, abs=1e-12)
    assert result.error_reduction == pytest.approx(0.0)


def test_single_qubit_circuit_picks_the_best_qubit():
    device = two_region_device(6)
    circuit = QuantumCircuit(1).add("h", 0).add("h", 0)
    result = optimize_layout(circuit, device, seed=0)
    assert result.best.mapping[0] >= 3  # somewhere in the clean half
    assert result.best.feasible


def test_report_is_renderable():
    text = optimize_layout(chain_circuit(3), two_region_device(6), seed=0).report()
    assert "Layout search" in text
    assert "optimized" in text


def test_gateless_circuit_layout_is_trivially_feasible():
    result = optimize_layout(QuantumCircuit(2), two_region_device(6), seed=0)
    assert result.best.feasible
    # With no gates, only idle/readout cost differentiates placements, so the
    # clean half still wins.
    assert all(q >= 3 for q in result.best.mapping)


def test_layout_ignores_readout_when_asked():
    device = two_region_device(6)
    circuit = chain_circuit(3)
    with_readout = optimize_layout(circuit, device, include_readout=True, seed=0)
    without = optimize_layout(circuit, device, include_readout=False, seed=0)
    assert without.best.cost < with_readout.best.cost


def test_infeasible_layout_reports_zero_fidelity():
    from oracle_q.layout import Layout

    layout = Layout(mapping=(0, 1), cost=5.0, num_violations=2)
    assert not layout.feasible
    assert layout.estimated_fidelity == 0.0
    assert "violation" in str(layout)


def test_mapping_order_matters_when_gate_errors_are_per_qubit():
    """Which logical qubit carries the gates must decide the mapping.

    Both physical qubits are occupied either way, so idle and readout costs
    are order-independent; only the per-qubit gate errors break the tie.
    """
    device = DeviceProfile(
        name="asymmetric",
        num_qubits=2,
        t1=[200.0, 200.0],
        t2=[150.0, 150.0],
        readout_error=[0.001, 0.001],
        gate_error_1q=1e-3,
        gate_error_2q=1e-2,
        coupling_map=[(0, 1)],
        gate_error_1q_per_qubit=[1e-4, 5e-2],  # physical qubit 1 is 500x worse
    )
    circuit = QuantumCircuit(2)
    for _ in range(20):
        circuit.add("h", 0)  # all gates land on logical qubit 0

    forward, _ = layout_cost(circuit, device, (0, 1))  # gates on the clean qubit
    reverse, _ = layout_cost(circuit, device, (1, 0))  # gates on the dirty qubit
    assert forward < reverse
    assert np.isfinite(forward) and np.isfinite(reverse)

    result = optimize_layout(circuit, device, seed=0)
    assert result.best.mapping == (0, 1)
