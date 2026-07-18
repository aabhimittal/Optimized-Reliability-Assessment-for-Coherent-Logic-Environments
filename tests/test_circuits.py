import numpy as np
import pytest

from oracle_q.circuits import Gate, QuantumCircuit, random_circuit


def test_gate_validation():
    with pytest.raises(ValueError):
        Gate("nope", (0,))
    with pytest.raises(ValueError):
        Gate("h", (0, 1))
    with pytest.raises(ValueError):
        Gate("cx", (1, 1))
    with pytest.raises(ValueError):
        Gate("rx", (0,))  # missing parameter


def test_gate_matrices_are_unitary():
    for gate in [Gate("h", (0,)), Gate("t", (0,)), Gate("rx", (0,), 0.7), Gate("cx", (0, 1))]:
        m = gate.matrix()
        np.testing.assert_allclose(m @ m.conj().T, np.eye(m.shape[0]), atol=1e-12)


def test_circuit_add_and_counts():
    qc = QuantumCircuit(3)
    qc.add("h", 0).add("cx", 0, 1).add("rz", 2, param=0.5)
    assert qc.num_gates == 3
    assert qc.num_two_qubit_gates == 1
    assert qc.gate_counts() == {"h": 1, "cx": 1, "rz": 1}


def test_circuit_rejects_out_of_range_qubit():
    qc = QuantumCircuit(2)
    with pytest.raises(ValueError):
        qc.add("h", 5)


def test_depth():
    qc = QuantumCircuit(3)
    assert qc.depth() == 0
    qc.add("h", 0).add("h", 1).add("h", 2)
    assert qc.depth() == 1  # all parallel
    qc.add("cx", 0, 1)
    assert qc.depth() == 2
    qc.add("x", 2)
    assert qc.depth() == 2  # fits alongside the cx


def test_random_circuit_properties():
    qc = random_circuit(4, 10, seed=42)
    assert qc.num_qubits == 4
    assert qc.depth() >= 10  # each layer fills every qubit
    assert all(0 <= q < 4 for g in qc.gates for q in g.qubits)


def test_random_circuit_reproducible():
    a = random_circuit(3, 5, seed=7)
    b = random_circuit(3, 5, seed=7)
    assert a.gates == b.gates


def test_random_circuit_respects_coupling_map():
    coupling = [(0, 1)]
    qc = random_circuit(4, 20, two_qubit_prob=0.9, coupling_map=coupling, seed=1)
    for gate in qc.gates:
        if gate.num_qubits == 2:
            assert tuple(gate.qubits) == (0, 1)


def test_single_qubit_circuit():
    qc = random_circuit(1, 5, seed=0)
    assert qc.num_two_qubit_gates == 0
    assert qc.num_gates == 5
