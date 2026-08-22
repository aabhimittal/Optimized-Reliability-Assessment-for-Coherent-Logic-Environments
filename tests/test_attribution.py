import pytest

from oracle_q.attribution import attribute_errors
from oracle_q.circuits import QuantumCircuit, random_circuit
from oracle_q.device import DeviceProfile


def test_channel_shares_sum_to_one():
    qc = random_circuit(4, 12, two_qubit_prob=0.4, seed=1)
    attribution = attribute_errors(qc, DeviceProfile.random(4, seed=1))
    assert sum(attribution.channel_shares().values()) == pytest.approx(1.0)
    assert all(0.0 <= s <= 1.0 for s in attribution.channel_shares().values())


def test_readout_can_be_excluded():
    qc = random_circuit(3, 8, seed=2)
    device = DeviceProfile.superconducting_like(3)
    with_readout = attribute_errors(qc, device, include_readout=True)
    without = attribute_errors(qc, device, include_readout=False)

    assert "readout" in with_readout.channel_shares()
    assert "readout" not in without.channel_shares()
    # Dropping a positive cost must raise the estimated fidelity.
    assert without.estimated_fidelity > with_readout.estimated_fidelity
    assert sum(without.channel_shares().values()) == pytest.approx(1.0)


def test_two_qubit_gates_dominate_when_they_are_the_expensive_channel():
    device = DeviceProfile(
        name="2q-heavy",
        num_qubits=3,
        t1=[1e6] * 3,  # effectively no decoherence
        t2=[1e6] * 3,
        readout_error=[0.0] * 3,
        gate_error_1q=1e-6,
        gate_error_2q=0.05,
    )
    qc = QuantumCircuit(3)
    for _ in range(10):
        qc.add("cx", 0, 1).add("cx", 1, 2)
    attribution = attribute_errors(qc, device)
    assert attribution.dominant_channel() == "gate_2q"
    assert attribution.channel_shares()["gate_2q"] > 0.99


def test_decoherence_dominates_for_a_long_idle_circuit():
    device = DeviceProfile(
        name="short-coherence",
        num_qubits=2,
        t1=[5.0, 5.0],
        t2=[4.0, 4.0],
        readout_error=[0.0, 0.0],
        gate_error_1q=1e-8,
        gate_error_2q=1e-8,
    )
    qc = QuantumCircuit(2)
    for _ in range(200):
        qc.add("i", 0).add("i", 1)
    attribution = attribute_errors(qc, device)
    assert attribution.dominant_channel() in ("amplitude_damping", "dephasing")
    assert attribution.channel_shares()["gate_1q"] < 0.01


def test_bottleneck_qubit_is_the_noisy_one():
    device = DeviceProfile(
        name="one-bad-qubit",
        num_qubits=3,
        t1=[500.0, 2.0, 500.0],  # qubit 1 is terrible
        t2=[400.0, 1.5, 400.0],
        readout_error=[0.001] * 3,
        gate_error_1q=1e-4,
        gate_error_2q=1e-3,
    )
    qc = QuantumCircuit(3)
    for _ in range(10):
        qc.add("h", 0).add("h", 1).add("h", 2)

    attribution = attribute_errors(device=device, circuit=qc)
    worst_qubit, worst_share = attribution.bottleneck_qubits(top_k=1)[0]
    assert worst_qubit == 1
    assert worst_share > 0.5


def test_bottleneck_qubits_are_sorted_and_limited():
    qc = random_circuit(4, 10, seed=5)
    attribution = attribute_errors(qc, DeviceProfile.random(4, seed=5))
    ranked = attribution.bottleneck_qubits(top_k=2)
    assert len(ranked) == 2
    assert ranked[0][1] >= ranked[1][1]


def test_ideal_device_leaves_negligible_error_to_attribute():
    qc = random_circuit(3, 6, seed=7)
    attribution = attribute_errors(qc, DeviceProfile.ideal(3))
    assert attribution.total_cost < 1e-6
    assert attribution.estimated_fidelity == pytest.approx(1.0, abs=1e-6)
    assert attribution.estimated_infidelity == pytest.approx(0.0, abs=1e-6)


def test_zero_cost_attribution_does_not_divide_by_zero():
    """A gateless circuit on a noiseless device has literally nothing to attribute."""
    attribution = attribute_errors(QuantumCircuit(3), DeviceProfile.ideal(3))
    assert attribution.total_cost == 0.0
    assert attribution.estimated_fidelity == 1.0
    assert all(s == 0.0 for s in attribution.channel_shares().values())
    assert all(s == 0.0 for s in attribution.qubit_shares().values())
    # dominant_channel must still return something rather than raising.
    assert attribution.dominant_channel() in attribution.channel_shares()
    assert attribution.bottleneck_qubits() == [(0, 0.0), (1, 0.0), (2, 0.0)]


def test_report_is_renderable():
    qc = random_circuit(3, 8, seed=9)
    text = attribute_errors(qc, DeviceProfile.random(3, seed=9)).report()
    assert "Error budget" in text
    assert "two-qubit gate errors" in text
    assert "worst qubits" in text


def test_qubit_shares_track_channel_shares():
    qc = random_circuit(4, 10, two_qubit_prob=0.4, seed=11)
    attribution = attribute_errors(qc, DeviceProfile.random(4, seed=11), include_readout=True)
    # Qubit shares cover everything except readout, so they must sum to
    # exactly the non-readout share of the budget.
    non_readout = 1.0 - attribution.channel_shares()["readout"]
    assert sum(attribution.qubit_shares().values()) == pytest.approx(non_readout)
