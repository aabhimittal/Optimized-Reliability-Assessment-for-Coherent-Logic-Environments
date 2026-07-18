import numpy as np

from oracle_q.circuits import QuantumCircuit, random_circuit
from oracle_q.device import DeviceProfile
from oracle_q.simulator import NoisySimulator, simulate_ideal


def test_ideal_bell_state():
    qc = QuantumCircuit(2).add("h", 0).add("cx", 0, 1)
    state = simulate_ideal(qc)
    expected = np.zeros(4, dtype=complex)
    expected[0] = expected[3] = 1 / np.sqrt(2)
    np.testing.assert_allclose(state, expected, atol=1e-12)


def test_ideal_ghz_probabilities():
    qc = QuantumCircuit(3).add("h", 0).add("cx", 0, 1).add("cx", 1, 2)
    probs = np.abs(simulate_ideal(qc)) ** 2
    np.testing.assert_allclose(probs[0], 0.5, atol=1e-12)
    np.testing.assert_allclose(probs[7], 0.5, atol=1e-12)
    assert probs[1:7].max() < 1e-12


def test_ideal_device_gives_unit_fidelity():
    qc = random_circuit(3, 8, seed=3)
    sim = NoisySimulator(DeviceProfile.ideal(3), seed=0)
    result = sim.estimate_fidelity(qc, num_trajectories=20)
    np.testing.assert_allclose(result.fidelity, 1.0, atol=1e-9)


def test_noise_reduces_fidelity():
    qc = random_circuit(3, 15, two_qubit_prob=0.5, seed=5)
    noisy = DeviceProfile(
        name="noisy",
        num_qubits=3,
        t1=[20.0] * 3,
        t2=[15.0] * 3,
        readout_error=[0.02] * 3,
        gate_error_1q=0.01,
        gate_error_2q=0.05,
    )
    sim = NoisySimulator(noisy, seed=0)
    result = sim.estimate_fidelity(qc, num_trajectories=150)
    assert 0.0 <= result.fidelity < 0.95
    assert result.fidelity_std_error > 0


def test_more_noise_means_less_fidelity():
    qc = random_circuit(3, 10, two_qubit_prob=0.5, seed=9)

    def device(err_2q):
        return DeviceProfile(
            name="d",
            num_qubits=3,
            t1=[100.0] * 3,
            t2=[80.0] * 3,
            readout_error=[0.0] * 3,
            gate_error_1q=err_2q / 10,
            gate_error_2q=err_2q,
        )

    low = NoisySimulator(device(0.002), seed=1).estimate_fidelity(qc, 200).fidelity
    high = NoisySimulator(device(0.08), seed=1).estimate_fidelity(qc, 200).fidelity
    assert high < low


def test_trajectory_states_stay_normalized():
    qc = random_circuit(2, 8, seed=11)
    device = DeviceProfile.superconducting_like(2)
    sim = NoisySimulator(device, seed=2)
    state = sim._run_trajectory(qc).reshape(-1)
    np.testing.assert_allclose(np.vdot(state, state).real, 1.0, atol=1e-9)


def test_sample_counts_shape_and_total():
    qc = QuantumCircuit(2).add("h", 0).add("cx", 0, 1)
    sim = NoisySimulator(DeviceProfile.superconducting_like(2), seed=0)
    counts = sim.sample_counts(qc, shots=200)
    assert sum(counts.values()) == 200
    assert all(len(k) == 2 and set(k) <= {"0", "1"} for k in counts)
    # Bell state: the two correct outcomes should dominate at this noise level.
    good = counts.get("00", 0) + counts.get("11", 0)
    assert good > 150


def test_readout_error_flips_bits():
    qc = QuantumCircuit(1)  # stays in |0>
    device = DeviceProfile(
        name="bad-readout",
        num_qubits=1,
        t1=[1e9],
        t2=[1e9],
        readout_error=[0.5],
        gate_error_1q=0.0,
        gate_error_2q=0.0,
    )
    counts = NoisySimulator(device, seed=0).sample_counts(qc, shots=500)
    # With 50% readout error we should see plenty of "1" outcomes.
    assert counts.get("1", 0) > 150
