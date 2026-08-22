"""End-to-end ORACLE demo.

Run with:  python examples/quickstart.py
Takes a couple of minutes (dataset generation dominates).
"""

import numpy as np

from oracle_q import (
    ConformalFidelityPredictor,
    DeviceProfile,
    FidelityPredictor,
    MajorityVoteDecoder,
    NeuralDecoder,
    NoisySimulator,
    QuantumCircuit,
    RepetitionCode,
    analytic_fidelity_estimate,
    attribute_errors,
    detect_drift,
    generate_dataset,
    optimize_layout,
    random_circuit,
    rank_devices,
    remap_circuit,
    required_shots,
    validate_device,
)
from oracle_q.dataset import Dataset
from oracle_q.decoder import logical_error_rate


def banner(title: str) -> None:
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def two_region_device() -> DeviceProfile:
    """A 6-qubit device whose low half is worn out and high half is pristine."""
    return DeviceProfile(
        name="two-region",
        num_qubits=6,
        t1=[8.0, 9.0, 10.0, 200.0, 220.0, 210.0],
        t2=[6.0, 7.0, 8.0, 160.0, 180.0, 170.0],
        readout_error=[0.12, 0.11, 0.10, 0.004, 0.005, 0.004],
        gate_error_1q=1e-3,
        gate_error_2q=2e-2,
        gate_error_1q_per_qubit=[6e-3, 5e-3, 5e-3, 2e-4, 2e-4, 2e-4],
        gate_error_2q_per_pair={
            (0, 1): 0.09, (1, 2): 0.08, (2, 3): 0.05, (3, 4): 0.004, (4, 5): 0.005
        },
    )


def part1_prediction_with_uncertainty() -> ConformalFidelityPredictor:
    banner("Part 1: fidelity prediction with calibrated uncertainty")

    print("\nGenerating training data (300 simulated circuits)...")
    data = generate_dataset(300, num_trajectories=40, seed=7, progress=True)
    split = int(0.8 * len(data))
    train = Dataset(data.features[:split], data.labels[:split])
    held_out = Dataset(data.features[split:], data.labels[split:])

    point = FidelityPredictor()
    print(f"\nPoint predictor held-out metrics: {point.fit(train)}")
    print("Top feature importances:")
    for name, importance in list(point.feature_importances().items())[:5]:
        print(f"  {name:32s} {importance:.3f}")

    conformal = ConformalFidelityPredictor().fit(train, seed=0)
    print("\nConformal interval coverage on held-out data:")
    for alpha in (0.2, 0.1):
        print(f"  {conformal.coverage(held_out, alpha=alpha)}")

    device = DeviceProfile.random(4, seed=99)
    circuit = random_circuit(4, depth=12, seed=99)
    truth = NoisySimulator(device, seed=0).estimate_fidelity(circuit, num_trajectories=300)

    print(f"\nAssessing {circuit} on {device.name!r}:")
    print(f"  analytic estimate : {analytic_fidelity_estimate(circuit, device):.4f}")
    print(f"  ML prediction     : {conformal.predict_interval(circuit, device, alpha=0.1)}")
    print(f"  simulated truth   : {truth.fidelity:.4f} +/- {truth.fidelity_std_error:.4f}")
    return conformal


def part2_attribution() -> None:
    banner("Part 2: where does the fidelity actually go?")
    device = DeviceProfile.random(4, seed=1)
    circuit = random_circuit(4, 12, two_qubit_prob=0.4, seed=3)
    print()
    print(attribute_errors(circuit, device).report())


def part3_layout() -> None:
    banner("Part 3: noise-aware qubit layout")
    device = two_region_device()
    circuit = QuantumCircuit(3).add("h", 0)
    for _ in range(3):
        circuit.add("cx", 0, 1).add("cx", 1, 2)

    result = optimize_layout(circuit, device, seed=0)
    print()
    print(result.report())

    print("\nVerifying the predicted gain against the trajectory simulator:")
    simulator = NoisySimulator(device, seed=0)
    for label, layout in (("trivial", result.trivial), ("optimized", result.best)):
        physical = remap_circuit(circuit, layout.mapping, device.num_qubits)
        fidelity = simulator.estimate_fidelity(physical, 400).fidelity
        print(f"  {label:10s} {layout.mapping} -> simulated fidelity {fidelity:.4f}")


def part4_fleet_and_drift() -> None:
    banner("Part 4: fleet scheduling, shot planning and calibration drift")
    circuit = random_circuit(3, 10, seed=5)
    fleet = [DeviceProfile.random(5, seed=s) for s in range(4)]
    fleet.append(DeviceProfile.superconducting_like(5))

    print("\nRanking the fleet (each scored at its own best layout):")
    ranked = rank_devices(circuit, fleet, seed=0)
    for index, score in enumerate(ranked, start=1):
        print(f"  {index}. {score}")

    best = ranked[0]
    print(f"\nShot budget on {best.device_name!r} for +/-1% at 95% confidence: "
          f"{required_shots(best.predicted_fidelity, 0.01)} shots")
    print(f"Same precision on a fully randomized outcome:            "
          f"{required_shots(0.5, 0.01)} shots")

    reference = DeviceProfile.superconducting_like(3)
    friday = DeviceProfile(
        name="friday", num_qubits=3,
        t1=[100.0, 42.0, 100.0], t2=[80.0, 35.0, 80.0],
        readout_error=[0.015, 0.048, 0.015],
        gate_error_1q=3e-4, gate_error_2q=8e-3,
    )
    print()
    print(detect_drift(reference, friday, probe_circuit=random_circuit(3, 12, seed=8)).report())


def part5_calibration_hygiene() -> None:
    banner("Part 5: calibration hygiene")
    broken = DeviceProfile(
        name="vendor-feed", num_qubits=3,
        t1=[95.0, float("nan"), 88.0],
        t2=[70.0, 60.0, 400.0],  # third violates T2 <= 2*T1
        readout_error=[0.01, 0.7, 0.015],
        gate_error_1q=3e-4, gate_error_2q=8e-3,
    )
    print()
    print(validate_device(broken))

    from oracle_q import sanitize_device

    fixed, repairs = sanitize_device(broken)
    print(f"\nSanitized with {len(repairs.issues)} repair(s):")
    for issue in repairs.issues:
        print(f"  {issue}")
    print(f"Result is valid: {validate_device(fixed).is_valid}")


def part6_neural_decoding() -> None:
    banner("Part 6: neural syndrome decoding under non-uniform noise")
    code = RepetitionCode(distance=5)
    # Two unreliable qubits: the optimal decoder weights votes by reliability,
    # which plain majority voting cannot do.
    error_probs = np.array([0.30, 0.30, 0.05, 0.05, 0.05])
    print(f"\nPer-qubit flip probabilities: {error_probs.tolist()}")

    neural = NeuralDecoder(code).fit(num_samples=40000, error_probs=error_probs, seed=0)
    majority = MajorityVoteDecoder(code)

    ler_mv = logical_error_rate(majority, code, error_probs, num_trials=50000)
    ler_nn = logical_error_rate(neural, code, error_probs, num_trials=50000)
    print(f"  majority-vote logical error rate : {ler_mv:.4f}")
    print(f"  neural decoder logical error rate: {ler_nn:.4f}")
    if ler_mv > 0:
        print(f"  -> {100 * (ler_mv - ler_nn) / ler_mv:.1f}% fewer logical errors")


if __name__ == "__main__":
    part1_prediction_with_uncertainty()
    part2_attribution()
    part3_layout()
    part4_fleet_and_drift()
    part5_calibration_hygiene()
    part6_neural_decoding()
