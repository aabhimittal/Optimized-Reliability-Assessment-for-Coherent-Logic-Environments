"""End-to-end ORACLE demo.

Run with:  python examples/quickstart.py
Takes about a minute (dataset generation dominates).
"""

import numpy as np

from oracle_q import (
    DeviceProfile,
    FidelityPredictor,
    MajorityVoteDecoder,
    NeuralDecoder,
    NoisySimulator,
    RepetitionCode,
    analytic_fidelity_estimate,
    generate_dataset,
    random_circuit,
)
from oracle_q.decoder import logical_error_rate


def fidelity_prediction_demo() -> None:
    print("=" * 60)
    print("Part 1: ML fidelity prediction vs analytic baseline")
    print("=" * 60)

    print("\nGenerating training data (200 simulated circuits)...")
    dataset = generate_dataset(200, num_trajectories=40, seed=7, progress=True)

    predictor = FidelityPredictor()
    metrics = predictor.fit(dataset)
    print(f"\nHeld-out metrics: {metrics}")

    print("\nTop feature importances:")
    for name, imp in list(predictor.feature_importances().items())[:5]:
        print(f"  {name:32s} {imp:.3f}")

    # Assess a fresh circuit on a fresh device.
    device = DeviceProfile.random(4, seed=99)
    circuit = random_circuit(4, depth=12, seed=99)
    sim = NoisySimulator(device, seed=0)
    truth = sim.estimate_fidelity(circuit, num_trajectories=300)

    print(f"\nAssessing {circuit} on device {device.name!r}:")
    print(f"  analytic estimate : {analytic_fidelity_estimate(circuit, device):.4f}")
    print(f"  ML prediction     : {predictor.predict(circuit, device):.4f}")
    print(f"  simulated truth   : {truth.fidelity:.4f} +/- {truth.fidelity_std_error:.4f}")


def neural_decoding_demo() -> None:
    print("\n" + "=" * 60)
    print("Part 2: neural syndrome decoding under non-uniform noise")
    print("=" * 60)

    code = RepetitionCode(distance=5)
    # Two noisy qubits: the optimal decoder weights votes by reliability,
    # which plain majority voting cannot do.
    error_probs = np.array([0.30, 0.30, 0.05, 0.05, 0.05])
    print(f"\nPer-qubit flip probabilities: {error_probs.tolist()}")

    neural = NeuralDecoder(code).fit(num_samples=40000, error_probs=error_probs, seed=0)
    majority = MajorityVoteDecoder(code)

    ler_mv = logical_error_rate(majority, code, error_probs, num_trials=50000)
    ler_nn = logical_error_rate(neural, code, error_probs, num_trials=50000)
    print(f"  majority-vote logical error rate : {ler_mv:.4f}")
    print(f"  neural decoder logical error rate: {ler_nn:.4f}")
    improvement = 100 * (ler_mv - ler_nn) / ler_mv if ler_mv else 0.0
    print(f"  -> {improvement:.1f}% fewer logical errors with the learned decoder")


if __name__ == "__main__":
    fidelity_prediction_demo()
    neural_decoding_demo()
