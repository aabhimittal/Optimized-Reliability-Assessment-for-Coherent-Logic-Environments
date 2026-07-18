"""Command-line interface: ``oracle-q <command>``."""

from __future__ import annotations

import argparse
import sys

import numpy as np

from oracle_q import __version__
from oracle_q.circuits import random_circuit
from oracle_q.dataset import Dataset, generate_dataset
from oracle_q.decoder import (
    MajorityVoteDecoder,
    NeuralDecoder,
    RepetitionCode,
    logical_error_rate,
)
from oracle_q.device import DeviceProfile
from oracle_q.features import analytic_fidelity_estimate
from oracle_q.models import FidelityPredictor
from oracle_q.simulator import NoisySimulator


def _cmd_generate_dataset(args: argparse.Namespace) -> int:
    print(f"Generating {args.samples} samples ({args.trajectories} trajectories each)...")
    dataset = generate_dataset(
        args.samples,
        qubit_range=(args.min_qubits, args.max_qubits),
        depth_range=(args.min_depth, args.max_depth),
        num_trajectories=args.trajectories,
        seed=args.seed,
        progress=True,
    )
    dataset.save(args.out)
    print(f"Saved dataset with {len(dataset)} samples to {args.out}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    dataset = Dataset.load(args.dataset)
    print(f"Training fidelity predictor on {len(dataset)} samples...")
    predictor = FidelityPredictor()
    metrics = predictor.fit(dataset, test_size=args.test_size, seed=args.seed)
    print(f"Held-out metrics: {metrics}")
    print("Top feature importances:")
    for name, importance in list(predictor.feature_importances().items())[:5]:
        print(f"  {name:32s} {importance:.3f}")
    predictor.save(args.out)
    print(f"Saved model to {args.out}")
    return 0


def _make_device(kind: str, num_qubits: int, seed: int | None) -> DeviceProfile:
    if kind == "ideal":
        return DeviceProfile.ideal(num_qubits)
    if kind == "superconducting":
        return DeviceProfile.superconducting_like(num_qubits)
    return DeviceProfile.random(num_qubits, seed=seed)


def _cmd_assess(args: argparse.Namespace) -> int:
    device = _make_device(args.device, args.qubits, args.seed)
    circuit = random_circuit(
        args.qubits, args.depth, two_qubit_prob=args.two_qubit_prob, seed=args.seed
    )

    print(f"Circuit : {circuit}")
    print(f"Device  : {device.name}")
    for key, value in device.summary().items():
        print(f"  {key:20s} {value:.6g}")

    analytic = analytic_fidelity_estimate(circuit, device)
    print(f"\nAnalytic first-order fidelity estimate : {analytic:.4f}")

    if args.model:
        predictor = FidelityPredictor.load(args.model)
        predicted = predictor.predict(circuit, device)
        print(f"ML-predicted fidelity                  : {predicted:.4f}")

    if args.simulate:
        sim = NoisySimulator(device, seed=args.seed)
        result = sim.estimate_fidelity(circuit, num_trajectories=args.trajectories)
        print(
            f"Simulated fidelity                     : "
            f"{result.fidelity:.4f} +/- {result.fidelity_std_error:.4f}"
        )
    return 0


def _cmd_decoder_benchmark(args: argparse.Namespace) -> int:
    code = RepetitionCode(args.distance)
    rng = np.random.default_rng(args.seed)
    if args.nonuniform:
        error_probs = rng.uniform(0.02, 2 * args.error_prob, size=args.distance)
        print(f"Per-qubit flip probabilities: {np.round(error_probs, 3).tolist()}")
    else:
        error_probs = args.error_prob
        print(f"Uniform flip probability: {args.error_prob}")

    majority = MajorityVoteDecoder(code)
    neural = NeuralDecoder(code).fit(
        num_samples=args.train_samples, error_probs=error_probs, seed=args.seed
    )

    ler_majority = logical_error_rate(majority, code, error_probs, args.trials, seed=args.seed)
    ler_neural = logical_error_rate(neural, code, error_probs, args.trials, seed=args.seed)

    print(f"\nDistance-{args.distance} repetition code, {args.trials} trials:")
    print(f"  majority-vote decoder logical error rate : {ler_majority:.4f}")
    print(f"  neural decoder logical error rate        : {ler_neural:.4f}")
    if ler_neural < ler_majority:
        print("  -> neural decoder outperforms the classical baseline")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="oracle-q",
        description="ORACLE: AI-driven reliability assessment for quantum circuits",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate-dataset", help="simulate random circuits to build a training set")
    p.add_argument("--samples", type=int, default=200)
    p.add_argument("--out", default="dataset.npz")
    p.add_argument("--trajectories", type=int, default=60)
    p.add_argument("--min-qubits", type=int, default=2)
    p.add_argument("--max-qubits", type=int, default=6)
    p.add_argument("--min-depth", type=int, default=2)
    p.add_argument("--max-depth", type=int, default=20)
    p.add_argument("--seed", type=int, default=None)
    p.set_defaults(func=_cmd_generate_dataset)

    p = sub.add_parser("train", help="train the fidelity predictor on a dataset")
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", default="fidelity_model.pkl")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("assess", help="reliability report for a random circuit on a device")
    p.add_argument("--qubits", type=int, default=4)
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--two-qubit-prob", type=float, default=0.3)
    p.add_argument(
        "--device", choices=("ideal", "superconducting", "random"), default="superconducting"
    )
    p.add_argument("--model", default=None, help="path to a trained fidelity model")
    p.add_argument("--simulate", action="store_true", help="also run the noisy simulator")
    p.add_argument("--trajectories", type=int, default=100)
    p.add_argument("--seed", type=int, default=None)
    p.set_defaults(func=_cmd_assess)

    p = sub.add_parser(
        "decoder-benchmark", help="compare neural vs majority-vote syndrome decoding"
    )
    p.add_argument("--distance", type=int, default=5)
    p.add_argument("--error-prob", type=float, default=0.1)
    p.add_argument("--nonuniform", action="store_true", help="random per-qubit error rates")
    p.add_argument("--train-samples", type=int, default=20000)
    p.add_argument("--trials", type=int, default=50000)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_cmd_decoder_benchmark)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
