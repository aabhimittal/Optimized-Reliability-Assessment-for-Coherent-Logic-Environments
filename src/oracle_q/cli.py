"""Command-line interface: ``oracle-q <command>``."""

from __future__ import annotations

import argparse
import sys

import numpy as np

from oracle_q import __version__
from oracle_q.attribution import attribute_errors
from oracle_q.circuits import QuantumCircuit, random_circuit
from oracle_q.dataset import Dataset, generate_dataset
from oracle_q.decoder import (
    MajorityVoteDecoder,
    NeuralDecoder,
    RepetitionCode,
    logical_error_rate,
)
from oracle_q.device import DeviceProfile
from oracle_q.features import analytic_fidelity_estimate, analytic_success_probability
from oracle_q.fleet import detect_drift, rank_devices, required_shots
from oracle_q.layout import LayoutError, optimize_layout, remap_circuit
from oracle_q.models import FidelityPredictor
from oracle_q.simulator import NoisySimulator
from oracle_q.uncertainty import ConformalFidelityPredictor, InsufficientCalibrationError
from oracle_q.validation import sanitize_device, validate_device


def _make_device(args: argparse.Namespace, num_qubits: int | None = None) -> DeviceProfile:
    """Build a device from ``--device-file`` if given, else from the preset."""
    if getattr(args, "device_file", None):
        return DeviceProfile.load_json(args.device_file)
    n = num_qubits if num_qubits is not None else args.qubits
    kind = getattr(args, "device", "superconducting")
    if kind == "ideal":
        return DeviceProfile.ideal(n)
    if kind == "superconducting":
        return DeviceProfile.superconducting_like(n)
    return DeviceProfile.random(n, seed=args.seed)


def _make_circuit(args: argparse.Namespace) -> QuantumCircuit:
    return random_circuit(
        args.qubits, args.depth, two_qubit_prob=args.two_qubit_prob, seed=args.seed
    )


# -- dataset / model ----------------------------------------------------------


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

    if args.calibrate:
        split = int(len(dataset) * 0.8)
        train = Dataset(dataset.features[:split], dataset.labels[:split])
        held_out = Dataset(dataset.features[split:], dataset.labels[split:])
        conformal = ConformalFidelityPredictor().fit(train, seed=args.seed)
        print("\nConformal calibration (held-out coverage):")
        for alpha in (0.2, 0.1, 0.05):
            try:
                print(f"  {conformal.coverage(held_out, alpha=alpha)}")
            except InsufficientCalibrationError as exc:
                # Small datasets genuinely cannot support tight intervals.
                # Say so rather than emitting a meaningless one.
                print(f"  {100 * (1 - alpha):.0f}%: unavailable - {exc}")
    return 0


# -- assessment ---------------------------------------------------------------


def _cmd_assess(args: argparse.Namespace) -> int:
    device = _make_device(args)
    circuit = _make_circuit(args)

    print(f"Circuit : {circuit}")
    print(f"Device  : {device.name}")
    for key, value in device.summary().items():
        print(f"  {key:20s} {value:.6g}")

    print(f"\nAnalytic first-order fidelity estimate : {analytic_fidelity_estimate(circuit, device):.4f}")
    print(f"Analytic end-to-end success probability: {analytic_success_probability(circuit, device):.4f}")

    if args.model:
        predictor = FidelityPredictor.load(args.model)
        print(f"ML-predicted fidelity                  : {predictor.predict(circuit, device):.4f}")

    if args.simulate:
        result = NoisySimulator(device, seed=args.seed).estimate_fidelity(
            circuit, num_trajectories=args.trajectories
        )
        print(
            f"Simulated fidelity                     : "
            f"{result.fidelity:.4f} +/- {result.fidelity_std_error:.4f}"
        )

    if args.attribute:
        print()
        print(attribute_errors(circuit, device).report())
    return 0


def _cmd_attribute(args: argparse.Namespace) -> int:
    device = _make_device(args)
    print(attribute_errors(_make_circuit(args), device).report())
    return 0


# -- calibration hygiene ------------------------------------------------------


def _cmd_validate(args: argparse.Namespace) -> int:
    device = _make_device(args)
    report = validate_device(device)
    print(report)

    if report.is_valid and not args.sanitize:
        return 0

    if args.sanitize:
        fixed, repairs = sanitize_device(device)
        print()
        print(f"Sanitized: {len(repairs.issues)} repair(s)")
        for issue in repairs.issues:
            print(f"  {issue}")
        after = validate_device(fixed)
        print(f"After sanitization: {'valid' if after.is_valid else 'STILL INVALID'}")
        if args.out:
            fixed.save_json(args.out)
            print(f"Wrote repaired profile to {args.out}")
        return 0 if after.is_valid else 1

    return 1


def _cmd_drift(args: argparse.Namespace) -> int:
    reference = DeviceProfile.load_json(args.reference)
    current = DeviceProfile.load_json(args.current)
    probe = None
    if args.probe_depth > 0:
        probe = random_circuit(
            min(args.qubits, reference.num_qubits), args.probe_depth, seed=args.seed
        )
    report = detect_drift(
        reference, current, relative_threshold=args.threshold, probe_circuit=probe
    )
    print(report.report())
    return 1 if report.severity == "major" else 0


# -- optimization and scheduling ----------------------------------------------


def _cmd_layout(args: argparse.Namespace) -> int:
    device = _make_device(args, num_qubits=args.device_qubits)
    circuit = _make_circuit(args)
    print(f"Circuit : {circuit}")
    print(f"Device  : {device.name} ({device.num_qubits} qubits)")

    try:
        result = optimize_layout(circuit, device, seed=args.seed)
    except LayoutError as exc:
        print(f"\nLayout failed: {exc}")
        return 1

    print()
    print(result.report())

    if args.simulate:
        simulator = NoisySimulator(device, seed=args.seed)
        print("\nSimulated verification:")
        for label, layout in (("trivial", result.trivial), ("optimized", result.best)):
            physical = remap_circuit(circuit, layout.mapping, device.num_qubits)
            fidelity = simulator.estimate_fidelity(physical, args.trajectories).fidelity
            print(f"  {label:10s} {layout.mapping} -> fidelity {fidelity:.4f}")
    return 0


def _cmd_fleet(args: argparse.Namespace) -> int:
    if args.device_files:
        devices = [DeviceProfile.load_json(path) for path in args.device_files]
    else:
        devices = [DeviceProfile.random(args.device_qubits, seed=s) for s in range(args.num_devices)]
        devices.append(DeviceProfile.superconducting_like(args.device_qubits))

    circuit = _make_circuit(args)
    predictor = FidelityPredictor.load(args.model) if args.model else None

    print(f"Circuit : {circuit}")
    print(f"Ranking {len(devices)} device(s):\n")
    ranked = rank_devices(
        circuit, devices, predictor=predictor, use_layout=not args.no_layout, seed=args.seed
    )
    for index, score in enumerate(ranked, start=1):
        print(f"  {index}. {score}")

    usable = [s for s in ranked if s.usable]
    if not usable:
        print("\nNo device in the fleet can run this circuit.")
        return 1

    best = usable[0]
    print(f"\nSelected: {best.device_name} (fidelity {best.predicted_fidelity:.4f})")
    print(
        f"Shots for +/-{args.precision} at 95% confidence: "
        f"{required_shots(best.predicted_fidelity, args.precision)}"
    )
    if args.min_fidelity is not None and best.predicted_fidelity < args.min_fidelity:
        print(f"WARNING: below the requested floor of {args.min_fidelity}")
        return 1
    return 0


# -- error correction ---------------------------------------------------------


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


# -- parser -------------------------------------------------------------------


def _add_circuit_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--qubits", type=int, default=4)
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--two-qubit-prob", type=float, default=0.3)


def _add_device_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--device", choices=("ideal", "superconducting", "random"), default="superconducting"
    )
    parser.add_argument("--device-file", default=None, help="JSON calibration snapshot")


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
    p.add_argument("--calibrate", action="store_true", help="also report conformal coverage")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("assess", help="reliability report for a random circuit on a device")
    _add_circuit_args(p)
    _add_device_args(p)
    p.add_argument("--model", default=None, help="path to a trained fidelity model")
    p.add_argument("--simulate", action="store_true", help="also run the noisy simulator")
    p.add_argument("--attribute", action="store_true", help="also print the error budget")
    p.add_argument("--trajectories", type=int, default=100)
    p.add_argument("--seed", type=int, default=None)
    p.set_defaults(func=_cmd_assess)

    p = sub.add_parser("attribute", help="break down where a circuit loses fidelity")
    _add_circuit_args(p)
    _add_device_args(p)
    p.add_argument("--seed", type=int, default=None)
    p.set_defaults(func=_cmd_attribute)

    p = sub.add_parser("validate", help="check a calibration snapshot for physical problems")
    _add_device_args(p)
    p.add_argument("--qubits", type=int, default=4)
    p.add_argument("--sanitize", action="store_true", help="repair what can be repaired")
    p.add_argument("--out", default=None, help="write the repaired profile here")
    p.add_argument("--seed", type=int, default=None)
    p.set_defaults(func=_cmd_validate)

    p = sub.add_parser("drift", help="compare two calibration snapshots")
    p.add_argument("--reference", required=True, help="reference calibration JSON")
    p.add_argument("--current", required=True, help="current calibration JSON")
    p.add_argument("--threshold", type=float, default=0.2)
    p.add_argument("--probe-depth", type=int, default=10, help="0 to skip the probe circuit")
    p.add_argument("--qubits", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_cmd_drift)

    p = sub.add_parser("layout", help="find the most reliable qubit placement")
    _add_circuit_args(p)
    _add_device_args(p)
    p.add_argument("--device-qubits", type=int, default=8)
    p.add_argument("--simulate", action="store_true", help="verify the gain by simulation")
    p.add_argument("--trajectories", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_cmd_layout)

    p = sub.add_parser("fleet", help="rank devices and plan shots for a circuit")
    _add_circuit_args(p)
    p.add_argument("--device-files", nargs="*", default=None, help="JSON calibration snapshots")
    p.add_argument("--num-devices", type=int, default=4)
    p.add_argument("--device-qubits", type=int, default=6)
    p.add_argument("--model", default=None)
    p.add_argument("--min-fidelity", type=float, default=None)
    p.add_argument("--precision", type=float, default=0.01)
    p.add_argument("--no-layout", action="store_true", help="score the trivial layout only")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_cmd_fleet)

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
