"""Fleet-level scheduling: which machine, how many shots, and has it drifted?

Operators rarely have one device — they have a fleet, and every device is
recalibrated on its own cadence. Three questions follow, and this module
answers each:

* **Where should this job run?** :func:`rank_devices` scores a circuit against
  every device in the fleet, optionally choosing the best qubit layout on each.
* **How much QPU time will it take?** :func:`required_shots` converts a target
  precision into a shot count, accounting for the fact that a noisier device
  needs more shots to resolve the same signal.
* **Is my model still valid?** :func:`detect_drift` compares a fresh
  calibration snapshot against the reference the model was built on and
  reports what moved — and, more usefully, what that does to the fidelity you
  should now expect.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from oracle_q.circuits import QuantumCircuit
from oracle_q.device import DeviceProfile
from oracle_q.features import analytic_fidelity_estimate
from oracle_q.layout import LayoutError, optimize_layout
from oracle_q.models import FidelityPredictor

# Two-sided normal quantiles for the confidence levels we support directly.
_Z_SCORES = {0.80: 1.2816, 0.90: 1.6449, 0.95: 1.9600, 0.99: 2.5758}


@dataclass
class DeviceScore:
    """A single device's suitability for a circuit."""

    device: DeviceProfile
    predicted_fidelity: float
    source: str  # "model" or "analytic"
    layout: tuple[int, ...] | None = None
    note: str | None = None

    @property
    def device_name(self) -> str:
        return self.device.name

    @property
    def usable(self) -> bool:
        """False when the circuit cannot be placed on this device at all."""
        return self.note is None

    def __str__(self) -> str:
        if not self.usable:
            return f"{self.device_name:24s}  unusable: {self.note}"
        layout = f"  layout={self.layout}" if self.layout is not None else ""
        return f"{self.device_name:24s}  fidelity={self.predicted_fidelity:.4f}{layout}"


def rank_devices(
    circuit: QuantumCircuit,
    devices: list[DeviceProfile],
    *,
    predictor: FidelityPredictor | None = None,
    use_layout: bool = True,
    seed: int | None = 0,
) -> list[DeviceScore]:
    """Score every device for ``circuit``, best first.

    Uses ``predictor`` when supplied, otherwise the analytic estimate. With
    ``use_layout=True`` each device is scored at its *best* qubit placement
    rather than the trivial one, which is what a real scheduler would run.

    Devices the circuit cannot be placed on (too few qubits, or connectivity
    that no placement satisfies) are still returned, marked unusable and
    sorted last, so a caller can report *why* a device was skipped.
    """
    scores: list[DeviceScore] = []
    for device in devices:
        if circuit.num_qubits > device.num_qubits:
            scores.append(
                DeviceScore(
                    device=device,
                    predicted_fidelity=0.0,
                    source="analytic",
                    note=f"needs {circuit.num_qubits} qubits, has {device.num_qubits}",
                )
            )
            continue

        placed, mapping = circuit, None
        if use_layout:
            try:
                result = optimize_layout(circuit, device, seed=seed)
            except LayoutError as exc:
                scores.append(
                    DeviceScore(
                        device=device,
                        predicted_fidelity=0.0,
                        source="analytic",
                        note=str(exc).split(";")[0],
                    )
                )
                continue
            mapping = result.best.mapping
            # Score the circuit as it would actually be placed. Relabelling
            # the device's qubits is equivalent and keeps the circuit width.
            placed, device_view = circuit, _permuted_view(device, mapping)
        else:
            device_view = device

        if predictor is not None:
            fidelity = predictor.predict(placed, device_view)
            source = "model"
        else:
            fidelity = analytic_fidelity_estimate(placed, device_view)
            source = "analytic"

        scores.append(
            DeviceScore(
                device=device,
                predicted_fidelity=float(fidelity),
                source=source,
                layout=mapping,
            )
        )

    return sorted(scores, key=lambda s: (s.usable, s.predicted_fidelity), reverse=True)


def _permuted_view(device: DeviceProfile, mapping: tuple[int, ...]) -> DeviceProfile:
    """A device whose qubit ``i`` carries the calibration of ``mapping[i]``.

    Lets circuit-shaped tools (features, predictor) score a specific placement
    without rewriting the circuit.
    """
    n = len(mapping)
    index = {physical: logical for logical, physical in enumerate(mapping)}
    coupling = [
        (index[a], index[b])
        for a, b in device.coupling_map
        if a in index and b in index
    ]
    return DeviceProfile(
        name=device.name,
        num_qubits=n,
        t1=[device.t1[p] for p in mapping],
        t2=[device.t2[p] for p in mapping],
        readout_error=[device.readout_error[p] for p in mapping],
        gate_error_1q=device.gate_error_1q,
        gate_error_2q=device.gate_error_2q,
        gate_time_1q=device.gate_time_1q,
        gate_time_2q=device.gate_time_2q,
        coupling_map=coupling,
        gate_error_1q_per_qubit=[device.error_1q(p) for p in mapping],
        gate_error_2q_per_pair={
            (index[a], index[b]): device.error_2q(a, b)
            for a, b in device.coupling_map
            if a in index and b in index
        },
    )


def select_device(
    circuit: QuantumCircuit,
    devices: list[DeviceProfile],
    *,
    min_fidelity: float | None = None,
    predictor: FidelityPredictor | None = None,
    use_layout: bool = True,
    seed: int | None = 0,
) -> DeviceScore | None:
    """Pick the best device for ``circuit``, or ``None`` if none qualifies.

    Returns ``None`` for an empty fleet, when no device can host the circuit,
    or when the best device falls short of ``min_fidelity`` — the caller
    decides whether to wait, re-compile, or run anyway.
    """
    ranked = [s for s in rank_devices(
        circuit, devices, predictor=predictor, use_layout=use_layout, seed=seed
    ) if s.usable]
    if not ranked:
        return None
    best = ranked[0]
    if min_fidelity is not None and best.predicted_fidelity < min_fidelity:
        return None
    return best


def required_shots(
    success_probability: float,
    target_absolute_error: float,
    confidence: float = 0.95,
) -> int:
    """Shots needed to estimate an outcome probability to a target precision.

    Uses the normal approximation to the binomial:
    ``n = z^2 * p(1-p) / e^2``. Note that ``p`` here is the probability of the
    outcome being estimated, so a *noisier* device — one whose distribution
    has been pushed toward 0.5 — needs more shots, which is the effect that
    makes shot budgeting on poor hardware so expensive.
    """
    if not 0.0 <= success_probability <= 1.0:
        raise ValueError("success_probability must be in [0, 1]")
    if target_absolute_error <= 0:
        raise ValueError("target_absolute_error must be positive")
    if confidence not in _Z_SCORES:
        raise ValueError(f"confidence must be one of {sorted(_Z_SCORES)}")

    z = _Z_SCORES[confidence]
    variance = success_probability * (1.0 - success_probability)
    # A degenerate p (0 or 1) has zero variance; one shot still has to be run.
    return max(1, math.ceil(z**2 * variance / target_absolute_error**2))


# -- calibration drift --------------------------------------------------------


@dataclass(frozen=True)
class DriftItem:
    """A single calibration metric that moved between two snapshots."""

    metric: str
    location: str
    reference: float
    current: float

    @property
    def relative_change(self) -> float:
        """Signed relative change; ``inf`` when the reference value was zero."""
        if self.reference == 0:
            return 0.0 if self.current == 0 else float("inf")
        return (self.current - self.reference) / self.reference

    @property
    def degraded(self) -> bool:
        """Whether the change makes the device worse.

        Longer coherence times are better; higher error rates are worse.
        """
        improving_when_larger = self.metric in ("T1", "T2")
        return (self.relative_change < 0) if improving_when_larger else (self.relative_change > 0)

    def __str__(self) -> str:
        arrow = "worse" if self.degraded else "better"
        return (
            f"{self.metric:>8s} @ {self.location:<10s} "
            f"{self.reference:.4g} -> {self.current:.4g} "
            f"({100 * self.relative_change:+.1f}%, {arrow})"
        )


@dataclass
class DriftReport:
    """Comparison of a current calibration snapshot against a reference."""

    device_name: str
    items: list[DriftItem] = field(default_factory=list)
    threshold: float = 0.2
    reference_fidelity: float | None = None
    current_fidelity: float | None = None

    @property
    def has_drift(self) -> bool:
        return bool(self.items)

    @property
    def degradations(self) -> list[DriftItem]:
        return [i for i in self.items if i.degraded]

    @property
    def max_relative_change(self) -> float:
        return max((abs(i.relative_change) for i in self.items), default=0.0)

    @property
    def severity(self) -> str:
        """``none``, ``minor`` (below 2x threshold) or ``major``."""
        if not self.items:
            return "none"
        return "major" if self.max_relative_change >= 2 * self.threshold else "minor"

    @property
    def fidelity_shift(self) -> float | None:
        """Change in probe-circuit fidelity, if a probe circuit was supplied."""
        if self.reference_fidelity is None or self.current_fidelity is None:
            return None
        return self.current_fidelity - self.reference_fidelity

    def report(self) -> str:
        lines = [f"Drift report for {self.device_name!r}: {self.severity}"]
        if self.fidelity_shift is not None:
            lines.append(
                f"  probe circuit fidelity {self.reference_fidelity:.4f} -> "
                f"{self.current_fidelity:.4f} ({self.fidelity_shift:+.4f})"
            )
        if not self.items:
            lines.append(f"  no metric moved by more than {100 * self.threshold:.0f}%")
        for item in sorted(self.items, key=lambda i: abs(i.relative_change), reverse=True):
            lines.append(f"  {item}")
        return "\n".join(lines)


def detect_drift(
    reference: DeviceProfile,
    current: DeviceProfile,
    *,
    relative_threshold: float = 0.2,
    probe_circuit: QuantumCircuit | None = None,
) -> DriftReport:
    """Report every calibration metric that moved by more than the threshold.

    Both snapshots must describe the same device geometry. Supply a
    ``probe_circuit`` to also quantify what the drift does to a workload you
    care about — the number that actually decides whether to retrain.
    """
    if reference.num_qubits != current.num_qubits:
        raise ValueError(
            f"cannot compare snapshots of different sizes: "
            f"{reference.num_qubits} vs {current.num_qubits} qubits"
        )
    if relative_threshold <= 0:
        raise ValueError("relative_threshold must be positive")

    items: list[DriftItem] = []

    def consider(metric: str, location: str, before: float, after: float) -> None:
        item = DriftItem(metric=metric, location=location, reference=before, current=after)
        if not np.isfinite(before) or not np.isfinite(after):
            return
        if abs(item.relative_change) > relative_threshold:
            items.append(item)

    for q in range(reference.num_qubits):
        loc = f"qubit {q}"
        consider("T1", loc, reference.t1[q], current.t1[q])
        consider("T2", loc, reference.t2[q], current.t2[q])
        consider("readout", loc, reference.readout_error[q], current.readout_error[q])
        consider("err_1q", loc, reference.error_1q(q), current.error_1q(q))

    shared_pairs = {(min(a, b), max(a, b)) for a, b in reference.coupling_map} & {
        (min(a, b), max(a, b)) for a, b in current.coupling_map
    }
    for pair in sorted(shared_pairs):
        consider("err_2q", f"pair {pair}", reference.error_2q(*pair), current.error_2q(*pair))

    ref_fidelity = cur_fidelity = None
    if probe_circuit is not None:
        ref_fidelity = analytic_fidelity_estimate(probe_circuit, reference)
        cur_fidelity = analytic_fidelity_estimate(probe_circuit, current)

    return DriftReport(
        device_name=current.name,
        items=items,
        threshold=relative_threshold,
        reference_fidelity=ref_fidelity,
        current_fidelity=cur_fidelity,
    )
