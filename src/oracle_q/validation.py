"""Calibration data hygiene.

Vendor calibration feeds are messy: fields go missing, fits diverge, a qubit
drops out mid-calibration and reports ``NaN``, or a T2 fit returns a value
that violates the ``T2 <= 2*T1`` bound. Feeding any of that into a reliability
model silently produces confident nonsense.

:func:`validate_device` inspects a :class:`~oracle_q.device.DeviceProfile` and
reports every physical and structural problem it finds, separated into errors
(the profile is unusable) and warnings (usable but suspicious).
:func:`sanitize_device` repairs what can be repaired and tells you what it
changed, so a pipeline can keep running on a partially broken snapshot.

The :class:`~oracle_q.device.DeviceProfile` constructor already rejects
structurally impossible input (mismatched array lengths, non-positive
coherence times). This module covers what a constructor cannot reasonably
reject: physics violations, non-finite fits, dead qubits, and malformed
connectivity.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from oracle_q.device import DeviceProfile

ERROR = "error"
WARNING = "warning"


@dataclass(frozen=True)
class Issue:
    """A single problem found in a calibration snapshot."""

    severity: str  # ERROR or WARNING
    code: str  # stable machine-readable identifier
    message: str
    location: str | None = None  # e.g. "qubit 3" or "pair (0, 1)"

    def __str__(self) -> str:
        where = f" [{self.location}]" if self.location else ""
        return f"{self.severity.upper()}: {self.code}{where}: {self.message}"


@dataclass
class ValidationReport:
    """Result of validating a device profile."""

    device_name: str
    issues: list[Issue] = field(default_factory=list)

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == ERROR]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == WARNING]

    @property
    def is_valid(self) -> bool:
        """True when nothing blocks using this profile (warnings are allowed)."""
        return not self.errors

    def codes(self) -> set[str]:
        return {i.code for i in self.issues}

    def raise_if_invalid(self) -> None:
        """Raise :class:`CalibrationError` if any error-severity issue was found."""
        if not self.is_valid:
            joined = "\n  ".join(str(i) for i in self.errors)
            raise CalibrationError(
                f"device {self.device_name!r} failed calibration validation:\n  {joined}"
            )

    def __str__(self) -> str:
        if not self.issues:
            return f"{self.device_name}: OK (no issues)"
        lines = [f"{self.device_name}: {len(self.errors)} error(s), {len(self.warnings)} warning(s)"]
        lines.extend(f"  {i}" for i in self.issues)
        return "\n".join(lines)


class CalibrationError(ValueError):
    """Raised when a device profile is unusable for reliability assessment."""


def _finite(value: float) -> bool:
    return bool(np.isfinite(value))


def validate_device(device: DeviceProfile) -> ValidationReport:
    """Check ``device`` for physical and structural problems.

    Errors reported:

    - non-finite (``NaN``/``inf``) coherence times, error rates or gate times
    - ``T2 > 2*T1`` (violates the physical bound)
    - probabilities outside ``[0, 1]``
    - non-positive gate durations
    - coupling-map entries with out-of-range indices or self-loops

    Warnings reported:

    - readout error above 0.5 (worse than guessing; usually inverted labels)
    - gate error above 0.5 (beyond the fully depolarizing limit for a qubit)
    - "dead" qubits whose T1 is not much longer than a gate
    - duplicated coupling-map entries
    - a coupling map that leaves qubits unreachable
    """
    report = ValidationReport(device_name=device.name)
    add = report.issues.append
    n = device.num_qubits

    for q in range(n):
        t1, t2 = device.t1[q], device.t2[q]
        loc = f"qubit {q}"

        if not _finite(t1):
            add(Issue(ERROR, "nonfinite_t1", f"T1 is {t1}", loc))
        if not _finite(t2):
            add(Issue(ERROR, "nonfinite_t2", f"T2 is {t2}", loc))
        if _finite(t1) and _finite(t2) and t2 > 2 * t1 * (1 + 1e-9):
            add(
                Issue(
                    ERROR,
                    "t2_exceeds_2t1",
                    f"T2={t2:.4g}us exceeds the physical bound 2*T1={2 * t1:.4g}us",
                    loc,
                )
            )
        if _finite(t1) and t1 <= 10 * device.gate_time_2q:
            add(
                Issue(
                    WARNING,
                    "dead_qubit",
                    f"T1={t1:.4g}us is within 10x of the two-qubit gate time "
                    f"({device.gate_time_2q:.4g}us); this qubit cannot hold a state",
                    loc,
                )
            )

        ro = device.readout_error[q]
        if not _finite(ro):
            add(Issue(ERROR, "nonfinite_readout_error", f"readout error is {ro}", loc))
        elif not 0.0 <= ro <= 1.0:
            add(Issue(ERROR, "readout_error_out_of_range", f"readout error {ro} is not in [0, 1]", loc))
        elif ro > 0.5:
            add(
                Issue(
                    WARNING,
                    "readout_error_above_half",
                    f"readout error {ro:.3f} is worse than guessing; "
                    "check for inverted assignment labels",
                    loc,
                )
            )

        e1 = device.error_1q(q)
        if not _finite(e1):
            add(Issue(ERROR, "nonfinite_gate_error", f"1q gate error is {e1}", loc))
        elif not 0.0 <= e1 <= 1.0:
            add(Issue(ERROR, "gate_error_out_of_range", f"1q gate error {e1} is not in [0, 1]", loc))
        elif e1 > 0.5:
            add(
                Issue(
                    WARNING,
                    "gate_error_above_half",
                    f"1q gate error {e1:.3f} exceeds the fully depolarizing limit",
                    loc,
                )
            )

    for time_name in ("gate_time_1q", "gate_time_2q"):
        value = getattr(device, time_name)
        if not _finite(value):
            add(Issue(ERROR, "nonfinite_gate_time", f"{time_name} is {value}"))
        elif value <= 0:
            add(Issue(ERROR, "nonpositive_gate_time", f"{time_name}={value} must be positive"))

    seen: set[tuple[int, int]] = set()
    for pair in device.coupling_map:
        a, b = pair
        loc = f"pair {pair}"
        if a == b:
            add(Issue(ERROR, "coupling_self_loop", "coupling map contains a self-loop", loc))
            continue
        if not (0 <= a < n and 0 <= b < n):
            add(
                Issue(
                    ERROR,
                    "coupling_index_out_of_range",
                    f"coupling map references a qubit outside [0, {n})",
                    loc,
                )
            )
            continue
        canonical = (min(a, b), max(a, b))
        if canonical in seen:
            add(Issue(WARNING, "coupling_duplicate", "duplicated coupling map entry", loc))
        seen.add(canonical)

        e2 = device.error_2q(a, b)
        if not _finite(e2):
            add(Issue(ERROR, "nonfinite_gate_error", f"2q gate error is {e2}", loc))
        elif not 0.0 <= e2 <= 1.0:
            add(Issue(ERROR, "gate_error_out_of_range", f"2q gate error {e2} is not in [0, 1]", loc))
        elif e2 > 0.5:
            add(
                Issue(
                    WARNING,
                    "gate_error_above_half",
                    f"2q gate error {e2:.3f} exceeds the fully depolarizing limit",
                    loc,
                )
            )

    if n > 1:
        unreachable = sorted(set(range(n)) - _reachable_qubits(device))
        if unreachable:
            add(
                Issue(
                    WARNING,
                    "disconnected_coupling_map",
                    f"qubits {unreachable} cannot be reached by two-qubit gates",
                )
            )

    return report


def _reachable_qubits(device: DeviceProfile) -> set[int]:
    """Qubits in the connected component of the coupling map containing qubit 0."""
    n = device.num_qubits
    neighbours: dict[int, list[int]] = {q: [] for q in range(n)}
    for a, b in device.coupling_map:
        if a != b and 0 <= a < n and 0 <= b < n:
            neighbours[a].append(b)
            neighbours[b].append(a)
    seen = {0}
    stack = [0]
    while stack:
        current = stack.pop()
        for nxt in neighbours[current]:
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


def sanitize_device(
    device: DeviceProfile, *, fallback_t1: float = 1.0, fallback_t2: float = 1.0
) -> tuple[DeviceProfile, ValidationReport]:
    """Return a physically valid copy of ``device`` plus a report of the repairs.

    Repairs applied:

    - non-finite coherence times are replaced by the median of the finite ones
      (or ``fallback_t1`` / ``fallback_t2`` when none are finite)
    - ``T2`` is clamped to ``2*T1``
    - non-finite probabilities become 0, and finite ones are clamped to ``[0, 1]``
    - non-positive or non-finite gate times fall back to the class defaults
    - self-loops, out-of-range entries and duplicates are dropped from the
      coupling map

    The returned report lists what was changed, each as a warning. Sanitizing
    is lossy: a repaired profile is a guess, not a measurement. Prefer
    re-running calibration when the report is non-empty.
    """
    report = ValidationReport(device_name=device.name)
    add = report.issues.append
    n = device.num_qubits

    t1 = np.asarray(device.t1, dtype=float)
    t2 = np.asarray(device.t2, dtype=float)

    for name, values, fallback in (("T1", t1, fallback_t1), ("T2", t2, fallback_t2)):
        bad = ~np.isfinite(values) | (values <= 0)
        if bad.any():
            good = values[~bad]
            replacement = float(np.median(good)) if good.size else float(fallback)
            for q in np.flatnonzero(bad):
                add(
                    Issue(
                        WARNING,
                        "repaired_coherence_time",
                        f"{name}={values[q]} replaced with {replacement:.4g}us",
                        f"qubit {q}",
                    )
                )
            values[bad] = replacement

    over = t2 > 2 * t1
    for q in np.flatnonzero(over):
        add(
            Issue(
                WARNING,
                "repaired_t2_bound",
                f"T2={t2[q]:.4g}us clamped to 2*T1={2 * t1[q]:.4g}us",
                f"qubit {q}",
            )
        )
    t2 = np.minimum(t2, 2 * t1)

    def clamp_probs(values: np.ndarray, label: str) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        bad = ~np.isfinite(values)
        if bad.any():
            for q in np.flatnonzero(bad):
                add(Issue(WARNING, "repaired_probability", f"{label} was non-finite, set to 0", f"qubit {q}"))
            values = np.where(bad, 0.0, values)
        clipped = np.clip(values, 0.0, 1.0)
        for q in np.flatnonzero(clipped != values):
            add(
                Issue(
                    WARNING,
                    "repaired_probability",
                    f"{label}={values[q]:.4g} clamped to {clipped[q]:.4g}",
                    f"qubit {q}",
                )
            )
        return clipped

    readout = clamp_probs(np.asarray(device.readout_error, dtype=float), "readout error")
    per_qubit = (
        clamp_probs(np.asarray(device.gate_error_1q_per_qubit, dtype=float), "1q gate error").tolist()
        if device.gate_error_1q_per_qubit is not None
        else None
    )

    times = {}
    defaults = {"gate_time_1q": 0.035, "gate_time_2q": 0.30}
    for name, default in defaults.items():
        value = getattr(device, name)
        if not np.isfinite(value) or value <= 0:
            add(Issue(WARNING, "repaired_gate_time", f"{name}={value} replaced with {default}us"))
            value = default
        times[name] = float(value)

    coupling: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for a, b in device.coupling_map:
        canonical = (min(a, b), max(a, b))
        if a == b or not (0 <= a < n and 0 <= b < n):
            add(Issue(WARNING, "dropped_coupling_entry", f"dropped invalid entry {(a, b)}"))
            continue
        if canonical in seen:
            add(Issue(WARNING, "dropped_coupling_entry", f"dropped duplicate entry {(a, b)}"))
            continue
        seen.add(canonical)
        coupling.append((a, b))

    per_pair = None
    if device.gate_error_2q_per_pair is not None:
        per_pair = {}
        for pair in coupling:
            value = float(device.error_2q(*pair))
            if not np.isfinite(value):
                add(Issue(WARNING, "repaired_probability", "2q gate error was non-finite, set to 0", f"pair {pair}"))
                value = 0.0
            clipped = float(np.clip(value, 0.0, 1.0))
            if clipped != value:
                add(
                    Issue(
                        WARNING,
                        "repaired_probability",
                        f"2q gate error={value:.4g} clamped to {clipped:.4g}",
                        f"pair {pair}",
                    )
                )
            per_pair[pair] = clipped

    scalars = {}
    for name in ("gate_error_1q", "gate_error_2q"):
        value = float(getattr(device, name))
        if not np.isfinite(value):
            add(Issue(WARNING, "repaired_probability", f"{name} was non-finite, set to 0"))
            value = 0.0
        clipped = float(np.clip(value, 0.0, 1.0))
        if clipped != value:
            add(Issue(WARNING, "repaired_probability", f"{name}={value:.4g} clamped to {clipped:.4g}"))
        scalars[name] = clipped

    sanitized = replace(
        device,
        t1=t1.tolist(),
        t2=t2.tolist(),
        readout_error=readout.tolist(),
        gate_error_1q_per_qubit=per_qubit,
        gate_error_2q_per_pair=per_pair,
        coupling_map=coupling,
        **times,
        **scalars,
    )
    return sanitized, report
