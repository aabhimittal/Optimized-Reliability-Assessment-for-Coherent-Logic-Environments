"""Device calibration profiles describing the noise characteristics of hardware.

Real devices are *heterogeneous*: every qubit has its own coherence times and
readout fidelity, and every coupled pair has its own two-qubit gate error.
:class:`DeviceProfile` therefore accepts optional per-qubit and per-pair
overrides on top of the scalar defaults, and all consumers query it through
:meth:`DeviceProfile.error_1q` / :meth:`DeviceProfile.error_2q` rather than
reading the scalars directly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class DeviceProfile:
    """Calibration snapshot of a quantum device.

    Times are in microseconds. Error rates are probabilities per gate
    (depolarizing) or per readout.

    ``gate_error_1q`` / ``gate_error_2q`` are the device-wide defaults.
    ``gate_error_1q_per_qubit`` and ``gate_error_2q_per_pair`` override them
    for specific qubits / coupled pairs when calibration data is available.
    """

    name: str
    num_qubits: int
    t1: list[float]  # relaxation times, us
    t2: list[float]  # dephasing times, us
    readout_error: list[float]  # per-qubit assignment error probability
    gate_error_1q: float  # default depolarizing probability, single-qubit gate
    gate_error_2q: float  # default depolarizing probability, two-qubit gate
    gate_time_1q: float = 0.035  # us
    gate_time_2q: float = 0.30  # us
    # ``None`` means "assume a linear chain"; an empty list means "no
    # connectivity at all", which sanitization needs to be able to express.
    coupling_map: list[tuple[int, int]] | None = None
    gate_error_1q_per_qubit: list[float] | None = None
    gate_error_2q_per_pair: dict[tuple[int, int], float] | None = None

    def __post_init__(self) -> None:
        n = self.num_qubits
        if n < 1:
            raise ValueError("num_qubits must be >= 1")
        if not (len(self.t1) == len(self.t2) == len(self.readout_error) == n):
            raise ValueError("t1, t2 and readout_error must each have num_qubits entries")
        for i, (t1, t2) in enumerate(zip(self.t1, self.t2, strict=True)):
            if t1 <= 0 or t2 <= 0:
                raise ValueError(f"qubit {i}: T1 and T2 must be positive")
        if self.gate_error_1q_per_qubit is not None and len(self.gate_error_1q_per_qubit) != n:
            raise ValueError("gate_error_1q_per_qubit must have num_qubits entries")
        if self.coupling_map is None:
            self.coupling_map = [(i, i + 1) for i in range(n - 1)]
        self.coupling_map = [tuple(pair) for pair in self.coupling_map]
        if self.gate_error_2q_per_pair is not None:
            # Store symmetrically so lookups work in either qubit order.
            self.gate_error_2q_per_pair = {
                key: value
                for (a, b), value in self.gate_error_2q_per_pair.items()
                for key in ((a, b), (b, a))
            }

    # -- constructors ---------------------------------------------------------

    @classmethod
    def ideal(cls, num_qubits: int) -> DeviceProfile:
        """A noiseless device (useful for testing and baselines)."""
        big = 1e9
        return cls(
            name="ideal",
            num_qubits=num_qubits,
            t1=[big] * num_qubits,
            t2=[big] * num_qubits,
            readout_error=[0.0] * num_qubits,
            gate_error_1q=0.0,
            gate_error_2q=0.0,
        )

    @classmethod
    def superconducting_like(cls, num_qubits: int) -> DeviceProfile:
        """Typical present-day transmon device numbers."""
        return cls(
            name="superconducting_like",
            num_qubits=num_qubits,
            t1=[100.0] * num_qubits,
            t2=[80.0] * num_qubits,
            readout_error=[0.015] * num_qubits,
            gate_error_1q=3e-4,
            gate_error_2q=8e-3,
        )

    @classmethod
    def random(
        cls,
        num_qubits: int,
        seed: int | np.random.Generator | None = None,
        *,
        heterogeneous: bool = True,
    ) -> DeviceProfile:
        """Sample a plausible device: qubit-to-qubit variation around realistic means.

        With ``heterogeneous=True`` (the default) each qubit and each coupled
        pair also gets its own gate error, spanning roughly an order of
        magnitude as on real hardware.
        """
        rng = np.random.default_rng(seed)
        t1 = rng.lognormal(mean=np.log(90.0), sigma=0.4, size=num_qubits)
        # T2 <= 2*T1 physically; keep it below T1 on average as on real devices.
        t2 = np.minimum(t1 * rng.uniform(0.5, 1.2, size=num_qubits), 2 * t1)
        readout = rng.uniform(0.005, 0.05, size=num_qubits)
        mean_1q = float(rng.uniform(1e-4, 2e-3))
        mean_2q = float(rng.uniform(3e-3, 3e-2))
        coupling = [(i, i + 1) for i in range(num_qubits - 1)]

        per_qubit = per_pair = None
        if heterogeneous:
            per_qubit = np.clip(
                mean_1q * rng.lognormal(0.0, 0.6, size=num_qubits), 0.0, 0.5
            ).tolist()
            per_pair = {
                pair: float(np.clip(mean_2q * rng.lognormal(0.0, 0.6), 0.0, 0.5))
                for pair in coupling
            }

        return cls(
            name=f"random-{rng.integers(1 << 30)}",
            num_qubits=num_qubits,
            t1=t1.tolist(),
            t2=t2.tolist(),
            readout_error=readout.tolist(),
            gate_error_1q=mean_1q,
            gate_error_2q=mean_2q,
            coupling_map=coupling,
            gate_error_1q_per_qubit=per_qubit,
            gate_error_2q_per_pair=per_pair,
        )

    # -- serialization --------------------------------------------------------

    def to_dict(self) -> dict:
        """JSON-serializable representation of this calibration snapshot.

        Pair keys become ``[q0, q1, error]`` triples because JSON object keys
        cannot be tuples.
        """
        pairs = None
        if self.gate_error_2q_per_pair is not None:
            # The stored map is symmetric; emit each undirected pair once.
            seen: set[tuple[int, int]] = set()
            pairs = []
            for (a, b), error in self.gate_error_2q_per_pair.items():
                canonical = (min(a, b), max(a, b))
                if canonical not in seen:
                    seen.add(canonical)
                    pairs.append([canonical[0], canonical[1], error])
        return {
            "name": self.name,
            "num_qubits": self.num_qubits,
            "t1": list(self.t1),
            "t2": list(self.t2),
            "readout_error": list(self.readout_error),
            "gate_error_1q": self.gate_error_1q,
            "gate_error_2q": self.gate_error_2q,
            "gate_time_1q": self.gate_time_1q,
            "gate_time_2q": self.gate_time_2q,
            "coupling_map": [list(pair) for pair in self.coupling_map],
            "gate_error_1q_per_qubit": (
                list(self.gate_error_1q_per_qubit)
                if self.gate_error_1q_per_qubit is not None
                else None
            ),
            "gate_error_2q_per_pair": pairs,
        }

    @classmethod
    def from_dict(cls, data: dict) -> DeviceProfile:
        """Rebuild a profile from :meth:`to_dict` output.

        Missing optional fields fall back to their defaults, so a minimal
        vendor export with just coherence times and error rates loads fine.
        """
        required = {"name", "num_qubits", "t1", "t2", "readout_error"}
        missing = sorted(required - data.keys())
        if missing:
            raise ValueError(f"calibration data is missing required fields: {missing}")

        pairs = data.get("gate_error_2q_per_pair")
        return cls(
            name=str(data["name"]),
            num_qubits=int(data["num_qubits"]),
            t1=[float(v) for v in data["t1"]],
            t2=[float(v) for v in data["t2"]],
            readout_error=[float(v) for v in data["readout_error"]],
            gate_error_1q=float(data.get("gate_error_1q", 0.0)),
            gate_error_2q=float(data.get("gate_error_2q", 0.0)),
            gate_time_1q=float(data.get("gate_time_1q", 0.035)),
            gate_time_2q=float(data.get("gate_time_2q", 0.30)),
            coupling_map=(
                [tuple(pair) for pair in data["coupling_map"]]
                if data.get("coupling_map") is not None
                else None
            ),
            gate_error_1q_per_qubit=(
                [float(v) for v in data["gate_error_1q_per_qubit"]]
                if data.get("gate_error_1q_per_qubit") is not None
                else None
            ),
            gate_error_2q_per_pair=(
                {(int(a), int(b)): float(error) for a, b, error in pairs}
                if pairs is not None
                else None
            ),
        )

    def save_json(self, path: str | Path) -> None:
        """Write this calibration snapshot to a JSON file."""
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load_json(cls, path: str | Path) -> DeviceProfile:
        """Read a calibration snapshot from a JSON file."""
        with open(path) as fh:
            return cls.from_dict(json.load(fh))

    # -- error lookups --------------------------------------------------------

    def error_1q(self, qubit: int) -> float:
        """Single-qubit depolarizing probability for ``qubit``."""
        if self.gate_error_1q_per_qubit is None:
            return self.gate_error_1q
        return self.gate_error_1q_per_qubit[qubit]

    def error_2q(self, q0: int, q1: int) -> float:
        """Two-qubit depolarizing probability for the pair ``(q0, q1)``.

        Falls back to the device-wide default for pairs without calibration
        data (e.g. a pair reachable only after routing).
        """
        if self.gate_error_2q_per_pair is None:
            return self.gate_error_2q
        return self.gate_error_2q_per_pair.get((q0, q1), self.gate_error_2q)

    def is_coupled(self, q0: int, q1: int) -> bool:
        """Whether a two-qubit gate can be applied directly to ``(q0, q1)``."""
        return (q0, q1) in self.coupling_map or (q1, q0) in self.coupling_map

    # -- derived quantities ---------------------------------------------------

    def idle_error_probs(self, qubit: int, duration_us: float) -> tuple[float, float]:
        """(amplitude-damping prob, pure-dephasing prob) for idling ``duration_us``."""
        p_amp = 1.0 - float(np.exp(-duration_us / self.t1[qubit]))
        # Pure dephasing rate: 1/Tphi = 1/T2 - 1/(2*T1), clipped at 0.
        p_phase = 0.5 * (1.0 - float(np.exp(-duration_us * self.dephasing_rate(qubit))))
        return p_amp, p_phase

    def dephasing_rate(self, qubit: int) -> float:
        """Pure dephasing rate ``1/Tphi = 1/T2 - 1/(2*T1)``, clipped at zero."""
        return max(1.0 / self.t2[qubit] - 0.5 / self.t1[qubit], 0.0)

    def summary(self) -> dict[str, float]:
        return {
            "num_qubits": self.num_qubits,
            "mean_t1_us": float(np.mean(self.t1)),
            "mean_t2_us": float(np.mean(self.t2)),
            "min_t1_us": float(np.min(self.t1)),
            "mean_readout_error": float(np.mean(self.readout_error)),
            "gate_error_1q": float(np.mean([self.error_1q(q) for q in range(self.num_qubits)])),
            "gate_error_2q": float(
                np.mean([self.error_2q(a, b) for a, b in self.coupling_map])
                if self.coupling_map
                else self.gate_error_2q
            ),
        }
