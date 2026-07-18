"""Device calibration profiles describing the noise characteristics of hardware."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class DeviceProfile:
    """Calibration snapshot of a quantum device.

    Times are in microseconds. Error rates are probabilities per gate
    (depolarizing) or per readout.
    """

    name: str
    num_qubits: int
    t1: list[float]  # relaxation times, us
    t2: list[float]  # dephasing times, us
    readout_error: list[float]  # per-qubit assignment error probability
    gate_error_1q: float  # depolarizing probability per single-qubit gate
    gate_error_2q: float  # depolarizing probability per two-qubit gate
    gate_time_1q: float = 0.035  # us
    gate_time_2q: float = 0.30  # us
    coupling_map: list[tuple[int, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        n = self.num_qubits
        if not (len(self.t1) == len(self.t2) == len(self.readout_error) == n):
            raise ValueError("t1, t2 and readout_error must each have num_qubits entries")
        for i, (t1, t2) in enumerate(zip(self.t1, self.t2, strict=True)):
            if t1 <= 0 or t2 <= 0:
                raise ValueError(f"qubit {i}: T1 and T2 must be positive")
        if not self.coupling_map:
            self.coupling_map = [(i, i + 1) for i in range(n - 1)]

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
        cls, num_qubits: int, seed: int | np.random.Generator | None = None
    ) -> DeviceProfile:
        """Sample a plausible device: qubit-to-qubit variation around realistic means."""
        rng = np.random.default_rng(seed)
        t1 = rng.lognormal(mean=np.log(90.0), sigma=0.4, size=num_qubits)
        # T2 <= 2*T1 physically; keep it below T1 on average as on real devices.
        t2 = np.minimum(t1 * rng.uniform(0.5, 1.2, size=num_qubits), 2 * t1)
        readout = rng.uniform(0.005, 0.05, size=num_qubits)
        return cls(
            name=f"random-{rng.integers(1 << 30)}",
            num_qubits=num_qubits,
            t1=t1.tolist(),
            t2=t2.tolist(),
            readout_error=readout.tolist(),
            gate_error_1q=float(rng.uniform(1e-4, 2e-3)),
            gate_error_2q=float(rng.uniform(3e-3, 3e-2)),
        )

    # -- derived quantities ---------------------------------------------------

    def idle_error_probs(self, qubit: int, duration_us: float) -> tuple[float, float]:
        """(amplitude-damping prob, pure-dephasing prob) for idling ``duration_us``."""
        t1 = self.t1[qubit]
        t2 = self.t2[qubit]
        p_amp = 1.0 - float(np.exp(-duration_us / t1))
        # Pure dephasing rate: 1/Tphi = 1/T2 - 1/(2*T1), clipped at 0.
        inv_tphi = max(1.0 / t2 - 0.5 / t1, 0.0)
        p_phase = 0.5 * (1.0 - float(np.exp(-duration_us * inv_tphi)))
        return p_amp, p_phase

    def summary(self) -> dict[str, float]:
        return {
            "num_qubits": self.num_qubits,
            "mean_t1_us": float(np.mean(self.t1)),
            "mean_t2_us": float(np.mean(self.t2)),
            "mean_readout_error": float(np.mean(self.readout_error)),
            "gate_error_1q": self.gate_error_1q,
            "gate_error_2q": self.gate_error_2q,
        }
