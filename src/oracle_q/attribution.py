"""Error budget attribution: *where* a circuit loses its fidelity.

A single predicted number ("this circuit will run at 71% fidelity") tells an
engineer nothing actionable. What they need is the breakdown: is the loss
dominated by two-qubit gates, by idling on a short-T1 qubit, or by readout?
Which physical qubit is the bottleneck?

Attribution works in log space. Every noise channel contributes an additive
cost in nats (:class:`~oracle_q.features.NoiseBudget`), so shares are exactly
well defined and sum to one — unlike linear infidelities, which do not add.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from oracle_q.circuits import QuantumCircuit
from oracle_q.device import DeviceProfile
from oracle_q.features import NoiseBudget, noise_budget

#: Human-readable names for the noise channels, in report order.
CHANNEL_LABELS = {
    "gate_2q": "two-qubit gate errors",
    "gate_1q": "single-qubit gate errors",
    "amplitude_damping": "amplitude damping (T1)",
    "dephasing": "pure dephasing (T2)",
    "readout": "readout assignment errors",
}


@dataclass
class ErrorAttribution:
    """Decomposition of a circuit's expected infidelity on a device."""

    circuit_repr: str
    device_name: str
    budget: NoiseBudget
    include_readout: bool

    @property
    def total_cost(self) -> float:
        """Total log-space error cost in nats."""
        return self.budget.total_cost if self.include_readout else self.budget.state_cost

    @property
    def estimated_fidelity(self) -> float:
        """Fidelity implied by the attributed budget."""
        return math.exp(-self.total_cost)

    @property
    def estimated_infidelity(self) -> float:
        return 1.0 - self.estimated_fidelity

    def channel_shares(self) -> dict[str, float]:
        """Fraction of the total error cost from each channel, summing to 1.

        Returns all-zero shares for a noiseless device, where there is no
        error to attribute.
        """
        costs = self.budget.channel_costs()
        if not self.include_readout:
            costs.pop("readout")
        total = self.total_cost
        if total <= 0:
            return dict.fromkeys(costs, 0.0)
        return {name: cost / total for name, cost in costs.items()}

    def qubit_shares(self) -> dict[int, float]:
        """Fraction of the total error cost attributable to each qubit.

        Two-qubit gate costs are split evenly between the pair. Readout is
        excluded (it is a measurement-time cost, not a circuit-time one), so
        these shares sum to the state-cost fraction rather than to 1.
        """
        total = self.total_cost
        if total <= 0:
            return dict.fromkeys(self.budget.per_qubit, 0.0)
        return {q: cost / total for q, cost in self.budget.per_qubit.items()}

    def dominant_channel(self) -> str:
        """The channel responsible for the largest share of the loss."""
        shares = self.channel_shares()
        return max(shares, key=lambda name: shares[name])

    def bottleneck_qubits(self, top_k: int = 3) -> list[tuple[int, float]]:
        """The ``top_k`` worst qubits as ``(qubit, share)``, worst first."""
        ranked = sorted(self.qubit_shares().items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:top_k]

    def report(self) -> str:
        """A human-readable error budget report."""
        lines = [
            f"Error budget for {self.circuit_repr} on {self.device_name!r}",
            f"  estimated fidelity : {self.estimated_fidelity:.4f}",
            f"  total error cost   : {self.total_cost:.4f} nats",
            f"  circuit duration   : {self.budget.duration_us:.3f} us",
            "  by channel:",
        ]
        shares = self.channel_shares()
        for name, share in sorted(shares.items(), key=lambda kv: kv[1], reverse=True):
            lines.append(f"    {CHANNEL_LABELS[name]:28s} {100 * share:5.1f}%")
        lines.append("  worst qubits:")
        for qubit, share in self.bottleneck_qubits():
            lines.append(f"    qubit {qubit:<3d}                      {100 * share:5.1f}%")
        return "\n".join(lines)


def attribute_errors(
    circuit: QuantumCircuit, device: DeviceProfile, *, include_readout: bool = True
) -> ErrorAttribution:
    """Decompose the expected infidelity of ``circuit`` on ``device``.

    Set ``include_readout=False`` to attribute only the pre-measurement state
    error, matching the target that :class:`~oracle_q.models.FidelityPredictor`
    is trained on.
    """
    return ErrorAttribution(
        circuit_repr=repr(circuit),
        device_name=device.name,
        budget=noise_budget(circuit, device),
        include_readout=include_readout,
    )
