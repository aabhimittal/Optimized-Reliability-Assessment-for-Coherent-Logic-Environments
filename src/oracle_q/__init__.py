"""ORACLE: Optimized Reliability Assessment for Coherent Logic Environments.

An AI-driven toolkit for predicting and improving the reliability of quantum
circuits executed on noisy hardware. ORACLE combines a trajectory-based noisy
quantum simulator, physics-informed feature extraction, machine-learned
fidelity prediction, and a neural syndrome decoder for quantum error
correction.
"""

from oracle_q.circuits import Gate, QuantumCircuit, random_circuit
from oracle_q.dataset import generate_dataset
from oracle_q.decoder import MajorityVoteDecoder, NeuralDecoder, RepetitionCode
from oracle_q.device import DeviceProfile
from oracle_q.features import FEATURE_NAMES, analytic_fidelity_estimate, extract_features
from oracle_q.models import FidelityPredictor
from oracle_q.simulator import NoisySimulator, simulate_ideal

__version__ = "0.1.0"

__all__ = [
    "FEATURE_NAMES",
    "DeviceProfile",
    "FidelityPredictor",
    "Gate",
    "MajorityVoteDecoder",
    "NeuralDecoder",
    "NoisySimulator",
    "QuantumCircuit",
    "RepetitionCode",
    "analytic_fidelity_estimate",
    "extract_features",
    "generate_dataset",
    "random_circuit",
    "simulate_ideal",
]
