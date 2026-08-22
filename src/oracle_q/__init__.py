"""ORACLE: Optimized Reliability Assessment for Coherent Logic Environments.

An AI-driven toolkit for predicting and improving the reliability of quantum
circuits executed on noisy hardware. ORACLE combines a trajectory-based noisy
quantum simulator, physics-informed feature extraction, machine-learned
fidelity prediction with calibrated uncertainty, noise-aware qubit layout
optimization, fleet scheduling, and a neural syndrome decoder for quantum
error correction.
"""

from oracle_q.attribution import ErrorAttribution, attribute_errors
from oracle_q.circuits import Gate, QuantumCircuit, random_circuit
from oracle_q.dataset import Dataset, generate_dataset
from oracle_q.decoder import MajorityVoteDecoder, NeuralDecoder, RepetitionCode
from oracle_q.device import DeviceProfile
from oracle_q.features import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    NoiseBudget,
    analytic_fidelity_estimate,
    analytic_success_probability,
    extract_features,
    log_analytic_fidelity,
    noise_budget,
)
from oracle_q.fleet import (
    DeviceScore,
    DriftReport,
    detect_drift,
    rank_devices,
    required_shots,
    select_device,
)
from oracle_q.layout import Layout, LayoutError, optimize_layout, remap_circuit
from oracle_q.models import FidelityPredictor, StaleModelError
from oracle_q.simulator import NoisySimulator, simulate_ideal
from oracle_q.uncertainty import (
    ConformalFidelityPredictor,
    NoveltyDetector,
    PredictionInterval,
)
from oracle_q.validation import (
    CalibrationError,
    ValidationReport,
    sanitize_device,
    validate_device,
)

__version__ = "0.2.0"

__all__ = [
    "FEATURE_NAMES",
    "FEATURE_SCHEMA_VERSION",
    "CalibrationError",
    "ConformalFidelityPredictor",
    "Dataset",
    "DeviceProfile",
    "DeviceScore",
    "DriftReport",
    "ErrorAttribution",
    "FidelityPredictor",
    "Gate",
    "Layout",
    "LayoutError",
    "MajorityVoteDecoder",
    "NeuralDecoder",
    "NoiseBudget",
    "NoisySimulator",
    "NoveltyDetector",
    "PredictionInterval",
    "QuantumCircuit",
    "RepetitionCode",
    "StaleModelError",
    "ValidationReport",
    "analytic_fidelity_estimate",
    "analytic_success_probability",
    "attribute_errors",
    "detect_drift",
    "extract_features",
    "generate_dataset",
    "log_analytic_fidelity",
    "noise_budget",
    "optimize_layout",
    "random_circuit",
    "rank_devices",
    "remap_circuit",
    "required_shots",
    "sanitize_device",
    "select_device",
    "simulate_ideal",
    "validate_device",
]
