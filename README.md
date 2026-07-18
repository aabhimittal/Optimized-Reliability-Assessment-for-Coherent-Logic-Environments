# ORACLE — Optimized Reliability Assessment for Coherent Logic Environments

[![CI](https://github.com/aabhimittal/Optimized-Reliability-Assessment-for-Coherent-Logic-Environments/actions/workflows/ci.yml/badge.svg)](https://github.com/aabhimittal/Optimized-Reliability-Assessment-for-Coherent-Logic-Environments/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**AI-driven reliability assessment for quantum circuits.** ORACLE predicts how
faithfully a quantum circuit will run on noisy hardware — *before* you spend
QPU time on it — and demonstrates how machine learning improves quantum error
decoding beyond classical baselines.

## Why?

Today's quantum computers are noisy: gate errors, qubit decoherence (T1/T2),
and readout errors all degrade results. Deciding whether a circuit is worth
running on a given device — or which device to run it on — usually requires
either expensive trial execution or crude analytic estimates that ignore how
errors actually interact.

ORACLE closes that gap with a learned reliability model:

1. **Simulate** — a Monte Carlo quantum-trajectory simulator executes random
   circuits under realistic device noise (depolarizing gate errors, amplitude
   damping, pure dephasing, readout flips) to produce ground-truth fidelities.
2. **Featurize** — each (circuit, device) pair is summarized by
   physics-informed features: error-budget accumulation, decoherence exposure,
   entangling density, readout quality, and more.
3. **Learn** — a gradient-boosted regressor maps features to fidelity,
   capturing the nonlinear noise interactions that first-order analytic
   estimates miss.
4. **Decode** — a neural syndrome decoder for the repetition code shows the
   same idea applied to quantum error correction: on realistic *non-uniform*
   noise it beats the classical majority-vote decoder.

## Installation

```bash
git clone https://github.com/aabhimittal/Optimized-Reliability-Assessment-for-Coherent-Logic-Environments.git
cd Optimized-Reliability-Assessment-for-Coherent-Logic-Environments
pip install -e ".[dev]"
```

Requires Python 3.10+. Only dependencies: `numpy` and `scikit-learn`.

## Quickstart

### CLI

```bash
# 1. Build a training set: random circuits on random devices, labeled by simulation
oracle-q generate-dataset --samples 400 --out dataset.npz --seed 7

# 2. Train the fidelity predictor
oracle-q train --dataset dataset.npz --out fidelity_model.pkl

# 3. Assess a circuit's reliability: analytic vs ML vs full simulation
oracle-q assess --qubits 4 --depth 12 --model fidelity_model.pkl --simulate

# 4. Benchmark neural vs majority-vote error decoding (non-uniform noise)
oracle-q decoder-benchmark --distance 5 --error-prob 0.1 --nonuniform
```

### Python API

```python
from oracle_q import (
    DeviceProfile, FidelityPredictor, NoisySimulator,
    analytic_fidelity_estimate, generate_dataset, random_circuit,
)

# A 4-qubit device with realistic transmon-like noise
device = DeviceProfile.superconducting_like(4)
circuit = random_circuit(4, depth=12, seed=42)

# Ground truth via trajectory simulation
sim = NoisySimulator(device, seed=0)
print("simulated:", sim.estimate_fidelity(circuit, num_trajectories=200).fidelity)

# First-order analytic estimate (the non-ML baseline)
print("analytic:", analytic_fidelity_estimate(circuit, device))

# Learned prediction — instant, no simulation needed
dataset = generate_dataset(300, seed=1)
predictor = FidelityPredictor()
print("held-out:", predictor.fit(dataset))
print("predicted:", predictor.predict(circuit, device))
```

### Neural error decoding

```python
import numpy as np
from oracle_q import MajorityVoteDecoder, NeuralDecoder, RepetitionCode
from oracle_q.decoder import logical_error_rate

code = RepetitionCode(distance=5)
# Non-uniform noise: two qubits are much noisier than the rest, so the
# optimal decoder must weight votes by reliability
p = np.array([0.3, 0.3, 0.05, 0.05, 0.05])

neural = NeuralDecoder(code).fit(num_samples=40000, error_probs=p)
majority = MajorityVoteDecoder(code)

print("majority-vote LER:", logical_error_rate(majority, code, p))
print("neural decoder LER:", logical_error_rate(neural, code, p))  # lower!
```

## Architecture

```mermaid
flowchart LR
    subgraph Data generation
        RC[random_circuit] --> SIM[NoisySimulator<br/>quantum trajectories]
        DP[DeviceProfile<br/>T1 / T2 / gate & readout errors] --> SIM
        SIM --> DS[(Dataset<br/>features + fidelity labels)]
        RC --> FE[extract_features]
        DP --> FE
        FE --> DS
    end
    subgraph Learning
        DS --> FP[FidelityPredictor<br/>gradient boosting]
    end
    subgraph Assessment
        FP --> REP[Reliability report<br/>analytic vs ML vs simulated]
    end
    subgraph QEC
        CODE[RepetitionCode] --> ND[NeuralDecoder MLP]
        CODE --> MV[MajorityVoteDecoder]
        ND & MV --> LER[logical_error_rate]
    end
```

| Module | Purpose |
| --- | --- |
| `oracle_q.circuits` | Circuit IR, gate library, random circuit generator |
| `oracle_q.device` | Device calibration profiles (T1, T2, gate/readout errors) |
| `oracle_q.simulator` | Statevector + Monte Carlo trajectory noise simulation |
| `oracle_q.features` | Physics-informed feature extraction & analytic baseline |
| `oracle_q.dataset` | Labeled dataset generation |
| `oracle_q.models` | Gradient-boosted fidelity predictor |
| `oracle_q.decoder` | Repetition code, neural & majority-vote decoders |
| `oracle_q.cli` | `oracle-q` command-line interface |

See [docs/design.md](docs/design.md) for the noise model details and the
reasoning behind each feature.

## Development

```bash
pip install -e ".[dev]"
pytest                 # run the test suite
ruff check src tests   # lint
```

## License

MIT — see [LICENSE](LICENSE).
