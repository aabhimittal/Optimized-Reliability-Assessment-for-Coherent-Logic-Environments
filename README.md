# ORACLE — Optimized Reliability Assessment for Coherent Logic Environments

[![CI](https://github.com/aabhimittal/Optimized-Reliability-Assessment-for-Coherent-Logic-Environments/actions/workflows/ci.yml/badge.svg)](https://github.com/aabhimittal/Optimized-Reliability-Assessment-for-Coherent-Logic-Environments/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**AI-driven reliability assessment for quantum circuits.** ORACLE predicts how
faithfully a quantum circuit will run on noisy hardware — *before* you spend
QPU time on it — tells you **where** the fidelity goes, **which qubits** to run
it on, **which machine** in your fleet to pick, and **how much** to trust the
answer.

## Why?

Today's quantum computers are noisy and *heterogeneous*: every qubit has its
own coherence times and readout fidelity, every coupled pair its own two-qubit
gate error, and all of it drifts between calibrations. Deciding whether a
circuit is worth running — and where — usually means either burning QPU time
on trial execution or trusting analytic estimates that ignore how errors
actually interact.

ORACLE closes that gap:

| Question | Answer |
| --- | --- |
| Will this circuit work? | ML fidelity prediction trained on trajectory simulation |
| How sure are you? | Conformal prediction intervals with a coverage guarantee |
| Have you seen anything like it? | Mahalanobis novelty detection flags extrapolation |
| Where does the fidelity go? | Per-channel, per-qubit error budget attribution |
| Which qubits should I use? | Noise-aware layout optimization over the coupling map |
| Which machine should I use? | Fleet ranking with shot-count planning |
| Is my calibration still good? | Validation, sanitization, and drift detection |
| Can ML beat classical decoding? | Neural syndrome decoder vs majority vote |

## Installation

```bash
git clone https://github.com/aabhimittal/Optimized-Reliability-Assessment-for-Coherent-Logic-Environments.git
cd Optimized-Reliability-Assessment-for-Coherent-Logic-Environments
pip install -e ".[dev]"
```

Requires Python 3.10+. Only dependencies: `numpy` and `scikit-learn`.

## Quickstart

```bash
# Build a training set, then train the fidelity predictor
oracle-q generate-dataset --samples 400 --out dataset.npz --seed 7
oracle-q train --dataset dataset.npz --out model.pkl --calibrate

# Assess a circuit, with the error budget broken out
oracle-q assess --qubits 4 --depth 12 --model model.pkl --simulate --attribute

# Find the most reliable qubit placement — and verify the gain by simulation
oracle-q layout --qubits 3 --depth 8 --device random --device-qubits 8 --simulate

# Rank a fleet and plan the shot budget
oracle-q fleet --qubits 3 --depth 8 --num-devices 5

# Calibration hygiene
oracle-q validate --device-file calibration.json --sanitize --out repaired.json
oracle-q drift --reference monday.json --current friday.json

# Neural vs majority-vote error decoding under non-uniform noise
oracle-q decoder-benchmark --distance 5 --error-prob 0.1 --nonuniform
```

## What each piece does

### Fidelity prediction with calibrated uncertainty

A point estimate is not enough to schedule real work. `ConformalFidelityPredictor`
returns an interval that covers the true fidelity with probability at least
`1 - alpha` — a distribution-free guarantee that holds even if the underlying
model is bad (it just returns wider intervals).

```python
from oracle_q import ConformalFidelityPredictor, DeviceProfile, generate_dataset, random_circuit

predictor = ConformalFidelityPredictor().fit(generate_dataset(500, seed=1))
interval = predictor.predict_interval(random_circuit(4, 12, seed=42),
                                      DeviceProfile.superconducting_like(4), alpha=0.1)
print(interval)                 # 0.8143 [0.7216, 0.9070] at 90% confidence
print(interval.meets(0.70))     # True  -- the whole interval clears the bar
print(interval.is_novel)        # False -- inside the training distribution
```

`meets()` tests the *lower bound*, not the point estimate, so it is a safe
go/no-go gate. `is_novel` flags inputs unlike anything in the training set,
where the coverage guarantee no longer says anything.

### Error budget attribution

```python
from oracle_q import attribute_errors
print(attribute_errors(circuit, device).report())
```

```
Error budget for QuantumCircuit(num_qubits=4, num_gates=37, depth=12) on 'ibm-like'
  estimated fidelity : 0.5680
  total error cost   : 0.5657 nats
  by channel:
    two-qubit gate errors          38.8%
    amplitude damping (T1)         22.9%
    readout assignment errors      18.7%
    pure dephasing (T2)            16.5%
    single-qubit gate errors        3.1%
  worst qubits:
    qubit 3                        24.0%
```

Attribution works in log space, where noise channel costs are additive — so
the shares are exactly well defined and sum to one. Linear infidelities do not
add, and splitting them produces numbers that look meaningful but aren't.

### Noise-aware layout optimization

The single highest-leverage decision in compilation, and it costs nothing but
software. On a device with a clean region and a dirty one:

```python
from oracle_q import optimize_layout, remap_circuit
result = optimize_layout(circuit, device)
print(result.report())
```

```
Layout search (exhaustive, 120 candidates evaluated)
  trivial   : Layout(mapping=(0, 1, 2), fidelity~0.0794, feasible)
  optimized : Layout(mapping=(3, 4, 5), fidelity~0.8960, feasible)
  gain      : +0.8167 fidelity (88.7% of the error removed)
```

Simulating both placements confirms it: **0.27 → 0.93** measured fidelity.
Search is exhaustive when the placement space is small (guaranteeing the
optimum) and simulated annealing beyond that. Coupling-map connectivity is
enforced — a circuit that needs routing raises rather than silently returning
an unrunnable layout.

### Fleet scheduling and drift

```python
from oracle_q import detect_drift, rank_devices, required_shots

for score in rank_devices(circuit, fleet):
    print(score)          # scored at each device's *best* layout

required_shots(0.93, 0.01)          # 2501 shots for +/-1% at 95%
required_shots(0.50, 0.01)          # 9604 -- noise costs shots, quadratically

print(detect_drift(monday, friday, probe_circuit=circuit).report())
```

```
Drift report for 'ibm-like': major
  probe circuit fidelity 0.8467 -> 0.8207 (-0.0260)
   readout @ qubit 1    0.015 -> 0.05 (+233.3%, worse)
        T1 @ qubit 1    100 -> 45 (-55.0%, worse)
```

### Calibration hygiene

Vendor calibration feeds are messy. `validate_device` catches `NaN` fits,
`T2 > 2*T1` violations, probabilities outside `[0, 1]`, dead qubits, and
malformed coupling maps; `sanitize_device` repairs what it can and reports
every change, because a repaired profile is a guess, not a measurement.

### Neural syndrome decoding

```python
from oracle_q import MajorityVoteDecoder, NeuralDecoder, RepetitionCode
from oracle_q.decoder import logical_error_rate

code = RepetitionCode(distance=5)
p = np.array([0.3, 0.3, 0.05, 0.05, 0.05])   # two unreliable qubits

print(logical_error_rate(MajorityVoteDecoder(code), code, p))    # 0.0162
print(logical_error_rate(NeuralDecoder(code).fit(error_probs=p), code, p))  # 0.0066
```

Majority voting is provably optimal for *uniform* noise. Real devices are not
uniform, and the Bayes-optimal decoder is then a *weighted* majority vote with
weights `log((1-p_i)/p_i)`. The MLP learns that weighting from data and roughly
halves the logical error rate.

## Architecture

```mermaid
flowchart LR
    subgraph Inputs
        RC[random_circuit] --> FE[extract_features]
        CAL[(calibration JSON)] --> VAL[validate / sanitize]
        VAL --> DP[DeviceProfile<br/>per-qubit T1/T2<br/>per-pair gate errors]
        DP --> FE
    end
    subgraph Ground truth
        RC --> SIM[NoisySimulator<br/>quantum trajectories]
        DP --> SIM
        SIM --> DS[(Dataset)]
        FE --> DS
    end
    subgraph Learning
        DS --> FP[FidelityPredictor]
        FP --> CP[ConformalFidelityPredictor<br/>+ NoveltyDetector]
    end
    subgraph Decisions
        CP --> ASSESS[interval + go/no-go]
        FE --> ATTR[error attribution]
        DP --> LAY[layout optimization]
        LAY --> FLEET[fleet ranking<br/>+ shot planning]
        DP --> DRIFT[drift detection]
    end
```

| Module | Purpose |
| --- | --- |
| `oracle_q.circuits` | Circuit IR, gate library, layering, random circuits |
| `oracle_q.device` | Heterogeneous calibration profiles + JSON I/O |
| `oracle_q.validation` | Calibration hygiene: validate and sanitize |
| `oracle_q.simulator` | Statevector + Monte Carlo trajectory noise |
| `oracle_q.features` | Log-space per-qubit noise budget and feature extraction |
| `oracle_q.attribution` | Per-channel / per-qubit error budget |
| `oracle_q.layout` | Noise-aware qubit placement |
| `oracle_q.dataset` | Labeled dataset generation |
| `oracle_q.models` | Gradient-boosted fidelity predictor + schema-versioned artifacts |
| `oracle_q.uncertainty` | Conformal intervals + novelty detection |
| `oracle_q.fleet` | Device ranking, shot planning, drift detection |
| `oracle_q.decoder` | Repetition code, neural & majority-vote decoders |
| `oracle_q.cli` | `oracle-q` command-line interface |

See [docs/design.md](docs/design.md) for the noise model, the log-space
formulation, and why each feature is there.

## Robustness

ORACLE is built to fail loudly rather than return a confident wrong number.
[`tests/test_edge_cases.py`](tests/test_edge_cases.py) pins the behaviour on
the conditions a deployed pipeline actually meets:

- **Numerical extremes** — 40,000-gate circuits whose fidelity underflows to
  exactly `0.0` stay finite, distinct and correctly ordered in log space;
  100% gate errors give a large finite cost instead of `-inf`; Monte Carlo
  fidelities are clamped to `[0, 1]`.
- **Degenerate hardware** — dead qubits, `T2 = 2*T1`, certain readout error,
  single-qubit devices, empty coupling maps.
- **Degenerate data** — gateless circuits, empty and single-sample datasets,
  constant labels, calibration sets too small for the requested confidence.
- **Operational mistakes** — circuits wider than the device, unroutable
  interaction graphs, feature-dimension mismatches, and model artifacts from a
  previous feature schema (which raise `StaleModelError` rather than silently
  mispredicting).

## Development

```bash
pip install -e ".[dev]"
pytest                          # 205 tests
ruff check src tests examples   # lint
python examples/quickstart.py   # end-to-end demo
```

## License

MIT — see [LICENSE](LICENSE).
