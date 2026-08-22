# ORACLE design notes

## Problem statement

Given a quantum circuit and a calibration snapshot of a device, estimate the
fidelity `F = <psi_ideal| rho_noisy |psi_ideal>` the circuit would achieve —
without running it on hardware and without a full density-matrix simulation at
assessment time — and turn that estimate into decisions: which qubits, which
machine, how many shots, and whether to trust the answer at all.

ORACLE treats prediction as supervised regression: simulate many
(circuit, device) pairs once to build a labeled dataset, then train a fast
model that generalizes to unseen pairs. Everything downstream — attribution,
layout, scheduling — is built on the same log-space physical cost model, so
the pieces stay mutually consistent.

## Noise model

The trajectory simulator (`oracle_q.simulator`) draws stochastic pure-state
trajectories whose ensemble average reproduces the noisy density matrix:

- **Gate errors.** After every gate, each involved qubit suffers a
  depolarizing event with that qubit's (or that coupled pair's) calibrated
  error probability; a uniformly random Pauli X/Y/Z is applied when it fires.
- **Decoherence.** The circuit is partitioned into layers; each layer takes
  `gate_time_2q` if it contains a two-qubit gate, else `gate_time_1q`. During
  every layer, every qubit experiences:
  - *amplitude damping* with `gamma = 1 - exp(-t / T1)`, implemented as a
    proper Kraus trajectory (jump/no-jump branches chosen with Born
    probabilities, then renormalized);
  - *pure dephasing* with rate `1/Tphi = 1/T2 - 1/(2*T1)` (clipped at zero),
    implemented as a stochastic Z flip with probability
    `(1 - exp(-t/Tphi)) / 2`.
- **Readout errors.** Sampled measurement outcomes have each bit flipped
  independently with the qubit's assignment error probability.

Averaging `|<psi_ideal|psi_traj>|^2` over trajectories gives an unbiased
Monte Carlo estimate of the fidelity, with standard error shrinking as
`1/sqrt(N_traj)`. The average is clamped to `[0, 1]`: it is a probability, and
finite-precision arithmetic over a long trajectory can otherwise land a hair
outside, which propagates into labels and breaks downstream invariants.

## Heterogeneity

Real devices are not uniform. `DeviceProfile` carries per-qubit coherence
times and readout errors, and optionally per-qubit single-qubit gate errors
and per-pair two-qubit gate errors, all accessed through `error_1q()` /
`error_2q()` with fallback to device-wide defaults. This matters more than it
might seem: the best two-qubit link on a chip is routinely an order of
magnitude cleaner than the worst, which is exactly the spread that makes
layout optimization worth doing.

## The log-space cost model

The physical core is `oracle_q.features.noise_budget`, which accumulates an
additive **cost in nats** for each channel and each qubit:

```
cost_gate      = sum over gates of  -log(1 - e_gate)
cost_amplitude = sum over qubits of  T / T1_q
cost_dephasing = sum over qubits of  T * (1/T2_q - 1/(2*T1_q))_+
cost_readout   = sum over qubits of  -log(1 - r_q)
F_estimate     = exp(-(cost_gate + cost_amplitude + cost_dephasing))
```

Two properties make this the right representation:

**It does not underflow.** A 40,000-gate circuit on a short-coherence device
has a fidelity far below the smallest representable double. In linear space
every such circuit is `0.0` — indistinguishable and unrankable. In log space
they stay finite, distinct, and correctly ordered. Every survival feature
therefore ships with a log-space twin, and `log_analytic_fidelity()` is the
supported way to compare deep circuits.

**Costs add, so shares are well defined.** Attribution divides each channel's
cost by the total. This is only meaningful because the costs are additive;
linear infidelities are not, and splitting them yields numbers that look
meaningful but aren't. Two-qubit gate costs are split evenly between the pair's
endpoints to give per-qubit shares.

Error probabilities are clamped to `1 - 1e-12` before the log, so a fully
depolarizing gate produces a large finite penalty rather than `-inf`.

## Features

`oracle_q.features` reduces a (circuit, device) pair to 24 numbers:

| Group | Features | Rationale |
| --- | --- | --- |
| Size | `num_qubits`, `depth`, `num_gates`, `num_1q_gates`, `num_2q_gates` | Raw exposure to noise |
| Structure | `entangling_density` | Two-qubit gates dominate the budget and spread errors |
| Gate budget | `expected_gate_error_sum`, `mean_gate_error_1q/2q`, `max_gate_error_2q`, `gate_error_2q_spread`, `analytic_gate_survival`, `log_gate_survival` | First-order accumulation plus hardware heterogeneity |
| Decoherence | `total_duration_us`, `duration_over_mean_t1`, `duration_over_min_t1`, `duration_over_mean_t2`, `analytic_decoherence_survival`, `log_decoherence_survival` | Time spent decohering, including the bottleneck qubit |
| Baseline | `analytic_fidelity`, `log_analytic_fidelity` | The physical model, handed to the regressor directly |
| Quality | `mean_readout_error`, `max_readout_error`, `mean_t2_over_t1` | Measurement and coherence quality |

Feeding the analytic estimate in as a feature makes this a **residual**
learning task: the regressor only has to learn where reality deviates from the
product formula — state-dependent damping (a qubit near `|0>` barely decays),
error cancellation, and the interaction between depolarizing and damping
channels. Trained models put ~55% of their importance on the two analytic
features, which is the model telling you the physics is doing most of the work.

`FEATURE_SCHEMA_VERSION` is bumped whenever the feature set changes, and saved
model artifacts record the schema they were trained on. Loading a stale
artifact raises `StaleModelError` instead of silently mispredicting — the
classic way to ship confident garbage.

## Calibrated uncertainty

`ConformalFidelityPredictor` uses **split conformal prediction**: fit on one
split, compute residuals on a disjoint calibration split, and take the
`ceil((n+1)(1-alpha))`-th smallest residual as the interval half-width. The
resulting interval covers the truth with probability at least `1 - alpha`
under exchangeability alone — no assumption that the model is correct.

Two refinements matter in practice:

- **Normalized (adaptive) intervals.** A single global width is pulled wide by
  the hardest circuits and is uselessly conservative for the easy ones. A
  second model predicts the residual magnitude, and intervals scale by it.
  Its targets are *out-of-fold* residuals: the base model's in-sample
  residuals are near zero everywhere and would teach it nothing. Measured over
  independent draws, normalized intervals hit the target coverage with
  visibly lower variance than flat ones.
- **Novelty detection.** Conformal coverage is *marginal* — it holds on
  average over the calibration distribution and says nothing about a circuit
  twice as wide as anything seen in training. A Mahalanobis detector in the
  whitened feature space flags those inputs so a pipeline can fall back to
  simulation. The covariance is ridge-regularized and pseudo-inverted because
  real feature sets contain constant and perfectly collinear columns (a
  survival value and its own log, for instance).

Note when validating: coverage is guaranteed *in expectation over the draws*.
A single calibration set of size `n` yields realized coverage with standard
deviation `~sqrt(alpha(1-alpha)/n)`, so a single-draw measurement tests luck
as much as correctness — and holding the test set fixed across replicates
correlates them. `tests/test_uncertainty.py` redraws both.

## Layout optimization

Placing an `n`-qubit circuit on an `N`-qubit device has `N!/(N-n)!` options
that differ enormously in reliability. `optimize_layout` scores each against
the log-space cost model — gate errors on the mapped qubits, decoherence on
the *used* physical qubits only (idle qubits stay in `|0>`, where neither
damping nor dephasing does anything), and optionally readout.

Search is exhaustive when the space is at most `max_exhaustive` placements,
which guarantees the optimum; beyond that it is simulated annealing with
restarts, moving by swapping two logical qubits or relocating one to an unused
physical qubit. Connectivity violations are charged a large finite penalty, so
the search prefers feasible layouts but can still traverse infeasible regions
on the way. If the best layout is still infeasible, the circuit's interaction
graph is not a subgraph of the coupling map and it needs routing — ORACLE
raises rather than returning something unrunnable.

## Neural syndrome decoding

The second half of ORACLE applies the same "learn what the analytic rule
misses" idea to error correction, using the distance-`d` bit-flip repetition
code as a tractable testbed.

- The **syndrome** (`d-1` parity checks) determines the physical error pattern
  up to two candidates differing by the logical operator; decoding is choosing
  between them, and choosing wrong is a logical error.
- **Majority voting** (minimum-weight decoding) is provably optimal when every
  qubit has the *same* flip probability.
- Real devices are **non-uniform**, and the Bayes-optimal decoder is then a
  *weighted* majority vote with weights `log((1-p_i)/p_i)`. Notably, with a
  single anomalous qubit (below 50% flip probability) the weighted and
  unweighted decisions still coincide at distance 5 — the advantage only
  appears once two or more qubits are unreliable, which is the regime the
  benchmarks use. The MLP learns the weighting implicitly and roughly halves
  the logical error rate.

## Limitations & future work

- The trajectory simulator is exact but exponential in qubit count; datasets
  are generated at 2–6 qubits. Scaling labels to larger circuits needs
  tensor-network or Clifford+T sampling backends.
- Features are aggregate; a graph neural network over the circuit DAG could
  capture gate placement effects the current summary misses.
- Layout selects a placement but does not *route* — no SWAP insertion.
- The QEC demo uses the repetition code; extending the neural decoder to
  surface codes via the same sample-syndromes-and-train loop is the natural
  next step.
- Crosstalk and leakage are not modeled.
- Conformal coverage assumes exchangeability, which calibration drift breaks
  by construction. `detect_drift` exists to tell you when that has happened,
  but re-calibration is manual.
