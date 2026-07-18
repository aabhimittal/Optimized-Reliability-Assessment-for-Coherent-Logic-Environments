# ORACLE design notes

## Problem statement

Given a quantum circuit and a calibration snapshot of a device, estimate the
fidelity `F = <psi_ideal| rho_noisy |psi_ideal>` the circuit would achieve —
without running it on hardware and without a full density-matrix simulation at
assessment time.

ORACLE treats this as supervised regression: simulate many (circuit, device)
pairs once to build a labeled dataset, then train a fast model that generalizes
to unseen pairs.

## Noise model

The trajectory simulator (`oracle_q.simulator`) draws stochastic pure-state
trajectories whose ensemble average reproduces the noisy density matrix:

- **Gate errors.** After every gate, each involved qubit suffers a
  depolarizing event with the device's per-gate error probability
  (`gate_error_1q` / `gate_error_2q`); a uniformly random Pauli X/Y/Z is
  applied when the event fires.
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
Monte Carlo estimate of the fidelity, with a standard error that shrinks as
`1/sqrt(N_traj)`.

## Features

`oracle_q.features` reduces a (circuit, device) pair to 16 numbers. The key
groups:

| Group | Features | Rationale |
| --- | --- | --- |
| Size | `num_qubits`, `depth`, `num_gates`, `num_1q_gates`, `num_2q_gates` | Raw exposure to noise |
| Structure | `entangling_density` | Two-qubit gates both dominate the error budget and spread errors |
| Error budget | `expected_gate_error_sum`, `analytic_gate_survival` | First-order accumulation of gate errors |
| Decoherence | `total_duration_us`, `duration_over_mean_t1`, `duration_over_mean_t2`, `analytic_decoherence_survival` | Time spent decohering relative to coherence times |
| Readout | `mean_readout_error`, `max_readout_error` | Measurement quality |
| Device | `gate_error_1q`, `gate_error_2q` | Raw calibration numbers |

Two features (`analytic_gate_survival`, `analytic_decoherence_survival`) are
themselves first-order physical models. This makes the ML problem a *residual*
learning task: the regressor only needs to learn where reality deviates from
the analytic product formula — e.g. state-dependent damping (a qubit near
|0> barely decays), error cancellation, and the interaction between
depolarizing and damping channels.

## The analytic baseline

`analytic_fidelity_estimate` multiplies the independent survival
probabilities:

```
F_est = (1 - e1)^n1 * (1 - e2)^n2 * exp(-n * T / T1_mean) * exp(-n * T * max(1/T2 - 1/(2 T1), 0))
```

It is deliberately naive — it is the estimate you could compute on a napkin,
and the yardstick the learned model must beat. On heterogeneous random
devices the boosted-tree model substantially outperforms it because the true
fidelity depends on *which* qubits are noisy and *where* in the circuit the
entangling gates sit.

## Neural syndrome decoding

The second half of ORACLE applies the same "learn what the analytic rule
misses" idea to quantum error correction, using the distance-`d` bit-flip
repetition code as a tractable testbed.

- The **syndrome** (`d-1` parity checks) determines the physical error
  pattern up to one of two cosets; decoding = choosing the more likely coset.
- **Majority voting** (minimum-weight decoding) is provably optimal when all
  qubits have the *same* flip probability.
- Real devices are **non-uniform**: some qubits are far noisier. The
  Bayes-optimal decoder is then a *weighted* majority vote with per-qubit
  weights `log((1 - p_i) / p_i)`. Interestingly, with a single anomalous
  qubit (below 50% flip probability) the weighted and unweighted decisions
  still coincide at distance 5 — the advantage only materialises once two or
  more qubits are unreliable, which is exactly the regime the benchmarks use.
  The `NeuralDecoder` (an MLP over syndromes, trained on sampled errors from
  the true noise profile) learns this weighting implicitly and achieves a
  lower logical error rate than majority voting — demonstrated in
  `tests/test_decoder.py` and the `oracle-q decoder-benchmark --nonuniform`
  command.

## Limitations & future work

- The trajectory simulator is exact but exponential in qubit count; datasets
  are generated at 2–6 qubits. Scaling labels to larger circuits would need
  tensor-network or Clifford+T sampling backends.
- Features are aggregate; a graph neural network over the circuit DAG could
  capture gate placement effects the current summary misses.
- The QEC demo uses the repetition code; extending the neural decoder to
  surface codes (via the same sample-syndromes-and-train loop) is the natural
  next step.
- Crosstalk and leakage are not modeled.
