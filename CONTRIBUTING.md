# Contributing to ORACLE

Thanks for your interest in improving ORACLE!

## Setup

```bash
git clone https://github.com/aabhimittal/Optimized-Reliability-Assessment-for-Coherent-Logic-Environments.git
cd Optimized-Reliability-Assessment-for-Coherent-Logic-Environments
pip install -e ".[dev]"
```

## Workflow

1. Create a feature branch from `main`.
2. Make your changes, keeping the style of the surrounding code.
3. Run the checks locally:
   ```bash
   ruff check src tests
   pytest
   ```
4. Open a pull request. CI runs the same checks on Python 3.10–3.12.

## Guidelines

- Every new public function or class needs a docstring and test coverage.
- Simulation code must stay deterministic under a fixed seed — thread a
  `numpy.random.Generator` through rather than using global randomness.
- Keep the dependency footprint minimal (`numpy` + `scikit-learn`); discuss
  in an issue before adding anything heavier.

## Ideas that would make great contributions

- Surface-code support for the neural decoder.
- A graph-neural-network fidelity model over the circuit DAG.
- Importing real device calibration data (e.g. from IBM Quantum backends).
- Tensor-network simulation backend for larger circuits.
