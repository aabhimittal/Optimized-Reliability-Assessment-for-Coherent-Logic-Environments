"""Neural syndrome decoding for the bit-flip repetition code.

The distance-``d`` repetition code encodes one logical qubit into ``d``
physical qubits. Under independent bit-flip noise, the ``d - 1`` parity
checks (the syndrome) determine the physical error pattern up to two
candidates that differ by the logical operator (flipping every qubit).
Decoding means choosing which candidate actually occurred; choosing wrongly
leaves a logical error.

We label the two candidates by their first bit: the *coset class* of an
error ``e`` is ``e[0]``. A decoder maps syndromes to coset classes, and its
logical error rate is the probability of picking the wrong class.

Two decoders are provided:

* :class:`MajorityVoteDecoder` - picks the minimum-weight candidate. This is
  the optimal decoder for *uniform* i.i.d. noise.
* :class:`NeuralDecoder` - an MLP trained on sampled (syndrome, class) data.
  For uniform noise it learns to match majority voting; for *non-uniform*
  per-qubit noise (the realistic case) it can exceed it, because the most
  likely candidate then depends on which qubits are noisiest, not just on
  error weight.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.neural_network import MLPClassifier


@dataclass
class RepetitionCode:
    """Distance-``d`` bit-flip repetition code."""

    distance: int

    def __post_init__(self) -> None:
        if self.distance < 3 or self.distance % 2 == 0:
            raise ValueError("distance must be an odd integer >= 3")

    def sample_errors(
        self, num_samples: int, error_probs: np.ndarray | float, rng: np.random.Generator
    ) -> np.ndarray:
        """Sample bit-flip error patterns, shape (num_samples, distance)."""
        probs = np.broadcast_to(np.asarray(error_probs, dtype=float), (self.distance,))
        return (rng.random((num_samples, self.distance)) < probs).astype(np.int8)

    def syndrome(self, errors: np.ndarray) -> np.ndarray:
        """Parity checks between neighbouring qubits, shape (..., distance-1)."""
        errors = np.atleast_2d(errors)
        return np.bitwise_xor(errors[:, :-1], errors[:, 1:])

    def coset_class(self, errors: np.ndarray) -> np.ndarray:
        """Which of the two syndrome-consistent candidates occurred (= ``e[0]``).

        The two candidates differ by the logical operator, so misidentifying
        the class is exactly a logical error.
        """
        errors = np.atleast_2d(errors)
        return errors[:, 0].astype(np.int8)

    def coset_representatives(self, syndromes: np.ndarray) -> np.ndarray:
        """The class-0 error pattern (first bit 0) consistent with each syndrome."""
        syndromes = np.atleast_2d(syndromes)
        n = syndromes.shape[0]
        rep = np.zeros((n, self.distance), dtype=np.int8)
        # e[i+1] = e[i] xor s[i], with e[0] = 0.
        for i in range(self.distance - 1):
            rep[:, i + 1] = np.bitwise_xor(rep[:, i], syndromes[:, i])
        return rep


class MajorityVoteDecoder:
    """Classical baseline: pick the minimum-weight candidate.

    The class-0 candidate has weight ``w``; the class-1 candidate (its
    complement) has weight ``d - w``. With ``d`` odd there are no ties, so
    the decoder declares class 1 exactly when ``w > d / 2``.
    """

    def __init__(self, code: RepetitionCode):
        self.code = code

    def predict(self, syndromes: np.ndarray) -> np.ndarray:
        """Predicted coset class for each syndrome."""
        rep = self.code.coset_representatives(syndromes)
        weight = rep.sum(axis=1)
        return (weight > self.code.distance // 2).astype(np.int8)


class NeuralDecoder:
    """MLP decoder trained on sampled syndrome data."""

    def __init__(self, code: RepetitionCode, hidden_layer_sizes: tuple[int, ...] = (32, 32)):
        self.code = code
        self.model = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            max_iter=400,
            random_state=0,
        )
        self.is_fitted = False

    def fit(
        self,
        num_samples: int = 20000,
        error_probs: np.ndarray | float = 0.1,
        seed: int | None = 0,
    ) -> NeuralDecoder:
        """Train on sampled error patterns from the given noise profile."""
        rng = np.random.default_rng(seed)
        errors = self.code.sample_errors(num_samples, error_probs, rng)
        syndromes = self.code.syndrome(errors)
        labels = self.code.coset_class(errors)
        if len(np.unique(labels)) < 2:
            raise ValueError(
                "training data contains a single class; increase num_samples or error_probs"
            )
        self.model.fit(syndromes, labels)
        self.is_fitted = True
        return self

    def predict(self, syndromes: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("decoder is not fitted; call fit() first")
        return self.model.predict(np.atleast_2d(syndromes)).astype(np.int8)


def logical_error_rate(
    decoder: MajorityVoteDecoder | NeuralDecoder,
    code: RepetitionCode,
    error_probs: np.ndarray | float,
    num_trials: int = 50000,
    seed: int | None = 1,
) -> float:
    """Fraction of trials where the decoder picks the wrong coset class
    (equivalently: where its correction leaves a logical error)."""
    rng = np.random.default_rng(seed)
    errors = code.sample_errors(num_trials, error_probs, rng)
    syndromes = code.syndrome(errors)
    truth = code.coset_class(errors)
    predicted = decoder.predict(syndromes)
    return float(np.mean(predicted != truth))
