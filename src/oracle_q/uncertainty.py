"""Calibrated uncertainty and out-of-distribution detection.

A point prediction is not enough to schedule real work on real hardware. The
question an operator actually asks is "will this circuit clear 0.8 fidelity?",
and answering it responsibly needs two things a bare regressor cannot give:

* **A calibrated interval.** :class:`ConformalFidelityPredictor` uses split
  conformal prediction, which guarantees that the returned interval covers the
  true fidelity with probability at least ``1 - alpha`` — under no assumption
  about the model being correct, only that the data are exchangeable. The
  guarantee holds for a badly fit model too; it just returns wider intervals.

* **A novelty flag.** Conformal coverage is *marginal*: it holds on average
  over the distribution the model was calibrated on. Hand it a circuit unlike
  anything it has seen — twice the qubits, a device an order of magnitude
  noisier — and the guarantee says nothing. :class:`NoveltyDetector` flags
  those inputs so a pipeline can fall back to simulation instead of trusting
  an extrapolation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold, cross_val_predict

from oracle_q.circuits import QuantumCircuit
from oracle_q.dataset import Dataset
from oracle_q.device import DeviceProfile
from oracle_q.features import extract_features
from oracle_q.models import FidelityPredictor


class InsufficientCalibrationError(ValueError):
    """Raised when the calibration set is too small for the requested confidence.

    Split conformal prediction at level ``alpha`` needs the
    ``ceil((n+1)(1-alpha))``-th smallest residual to exist, i.e. at least
    ``ceil(1/alpha) - 1`` calibration points. Below that, no finite interval
    carries the guarantee, and silently returning ``[0, 1]`` would disguise
    the fact that the model is saying nothing.
    """


@dataclass(frozen=True)
class PredictionInterval:
    """A calibrated fidelity interval."""

    point: float
    lower: float
    upper: float
    alpha: float
    is_novel: bool = False

    @property
    def width(self) -> float:
        return self.upper - self.lower

    @property
    def confidence(self) -> float:
        return 1.0 - self.alpha

    def contains(self, value: float) -> bool:
        return self.lower <= value <= self.upper

    def meets(self, threshold: float) -> bool:
        """Whether the whole interval clears ``threshold`` — a safe go/no-go test."""
        return self.lower >= threshold

    def __str__(self) -> str:
        flag = "  [OUT OF DISTRIBUTION]" if self.is_novel else ""
        return (
            f"{self.point:.4f} [{self.lower:.4f}, {self.upper:.4f}] "
            f"at {100 * self.confidence:.0f}% confidence{flag}"
        )


@dataclass
class CoverageReport:
    """Empirical coverage of a conformal predictor on held-out data."""

    alpha: float
    empirical_coverage: float
    mean_width: float
    num_samples: int

    @property
    def target_coverage(self) -> float:
        return 1.0 - self.alpha

    def __str__(self) -> str:
        return (
            f"target={100 * self.target_coverage:.0f}%  "
            f"empirical={100 * self.empirical_coverage:.1f}%  "
            f"mean width={self.mean_width:.4f}  (n={self.num_samples})"
        )


def _out_of_fold_residuals(
    base: FidelityPredictor, features: np.ndarray, labels: np.ndarray, seed: int
) -> np.ndarray:
    """Absolute residuals from out-of-fold predictions on the training split.

    Each point is predicted by a clone of the base model that never saw it,
    so the residuals reflect genuine generalization error rather than the
    near-zero in-sample error of a fitted ensemble.

    Falls back to in-sample residuals when there are too few points to fold,
    which only makes intervals less adaptive — never invalid.
    """
    n = len(labels)
    if n < 10:
        return np.abs(labels - base.predict_features(features))

    folds = min(5, n // 2)
    predictions = cross_val_predict(
        clone(base.model), features, labels, cv=KFold(folds, shuffle=True, random_state=seed)
    )
    return np.abs(labels - np.clip(predictions, 0.0, 1.0))


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The finite-sample conformal quantile of ``scores`` at level ``alpha``."""
    n = len(scores)
    rank = math.ceil((n + 1) * (1 - alpha))
    if rank > n:
        raise InsufficientCalibrationError(
            f"a {100 * (1 - alpha):.0f}% interval needs at least "
            f"{math.ceil(1 / alpha) - 1} calibration samples, but only {n} "
            f"are available; collect more data or use a larger alpha"
        )
    return float(np.sort(scores)[rank - 1])


class NoveltyDetector:
    """Mahalanobis-distance detector for out-of-distribution inputs.

    Distances are measured in the whitened feature space of the training set,
    so a feature that barely varied during training dominates the score as
    soon as it moves — which is exactly the behaviour you want from a
    "have I seen anything like this?" test.
    """

    def __init__(self, quantile: float = 0.99):
        if not 0 < quantile < 1:
            raise ValueError("quantile must be in (0, 1)")
        self.quantile = quantile
        self.mean: np.ndarray | None = None
        self.precision: np.ndarray | None = None
        self.threshold: float = float("inf")

    def fit(self, features: np.ndarray) -> NoveltyDetector:
        features = np.atleast_2d(np.asarray(features, dtype=float))
        if len(features) < 2:
            raise ValueError("novelty detection needs at least 2 training samples")
        self.mean = features.mean(axis=0)
        centered = features - self.mean
        covariance = np.cov(centered, rowvar=False)
        covariance = np.atleast_2d(covariance)
        # Real feature sets contain constant and collinear columns (a fixed
        # qubit count, a survival value and its own log). Ridge-regularize and
        # use the pseudo-inverse so a singular covariance is not fatal.
        ridge = 1e-8 * float(np.trace(covariance)) / covariance.shape[0]
        self.precision = np.linalg.pinv(covariance + ridge * np.eye(covariance.shape[0]))
        self.threshold = float(np.quantile(self.score(features), self.quantile))
        return self

    def score(self, features: np.ndarray) -> np.ndarray:
        """Mahalanobis distance of each row from the training distribution."""
        if self.mean is None or self.precision is None:
            raise RuntimeError("detector is not fitted; call fit() first")
        centered = np.atleast_2d(np.asarray(features, dtype=float)) - self.mean
        squared = np.einsum("ij,jk,ik->i", centered, self.precision, centered)
        return np.sqrt(np.maximum(squared, 0.0))

    def is_novel(self, features: np.ndarray) -> np.ndarray:
        """Boolean flag per row: is this input outside the training distribution?"""
        return self.score(features) > self.threshold


class ConformalFidelityPredictor:
    """Fidelity predictor with distribution-free prediction intervals.

    Wraps a :class:`~oracle_q.models.FidelityPredictor`. Training splits the
    data into a proper training set and a disjoint calibration set; residuals
    on the calibration set determine the interval width.

    With ``normalized=True`` (the default) a second model predicts the
    magnitude of the residual, and intervals are scaled by it. This keeps the
    coverage guarantee while making intervals *adaptive*: tight where the
    model is reliable, wide where it is not. A single global width would
    otherwise be pulled wide by the hardest circuits and be uselessly
    conservative for the easy ones.
    """

    def __init__(self, base: FidelityPredictor | None = None, *, normalized: bool = True):
        self.base = base if base is not None else FidelityPredictor()
        self.normalized = normalized
        self.difficulty = FidelityPredictor(n_estimators=150) if normalized else None
        self.detector = NoveltyDetector()
        self.calibration_scores: np.ndarray | None = None
        self.is_fitted = False

    # -- training -------------------------------------------------------------

    def fit(
        self, dataset: Dataset, *, calibration_fraction: float = 0.3, seed: int = 0
    ) -> ConformalFidelityPredictor:
        """Fit the base model and calibrate intervals on a disjoint split."""
        if not 0 < calibration_fraction < 1:
            raise ValueError("calibration_fraction must be in (0, 1)")
        n = len(dataset)
        n_cal = max(1, int(round(n * calibration_fraction)))
        if n - n_cal < 1:
            raise InsufficientCalibrationError(
                f"dataset of {n} samples cannot be split into non-empty training "
                f"and calibration sets at calibration_fraction={calibration_fraction}"
            )

        rng = np.random.default_rng(seed)
        order = rng.permutation(n)
        cal_idx, train_idx = order[:n_cal], order[n_cal:]

        self.base.fit_arrays(dataset.features[train_idx], dataset.labels[train_idx])

        residuals = np.abs(
            dataset.labels[cal_idx] - self.base.predict_features(dataset.features[cal_idx])
        )
        if self.normalized:
            # The difficulty model must be fit on the training split only, so
            # that the score function is fixed before the calibration data is
            # seen and the coverage guarantee survives. Its targets are
            # *out-of-fold* residuals: the base model's in-sample residuals are
            # near zero everywhere and would teach it nothing about where
            # predictions are actually hard.
            self.difficulty.fit_arrays(
                dataset.features[train_idx],
                _out_of_fold_residuals(
                    self.base, dataset.features[train_idx], dataset.labels[train_idx], seed
                ),
            )
            self.calibration_scores = residuals / self._scale(dataset.features[cal_idx])
        else:
            self.calibration_scores = residuals

        self.detector.fit(dataset.features)
        self.is_fitted = True
        return self

    def _scale(self, features: np.ndarray) -> np.ndarray:
        """Per-sample interval scale; ``1`` in unnormalized mode."""
        if not self.normalized:
            return np.ones(len(np.atleast_2d(features)))
        # The floor keeps the scale strictly positive so the score is finite
        # even where the difficulty model predicts a zero residual.
        return self.difficulty.predict_features(features) + 1e-3

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("predictor is not calibrated; call fit() first")

    # -- prediction -----------------------------------------------------------

    def predict(self, circuit: QuantumCircuit, device: DeviceProfile) -> float:
        self._require_fitted()
        return self.base.predict(circuit, device)

    def predict_interval(
        self, circuit: QuantumCircuit, device: DeviceProfile, alpha: float = 0.1
    ) -> PredictionInterval:
        """Interval covering the true fidelity with probability >= ``1 - alpha``."""
        features = extract_features(circuit, device).reshape(1, -1)
        return self.predict_interval_features(features, alpha)[0]

    def predict_interval_features(
        self, features: np.ndarray, alpha: float = 0.1
    ) -> list[PredictionInterval]:
        """Batch version of :meth:`predict_interval` over raw feature vectors."""
        self._require_fitted()
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        features = np.atleast_2d(features)
        quantile = _conformal_quantile(self.calibration_scores, alpha)

        points = self.base.predict_features(features)
        half_widths = quantile * self._scale(features)
        novel = self.detector.is_novel(features)

        return [
            PredictionInterval(
                point=float(point),
                # Fidelity is physically confined to [0, 1]; clipping can only
                # shrink the interval toward the truth, so coverage is retained.
                lower=float(np.clip(point - half, 0.0, 1.0)),
                upper=float(np.clip(point + half, 0.0, 1.0)),
                alpha=alpha,
                is_novel=bool(flag),
            )
            for point, half, flag in zip(points, half_widths, novel, strict=True)
        ]

    # -- validation -----------------------------------------------------------

    def coverage(self, dataset: Dataset, alpha: float = 0.1) -> CoverageReport:
        """Measure empirical coverage on held-out data.

        Run this on data the predictor never saw. Coverage meaningfully below
        ``1 - alpha`` means the exchangeability assumption is broken — usually
        distribution drift between calibration and deployment.
        """
        intervals = self.predict_interval_features(dataset.features, alpha)
        covered = [iv.contains(y) for iv, y in zip(intervals, dataset.labels, strict=True)]
        return CoverageReport(
            alpha=alpha,
            empirical_coverage=float(np.mean(covered)),
            mean_width=float(np.mean([iv.width for iv in intervals])),
            num_samples=len(dataset),
        )
