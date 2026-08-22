"""Machine-learned fidelity prediction."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from oracle_q.circuits import QuantumCircuit
from oracle_q.dataset import Dataset
from oracle_q.device import DeviceProfile
from oracle_q.features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, extract_features


class StaleModelError(RuntimeError):
    """Raised when a saved model was trained against a different feature schema.

    Silently feeding today's features to a model trained on a different set is
    the classic way to ship confident garbage, so loading such an artifact
    fails loudly instead.
    """


@dataclass
class EvalMetrics:
    mae: float
    r2: float
    num_test_samples: int

    def __str__(self) -> str:
        return (
            f"MAE={self.mae:.4f}  R^2={self.r2:.4f}  "
            f"(on {self.num_test_samples} held-out samples)"
        )


class FidelityPredictor:
    """Gradient-boosted regressor mapping circuit+device features to fidelity."""

    def __init__(self, **model_kwargs):
        defaults = dict(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.9,
            random_state=0,
        )
        defaults.update(model_kwargs)
        self.model = GradientBoostingRegressor(**defaults)
        self.is_fitted = False

    def fit(
        self, dataset: Dataset, *, test_size: float = 0.2, seed: int = 0
    ) -> EvalMetrics:
        """Train on ``dataset`` and return metrics on a held-out split.

        Datasets too small to split (fewer than 5 samples) are trained on in
        full; the returned metrics then describe the training data and should
        not be read as generalization estimates.
        """
        if len(dataset) < 5:
            self.fit_arrays(dataset.features, dataset.labels)
            pred = self.predict_features(dataset.features)
            return EvalMetrics(
                mae=float(mean_absolute_error(dataset.labels, pred)),
                r2=float(r2_score(dataset.labels, pred)) if len(dataset) > 1 else float("nan"),
                num_test_samples=0,
            )

        x_train, x_test, y_train, y_test = train_test_split(
            dataset.features, dataset.labels, test_size=test_size, random_state=seed
        )
        self.fit_arrays(x_train, y_train)
        pred = self.predict_features(x_test)
        return EvalMetrics(
            mae=float(mean_absolute_error(y_test, pred)),
            r2=float(r2_score(y_test, pred)),
            num_test_samples=len(y_test),
        )

    def fit_arrays(self, features: np.ndarray, labels: np.ndarray) -> FidelityPredictor:
        """Train directly on feature/label arrays (used by conformal wrapping)."""
        features = np.atleast_2d(features)
        labels = np.asarray(labels)
        if len(labels) == 0:
            raise ValueError("cannot train on an empty dataset")
        if features.shape[1] != len(FEATURE_NAMES):
            raise ValueError(
                f"expected {len(FEATURE_NAMES)} features, got {features.shape[1]}"
            )
        # Stochastic gradient boosting draws ``subsample * n`` rows per stage.
        # On a handful of samples that rounds down to an empty bag, which
        # fails deep inside sklearn; fall back to using every row.
        subsample = self.model.get_params().get("subsample", 1.0)
        if subsample < 1.0 and len(labels) * subsample < 2:
            self.model.set_params(subsample=1.0)
        self.model.fit(features, labels)
        self.is_fitted = True
        return self

    def predict(self, circuit: QuantumCircuit, device: DeviceProfile) -> float:
        """Predicted fidelity for running ``circuit`` on ``device``, in [0, 1]."""
        self._require_fitted()
        features = extract_features(circuit, device).reshape(1, -1)
        return float(np.clip(self.model.predict(features)[0], 0.0, 1.0))

    def predict_features(self, features: np.ndarray) -> np.ndarray:
        """Predict fidelities for a batch of pre-extracted feature vectors."""
        self._require_fitted()
        return np.clip(self.model.predict(np.atleast_2d(features)), 0.0, 1.0)

    def feature_importances(self) -> dict[str, float]:
        """Feature name -> importance, sorted descending."""
        self._require_fitted()
        pairs = zip(FEATURE_NAMES, self.model.feature_importances_, strict=True)
        return dict(sorted(pairs, key=lambda kv: kv[1], reverse=True))

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("predictor is not fitted; call fit() or load() first")

    # -- persistence ----------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Persist the model together with the feature schema it was trained on."""
        self._require_fitted()
        artifact = {
            "model": self.model,
            "feature_names": tuple(FEATURE_NAMES),
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
        }
        with open(path, "wb") as fh:
            pickle.dump(artifact, fh)

    @classmethod
    def load(cls, path: str | Path) -> FidelityPredictor:
        """Load a model, rejecting artifacts trained on a different feature set."""
        with open(path, "rb") as fh:
            artifact = pickle.load(fh)

        if not isinstance(artifact, dict) or "model" not in artifact:
            raise StaleModelError(
                f"{path} is not an ORACLE model artifact (or predates feature "
                f"schema versioning); retrain with the current version"
            )
        saved_names = tuple(artifact.get("feature_names", ()))
        if saved_names != tuple(FEATURE_NAMES):
            saved_version = artifact.get("feature_schema_version", "unknown")
            missing = sorted(set(FEATURE_NAMES) - set(saved_names))
            removed = sorted(set(saved_names) - set(FEATURE_NAMES))
            raise StaleModelError(
                f"{path} was trained on feature schema v{saved_version} "
                f"({len(saved_names)} features) but this version of ORACLE uses "
                f"v{FEATURE_SCHEMA_VERSION} ({len(FEATURE_NAMES)} features). "
                f"Added: {missing or 'none'}. Removed: {removed or 'none'}. "
                "Regenerate the dataset and retrain."
            )

        predictor = cls()
        predictor.model = artifact["model"]
        predictor.is_fitted = True
        return predictor
