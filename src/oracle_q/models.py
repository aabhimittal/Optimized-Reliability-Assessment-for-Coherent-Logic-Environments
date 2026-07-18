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
from oracle_q.features import FEATURE_NAMES, extract_features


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
        """Train on ``dataset`` and return metrics on a held-out split."""
        x_train, x_test, y_train, y_test = train_test_split(
            dataset.features, dataset.labels, test_size=test_size, random_state=seed
        )
        self.model.fit(x_train, y_train)
        self.is_fitted = True
        pred = np.clip(self.model.predict(x_test), 0.0, 1.0)
        return EvalMetrics(
            mae=float(mean_absolute_error(y_test, pred)),
            r2=float(r2_score(y_test, pred)),
            num_test_samples=len(y_test),
        )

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
        self._require_fitted()
        with open(path, "wb") as fh:
            pickle.dump(self.model, fh)

    @classmethod
    def load(cls, path: str | Path) -> FidelityPredictor:
        predictor = cls()
        with open(path, "rb") as fh:
            predictor.model = pickle.load(fh)
        predictor.is_fitted = True
        return predictor
