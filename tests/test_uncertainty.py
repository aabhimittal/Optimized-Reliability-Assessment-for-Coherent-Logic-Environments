import numpy as np
import pytest

from oracle_q.circuits import random_circuit
from oracle_q.dataset import Dataset
from oracle_q.device import DeviceProfile
from oracle_q.features import FEATURE_NAMES
from oracle_q.uncertainty import (
    ConformalFidelityPredictor,
    InsufficientCalibrationError,
    NoveltyDetector,
    PredictionInterval,
)


def synthetic_dataset(n: int, seed: int = 0, noise: float = 0.05) -> Dataset:
    """A fast stand-in for simulated data: real feature width, known signal.

    Conformal coverage is a property of the calibration procedure, not of the
    quantum simulator, so testing it on synthetic data lets us use a sample
    size large enough for the assertion to actually mean something.
    """
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(n, len(FEATURE_NAMES)))
    signal = 0.5 + 0.15 * features[:, 0] - 0.1 * features[:, 4]
    labels = np.clip(signal + rng.normal(scale=noise, size=n), 0.0, 1.0)
    return Dataset(features=features, labels=labels)


@pytest.fixture(scope="module")
def calibrated():
    return ConformalFidelityPredictor().fit(synthetic_dataset(600, seed=1), seed=0)


# -- prediction intervals -----------------------------------------------------


def test_interval_contains_the_point_estimate(calibrated):
    intervals = calibrated.predict_interval_features(synthetic_dataset(20, seed=9).features)
    for interval in intervals:
        assert interval.lower <= interval.point <= interval.upper
        assert 0.0 <= interval.lower <= interval.upper <= 1.0


def replicate_coverages(alpha, *, normalized=True, replicates=10):
    """Realized coverage over independent (calibration, test) draws.

    Both the training/calibration data and the test data are redrawn each
    replicate. Holding either fixed correlates the replicates and biases the
    average away from the quantity the conformal theorem actually bounds.
    """
    return [
        ConformalFidelityPredictor(normalized=normalized)
        .fit(synthetic_dataset(800, seed=1000 + seed), seed=seed)
        .coverage(synthetic_dataset(1200, seed=5000 + seed), alpha=alpha)
        .empirical_coverage
        for seed in range(replicates)
    ]


@pytest.mark.parametrize("alpha", [0.2, 0.1, 0.05])
def test_coverage_meets_the_guarantee_in_expectation(alpha):
    """Conformal coverage is guaranteed *in expectation over the draws*.

    A single calibration set of size n gives realized coverage with standard
    deviation ~sqrt(alpha(1-alpha)/n), so asserting on one draw tests luck as
    much as correctness. Averaging over independent draws tests the theorem.
    """
    coverages = replicate_coverages(alpha)
    assert np.mean(coverages) >= (1 - alpha) - 0.02, coverages


def test_normalized_coverage_is_more_stable_than_flat_coverage():
    """Adaptive widths should not only cover, they should cover more evenly."""
    normalized = replicate_coverages(0.1, normalized=True)
    flat = replicate_coverages(0.1, normalized=False)
    assert np.std(normalized) <= np.std(flat)
    assert min(normalized) >= min(flat) - 0.01


def test_coverage_report_fields(calibrated):
    report = calibrated.coverage(synthetic_dataset(200, seed=42), alpha=0.1)
    assert report.target_coverage == pytest.approx(0.9)
    assert report.num_samples == 200
    assert report.mean_width > 0
    assert "empirical" in str(report)


def test_intervals_widen_as_confidence_rises(calibrated):
    features = synthetic_dataset(50, seed=5).features
    widths = [
        np.mean([iv.width for iv in calibrated.predict_interval_features(features, alpha)])
        for alpha in (0.3, 0.1, 0.02)
    ]
    assert widths[0] < widths[1] < widths[2]


def test_normalized_intervals_are_adaptive():
    """Normalized conformal must not hand every sample the same width."""
    data = synthetic_dataset(600, seed=3)
    predictor = ConformalFidelityPredictor(normalized=True).fit(data, seed=0)
    widths = [iv.width for iv in predictor.predict_interval_features(data.features[:200], 0.1)]
    assert np.std(widths) > 0

    flat = ConformalFidelityPredictor(normalized=False).fit(data, seed=0)
    flat_widths = [iv.width for iv in flat.predict_interval_features(data.features[:200], 0.1)]
    # Unnormalized widths are constant apart from clipping at the [0, 1] edges.
    assert np.std(flat_widths) < np.std(widths)


def test_unnormalized_mode_also_covers():
    coverages = replicate_coverages(0.1, normalized=False)
    assert np.mean(coverages) >= 0.88, coverages


def test_difficulty_model_learns_from_out_of_fold_residuals():
    """In-sample residuals are near zero and would make the scale meaningless."""
    from oracle_q.models import FidelityPredictor
    from oracle_q.uncertainty import _out_of_fold_residuals

    data = synthetic_dataset(300, seed=8, noise=0.05)
    base = FidelityPredictor(n_estimators=200).fit_arrays(data.features, data.labels)

    in_sample = np.abs(data.labels - base.predict_features(data.features))
    out_of_fold = _out_of_fold_residuals(base, data.features, data.labels, seed=0)
    # Out-of-fold error must be materially larger than the fitted residual.
    assert out_of_fold.mean() > 2 * in_sample.mean()


def test_out_of_fold_residuals_fall_back_for_tiny_training_sets():
    from oracle_q.models import FidelityPredictor
    from oracle_q.uncertainty import _out_of_fold_residuals

    data = synthetic_dataset(6, seed=3)
    base = FidelityPredictor(n_estimators=10).fit_arrays(data.features, data.labels)
    residuals = _out_of_fold_residuals(base, data.features, data.labels, seed=0)
    assert residuals.shape == (6,)
    assert np.all(np.isfinite(residuals))


def test_alpha_too_small_for_the_calibration_set_is_rejected():
    predictor = ConformalFidelityPredictor().fit(synthetic_dataset(30, seed=4), seed=0)
    # ~9 calibration points cannot support a 99.9% interval.
    with pytest.raises(InsufficientCalibrationError, match="calibration samples"):
        predictor.predict_interval_features(synthetic_dataset(1, seed=5).features, alpha=0.001)


def test_invalid_alpha_is_rejected(calibrated):
    features = synthetic_dataset(1, seed=6).features
    for bad_alpha in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="alpha"):
            calibrated.predict_interval_features(features, alpha=bad_alpha)


def test_unfitted_predictor_raises():
    with pytest.raises(RuntimeError, match="not calibrated"):
        ConformalFidelityPredictor().predict_interval_features(np.zeros((1, len(FEATURE_NAMES))))


def test_invalid_calibration_fraction_is_rejected():
    for fraction in (0.0, 1.0, -0.2):
        with pytest.raises(ValueError, match="calibration_fraction"):
            ConformalFidelityPredictor().fit(synthetic_dataset(50), calibration_fraction=fraction)


def test_dataset_too_small_to_split_is_rejected():
    with pytest.raises(InsufficientCalibrationError, match="cannot be split"):
        ConformalFidelityPredictor().fit(synthetic_dataset(1), calibration_fraction=0.9)


def test_meets_threshold_is_conservative():
    interval = PredictionInterval(point=0.9, lower=0.85, upper=0.95, alpha=0.1)
    assert interval.meets(0.8)
    assert not interval.meets(0.9)  # the lower bound, not the point, decides
    assert interval.contains(0.86)
    assert not interval.contains(0.5)
    assert interval.width == pytest.approx(0.10)
    assert interval.confidence == pytest.approx(0.9)


def test_end_to_end_on_a_real_circuit(calibrated):
    circuit = random_circuit(4, 8, seed=3)
    device = DeviceProfile.superconducting_like(4)
    interval = calibrated.predict_interval(circuit, device, alpha=0.1)
    assert 0.0 <= interval.lower <= interval.upper <= 1.0
    assert calibrated.predict(circuit, device) == pytest.approx(interval.point)
    assert "confidence" in str(interval)


# -- novelty detection --------------------------------------------------------


def test_novelty_detector_flags_far_out_of_distribution_points():
    rng = np.random.default_rng(0)
    train = rng.normal(size=(500, 6))
    detector = NoveltyDetector(quantile=0.99).fit(train)

    assert detector.is_novel(train[:50]).mean() < 0.10  # mostly in-distribution
    assert detector.is_novel(np.full((1, 6), 50.0))[0]  # wildly outside


def test_novelty_scores_grow_with_distance():
    rng = np.random.default_rng(1)
    detector = NoveltyDetector().fit(rng.normal(size=(400, 4)))
    scores = detector.score(np.array([[0, 0, 0, 0], [3, 3, 3, 3], [20, 20, 20, 20]], dtype=float))
    assert scores[0] < scores[1] < scores[2]


def test_novelty_detector_survives_singular_covariance():
    """Constant and perfectly collinear columns must not blow up the inverse."""
    rng = np.random.default_rng(2)
    base = rng.normal(size=(200, 1))
    features = np.hstack([
        base,
        2 * base,  # perfectly collinear
        np.ones((200, 1)),  # constant
        rng.normal(size=(200, 1)),
    ])
    detector = NoveltyDetector().fit(features)
    scores = detector.score(features)
    assert np.all(np.isfinite(scores))
    assert detector.is_novel(np.array([[100.0, 200.0, 1.0, 0.0]]))[0]


def test_novelty_detector_needs_multiple_samples():
    with pytest.raises(ValueError, match="at least 2"):
        NoveltyDetector().fit(np.zeros((1, 3)))


def test_novelty_detector_rejects_bad_quantile():
    for q in (0.0, 1.0, 1.5):
        with pytest.raises(ValueError, match="quantile"):
            NoveltyDetector(quantile=q)


def test_unfitted_detector_raises():
    with pytest.raises(RuntimeError, match="not fitted"):
        NoveltyDetector().score(np.zeros((1, 3)))


def test_novel_inputs_are_flagged_on_intervals(calibrated):
    outlier = np.full((1, len(FEATURE_NAMES)), 100.0)
    assert calibrated.predict_interval_features(outlier, alpha=0.1)[0].is_novel
    normal = synthetic_dataset(1, seed=123).features
    assert not calibrated.predict_interval_features(normal, alpha=0.1)[0].is_novel
