import numpy as np
import pytest

from oracle_q.decoder import (
    MajorityVoteDecoder,
    NeuralDecoder,
    RepetitionCode,
    logical_error_rate,
)


def test_code_validation():
    with pytest.raises(ValueError):
        RepetitionCode(2)
    with pytest.raises(ValueError):
        RepetitionCode(4)
    RepetitionCode(3)  # ok


def test_syndrome_and_coset_class():
    code = RepetitionCode(3)
    errors = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 1], [1, 1, 1]], dtype=np.int8)
    syndromes = code.syndrome(errors)
    np.testing.assert_array_equal(syndromes, [[0, 0], [1, 0], [1, 0], [0, 0]])
    np.testing.assert_array_equal(code.coset_class(errors), [0, 1, 0, 1])


def test_coset_representatives_are_consistent():
    code = RepetitionCode(5)
    rng = np.random.default_rng(0)
    errors = code.sample_errors(500, 0.3, rng)
    syndromes = code.syndrome(errors)
    rep = code.coset_representatives(syndromes)
    # Representatives must reproduce the syndrome and have first bit 0.
    np.testing.assert_array_equal(code.syndrome(rep), syndromes)
    assert not rep[:, 0].any()


def test_majority_vote_suppresses_uniform_noise():
    code = RepetitionCode(5)
    decoder = MajorityVoteDecoder(code)
    # Physical error rate 0.05 -> logical rate ~ C(5,3) p^3 ~ 1e-3.
    ler = logical_error_rate(decoder, code, 0.05, num_trials=100000, seed=0)
    assert ler < 0.01


def test_majority_vote_corrects_all_light_errors():
    code = RepetitionCode(5)
    decoder = MajorityVoteDecoder(code)
    rng = np.random.default_rng(3)
    errors = code.sample_errors(2000, 0.1, rng)
    # Min-weight decoding is guaranteed correct whenever the actual error
    # has weight < d/2 (it is then the lighter of the two candidates).
    light = errors.sum(axis=1) <= code.distance // 2
    syndromes = code.syndrome(errors[light])
    predicted = decoder.predict(syndromes)
    truth = code.coset_class(errors[light])
    np.testing.assert_array_equal(predicted, truth)


def test_neural_decoder_matches_majority_on_uniform_noise():
    code = RepetitionCode(5)
    p = 0.1
    neural = NeuralDecoder(code).fit(num_samples=15000, error_probs=p, seed=0)
    majority = MajorityVoteDecoder(code)
    ler_neural = logical_error_rate(neural, code, p, num_trials=30000, seed=1)
    ler_majority = logical_error_rate(majority, code, p, num_trials=30000, seed=1)
    # Majority voting is optimal here; neural should be at least close.
    assert ler_neural <= ler_majority + 0.01


def test_neural_decoder_beats_majority_on_nonuniform_noise():
    code = RepetitionCode(5)
    # Two noisy qubits: the Bayes-optimal decision is a *weighted* majority
    # (weights log(p/(1-p))), which here disagrees with plain majority voting
    # on some syndromes. The neural decoder learns the weighting from data.
    error_probs = np.array([0.30, 0.30, 0.05, 0.05, 0.05])
    neural = NeuralDecoder(code).fit(num_samples=40000, error_probs=error_probs, seed=0)
    majority = MajorityVoteDecoder(code)
    ler_neural = logical_error_rate(neural, code, error_probs, num_trials=40000, seed=2)
    ler_majority = logical_error_rate(majority, code, error_probs, num_trials=40000, seed=2)
    assert ler_neural < ler_majority


def test_unfitted_neural_decoder_raises():
    code = RepetitionCode(3)
    with pytest.raises(RuntimeError):
        NeuralDecoder(code).predict(np.array([[0, 0]]))
