import numpy as np
import pytest

from mlds490_hw4.bo import run_bayesian_optimization
from mlds490_hw4.ga import GeneticAlgorithm, Individual, roulette_probabilities
from mlds490_hw4.model import DigitMLP


def test_roulette_is_uniform_when_fitness_is_tied():
    assert np.allclose(roulette_probabilities(np.ones(5)), np.full(5, 0.2))


def test_roulette_is_uniform_when_all_fitness_is_zero():
    assert np.allclose(roulette_probabilities(np.zeros(4)), np.full(4, 0.25))


def test_roulette_favors_larger_fitness():
    probabilities = roulette_probabilities(np.array([0.1, 0.2, 0.8]))
    assert probabilities[2] > probabilities[1] > probabilities[0]
    assert probabilities.sum() == pytest.approx(1.0)
    assert probabilities[2] == pytest.approx(0.8 / 1.1)


def test_roulette_rejects_negative_fitness():
    with pytest.raises(ValueError):
        roulette_probabilities(np.array([0.5, -0.1]))


def test_roulette_rejects_nonfinite_fitness():
    for invalid_value in (np.nan, np.inf):
        with pytest.raises(ValueError):
            roulette_probabilities(np.array([0.5, invalid_value]))


def test_one_point_crossover_respects_search_space():
    ga = GeneticAlgorithm(lambda batch, activation: 0.0, seed=1)
    first = Individual(16, "relu", identifier=1)
    second = Individual(1024, "tanh", identifier=2)
    for _ in range(100):
        child = ga.crossover(first, second)
        assert 16 <= child.batch_size <= 1024
        assert child.activation in {"relu", "sigmoid", "tanh"}


def test_model_rejects_unknown_activation():
    with pytest.raises(ValueError):
        DigitMLP("softplus")


def test_bayesian_result_decodes_categorical_parameter():
    def objective(batch_size, activation):
        return float(activation == "tanh") - abs(batch_size - 16) / 10_000

    best, evaluations = run_bayesian_optimization(
        objective, init_points=0, iterations=0, seed=1, verbose=0
    )
    assert len(evaluations) == 6
    assert best["activation"] == "tanh"
    assert best["batch_size"] == 16
