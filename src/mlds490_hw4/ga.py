from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

from .model import ACTIVATIONS


@dataclass
class Individual:
    batch_size: int
    activation: str
    age: int = 0
    fitness: float | None = None
    identifier: int = -1
    parent_a: int = -1
    parent_b: int = -1


def roulette_probabilities(fitness: np.ndarray) -> np.ndarray:
    values = np.asarray(fitness, dtype=float)
    if np.any(~np.isfinite(values)):
        raise ValueError("Roulette fitness values must be finite")
    if np.any(values < 0):
        raise ValueError("Roulette fitness values must be nonnegative")
    total = values.sum()
    if total <= 0:
        return np.full(len(values), 1.0 / len(values))
    return values / total


class GeneticAlgorithm:
    def __init__(
        self,
        objective: Callable[[int, str], float],
        population_size: int = 16,
        offspring_per_generation: int = 8,
        mutation_rate: float = 0.20,
        seed: int = 490,
    ) -> None:
        if population_size < 4 or offspring_per_generation < 2:
            raise ValueError("Population and offspring counts are too small")
        self.objective = objective
        self.population_size = population_size
        self.offspring_per_generation = offspring_per_generation
        self.mutation_rate = mutation_rate
        self.rng = np.random.default_rng(seed)
        self.next_identifier = 0

    def _new_individual(
        self, batch_size: int, activation: str, parent_a: int = -1, parent_b: int = -1
    ) -> Individual:
        individual = Individual(
            batch_size=int(np.clip(batch_size, 16, 1024)),
            activation=activation,
            identifier=self.next_identifier,
            parent_a=parent_a,
            parent_b=parent_b,
        )
        self.next_identifier += 1
        return individual

    def initialize(self) -> list[Individual]:
        anchors = [
            (16, "relu"),
            (1024, "relu"),
            (16, "sigmoid"),
            (1024, "sigmoid"),
            (16, "tanh"),
            (1024, "tanh"),
        ]
        population = [self._new_individual(*item) for item in anchors[: self.population_size]]
        while len(population) < self.population_size:
            population.append(
                self._new_individual(
                    int(self.rng.integers(16, 1025)), str(self.rng.choice(ACTIVATIONS))
                )
            )
        return population

    def evaluate(self, population: list[Individual]) -> None:
        for individual in population:
            if individual.fitness is None:
                individual.fitness = float(
                    self.objective(individual.batch_size, individual.activation)
                )

    def select_parent(self, population: list[Individual]) -> Individual:
        probabilities = roulette_probabilities(
            np.array([individual.fitness for individual in population], dtype=float)
        )
        return population[int(self.rng.choice(len(population), p=probabilities))]

    def crossover(self, parent_a: Individual, parent_b: Individual) -> Individual:
        # A two-gene chromosome has one possible crossover point.
        if self.rng.random() < 0.5:
            batch_size, activation = parent_a.batch_size, parent_b.activation
        else:
            batch_size, activation = parent_b.batch_size, parent_a.activation
        if self.rng.random() < self.mutation_rate:
            batch_size = int(self.rng.integers(16, 1025))
        if self.rng.random() < self.mutation_rate:
            activation = str(self.rng.choice(ACTIVATIONS))
        return self._new_individual(
            batch_size, activation, parent_a.identifier, parent_b.identifier
        )

    def run(self, generations: int = 12) -> tuple[list[Individual], list[dict], list[dict]]:
        population = self.initialize()
        history: list[dict] = []
        population_log: list[dict] = []
        for generation in range(generations + 1):
            self.evaluate(population)
            fitness = np.array([individual.fitness for individual in population], dtype=float)
            best = population[int(np.argmax(fitness))]
            history.append(
                {
                    "generation": generation,
                    "mean_fitness": float(fitness.mean()),
                    "max_fitness": float(fitness.max()),
                    "fitness_std": float(fitness.std()),
                    "unique_configurations": len(
                        {(item.batch_size, item.activation) for item in population}
                    ),
                    "mean_age": float(np.mean([item.age for item in population])),
                    "best_batch_size": best.batch_size,
                    "best_activation": best.activation,
                }
            )
            for item in population:
                record = asdict(item)
                record["generation"] = generation
                population_log.append(record)
            if generation == generations:
                break

            for item in population:
                item.age += 1
            offspring: list[Individual] = []
            for _ in range(self.offspring_per_generation):
                parent_a = self.select_parent(population)
                parent_b = self.select_parent(population)
                offspring.append(self.crossover(parent_a, parent_b))
            self.evaluate(offspring)

            # Age-based survivor selection keeps the youngest candidates. Fitness
            # resolves ties so selection remains deterministic and useful.
            candidates = population + offspring
            candidates.sort(key=lambda item: (item.age, -float(item.fitness)))
            population = candidates[: self.population_size]
        return population, history, population_log
