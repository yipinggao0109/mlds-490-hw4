from __future__ import annotations

import warnings
from collections.abc import Callable

from bayes_opt import BayesianOptimization
from bayes_opt.parameter import CategoricalParameter, IntParameter

from .model import ACTIVATIONS


def run_bayesian_optimization(
    objective: Callable[[int, str], float],
    init_points: int = 9,
    iterations: int = 27,
    seed: int = 490,
    verbose: int = 2,
) -> tuple[dict, list[dict]]:
    evaluations: list[dict] = []

    def logged_objective(batch_size: int, activation: str) -> float:
        score = float(objective(int(batch_size), str(activation)))
        evaluations.append(
            {
                "iteration": len(evaluations) + 1,
                "batch_size": int(batch_size),
                "activation": str(activation),
                "target": score,
            }
        )
        return score

    bounds = {
        "batch_size": IntParameter("batch_size", (16, 1024)),
        "activation": CategoricalParameter("activation", ACTIVATIONS),
    }
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Non-float parameters are experimental")
        optimizer = BayesianOptimization(
            f=logged_objective,
            pbounds=bounds,
            random_state=seed,
            verbose=verbose,
            allow_duplicate_points=False,
        )
        # Register boundaries and every category before model-guided proposals.
        anchors = [
            (16, "relu"),
            (1024, "relu"),
            (16, "sigmoid"),
            (1024, "sigmoid"),
            (16, "tanh"),
            (1024, "tanh"),
        ]
        for batch_size, activation in anchors:
            optimizer.probe({"batch_size": batch_size, "activation": activation}, lazy=True)
        optimizer.maximize(init_points=init_points, n_iter=iterations)

    # The package stores categorical values as internal numeric encodings in
    # optimizer.max. The logged evaluations retain the user-facing category.
    best_evaluation = max(evaluations, key=lambda item: item["target"])
    best = {
        "target": float(best_evaluation["target"]),
        "batch_size": int(best_evaluation["batch_size"]),
        "activation": str(best_evaluation["activation"]),
    }
    return best, evaluations
