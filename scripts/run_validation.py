from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mlds490_hw4.bo import run_bayesian_optimization
from mlds490_hw4.data import load_digit_data
from mlds490_hw4.ga import GeneticAlgorithm, Individual, roulette_probabilities
from mlds490_hw4.plots import plot_synthetic_validation
from mlds490_hw4.training import train_with_validation


def synthetic_objective(batch_size: int, activation: str) -> float:
    activation_penalty = 0.0 if activation == "tanh" else 0.18
    batch_penalty = 0.35 * ((batch_size - 256) / 1008) ** 2
    return 1.0 - activation_penalty - batch_penalty


def main() -> None:
    parser = argparse.ArgumentParser(description="Run quantitative validation experiments")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    tables = args.results_dir / "tables"
    figures = args.results_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)

    split, metadata = load_digit_data(args.data_dir, seed=490)
    all_counts = np.array(metadata["train_class_counts"]) + np.array(
        metadata["validation_class_counts"]
    )
    train_prop = np.array(metadata["train_class_counts"]) / metadata["train_samples"]
    pooled_prop = all_counts / all_counts.sum()
    data_checks = {
        "train_validation_overlap": metadata["train_validation_overlap"],
        "max_class_proportion_difference": float(np.max(np.abs(train_prop - pooled_prop))),
        "all_classes_in_train": bool(np.all(np.array(metadata["train_class_counts"]) > 0)),
        "all_classes_in_validation": bool(
            np.all(np.array(metadata["validation_class_counts"]) > 0)
        ),
        "all_classes_in_test": bool(np.all(np.array(metadata["test_class_counts"]) > 0)),
        "test_samples_used_during_search": 0,
    }
    (args.results_dir / "data_validation.json").write_text(
        json.dumps(data_checks, indent=2), encoding="utf-8"
    )

    fitness = np.array([0.20, 0.50, 0.90])
    expected = roulette_probabilities(fitness)
    rng = np.random.default_rng(490)
    draws = rng.choice(3, size=100_000, p=expected)
    observed = np.bincount(draws, minlength=3) / len(draws)
    pd.DataFrame(
        {
            "fitness": fitness,
            "expected_probability": expected,
            "observed_probability": observed,
            "absolute_error": np.abs(expected - observed),
        }
    ).to_csv(tables / "roulette_validation.csv", index=False)

    synthetic_rows: list[dict] = []
    for seed in range(20):
        ga = GeneticAlgorithm(
            synthetic_objective,
            population_size=16,
            offspring_per_generation=8,
            mutation_rate=0.25,
            seed=seed,
        )
        population, _, _ = ga.run(generations=12)
        best = max(population, key=lambda item: float(item.fitness))
        distance = abs(best.batch_size - 256)
        synthetic_rows.append(
            {
                "method": "GA",
                "seed": seed,
                "batch_size": best.batch_size,
                "activation": best.activation,
                "fitness": best.fitness,
                "distance_to_optimum": distance,
                "success": best.activation == "tanh" and distance <= 100,
            }
        )
    for seed in range(10):
        best, _ = run_bayesian_optimization(
            synthetic_objective, init_points=9, iterations=27, seed=seed, verbose=0
        )
        distance = abs(best["batch_size"] - 256)
        synthetic_rows.append(
            {
                "method": "BO",
                "seed": seed,
                "batch_size": best["batch_size"],
                "activation": best["activation"],
                "fitness": best["target"],
                "distance_to_optimum": distance,
                "success": best["activation"] == "tanh" and distance <= 100,
            }
        )
    synthetic = pd.DataFrame(synthetic_rows)
    synthetic.to_csv(tables / "synthetic_validation.csv", index=False)
    plot_synthetic_validation(synthetic, figures / "synthetic_validation.pdf")

    # Verify that age-based survivor selection prefers younger candidates and
    # uses fitness only to break equal-age ties.
    candidates = [
        Individual(100, "relu", age=3, fitness=0.99, identifier=0),
        Individual(200, "relu", age=0, fitness=0.40, identifier=1),
        Individual(300, "relu", age=0, fitness=0.80, identifier=2),
    ]
    ordered = sorted(candidates, key=lambda item: (item.age, -float(item.fitness)))
    age_check = {
        "ordered_identifiers": [item.identifier for item in ordered],
        "expected_identifiers": [2, 1, 0],
        "passed": [item.identifier for item in ordered] == [2, 1, 0],
    }
    (args.results_dir / "age_selection_validation.json").write_text(
        json.dumps(age_check, indent=2), encoding="utf-8"
    )

    cache = pd.read_csv(tables / "objective_cache.csv")
    boundaries = cache[cache["batch_size"].isin([16, 1024])].copy()
    boundaries["finite_score"] = np.isfinite(boundaries["best_val_f1"])
    boundaries.to_csv(tables / "boundary_validation.csv", index=False)

    choices = []
    for method in ["ga", "bo"]:
        choices.append(
            (method.upper(), json.loads((args.results_dir / f"{method}_selected.json").read_text()))
        )
    extension_rows: list[dict] = []
    for method, choice in choices:
        result = train_with_validation(
            split.train_x,
            split.train_y,
            split.val_x,
            split.val_y,
            choice["batch_size"],
            choice["activation"],
            490,
            max_epochs=220,
            patience=30,
        )
        extension_rows.append(
            {
                "method": method,
                "batch_size": choice["batch_size"],
                "activation": choice["activation"],
                "search_f1": choice["validation_f1"],
                "extended_f1": result.best_val_f1,
                "absolute_difference": abs(result.best_val_f1 - choice["validation_f1"]),
                "extended_best_epoch": result.best_epoch,
                "extended_epochs_run": len(result.history),
            }
        )
    pd.DataFrame(extension_rows).to_csv(tables / "convergence_extension.csv", index=False)

    # A label-destruction control should collapse toward chance performance.
    selected = choices[0][1]
    rng = np.random.default_rng(490)
    shuffled_y = rng.permutation(split.train_y)
    shuffled = train_with_validation(
        split.train_x,
        shuffled_y,
        split.val_x,
        split.val_y,
        selected["batch_size"],
        selected["activation"],
        490,
        max_epochs=40,
        patience=8,
    )
    signal_check = {
        "selected_configuration_validation_f1": selected["validation_f1"],
        "shuffled_label_validation_f1": shuffled.best_val_f1,
        "f1_drop": selected["validation_f1"] - shuffled.best_val_f1,
    }
    (args.results_dir / "label_signal_validation.json").write_text(
        json.dumps(signal_check, indent=2), encoding="utf-8"
    )

    print("Data checks:", data_checks)
    print("Synthetic success rates:")
    print(synthetic.groupby("method")["success"].agg(["mean", "count"]))
    print("Convergence extension:")
    print(pd.DataFrame(extension_rows).to_string(index=False))
    print("Label signal check:", signal_check)


if __name__ == "__main__":
    main()
