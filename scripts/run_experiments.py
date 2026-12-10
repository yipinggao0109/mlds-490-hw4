from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mlds490_hw4.bo import run_bayesian_optimization
from mlds490_hw4.data import load_digit_data
from mlds490_hw4.ga import GeneticAlgorithm
from mlds490_hw4.plots import (
    plot_bo_progress,
    plot_bo_search_map,
    plot_ga_population,
    plot_ga_progress,
    plot_seed_stability,
    plot_training_curves,
)
from mlds490_hw4.training import train_full_and_test, train_with_validation


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Assignment 4 search experiments")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=490)
    args = parser.parse_args()

    output = args.output_dir
    tables = output / "tables"
    figures = output / "figures"
    checkpoints = output / "checkpoints"
    for directory in (tables, figures, checkpoints):
        directory.mkdir(parents=True, exist_ok=True)

    split, metadata = load_digit_data(args.data_dir, args.seed)
    metadata["torch_version"] = torch.__version__
    metadata["device"] = "mps" if torch.backends.mps.is_available() else "cpu"
    write_json(output / "data_summary.json", metadata)

    cache_path = tables / "objective_cache.csv"
    cache: dict[tuple[int, str], dict] = {}
    if cache_path.exists():
        for record in pd.read_csv(cache_path).to_dict("records"):
            key = (int(record["batch_size"]), str(record["activation"]))
            cache[key] = record

    def objective(batch_size: int, activation: str) -> float:
        key = (int(batch_size), str(activation))
        if key not in cache:
            started = time.perf_counter()
            result = train_with_validation(
                split.train_x,
                split.train_y,
                split.val_x,
                split.val_y,
                key[0],
                key[1],
                args.seed,
                max_epochs=160,
                patience=20,
            )
            cache[key] = {
                "batch_size": key[0],
                "activation": key[1],
                "best_val_f1": result.best_val_f1,
                "best_epoch": result.best_epoch,
                "epochs_run": len(result.history),
                "elapsed_seconds": time.perf_counter() - started,
            }
            pd.DataFrame(cache.values()).to_csv(cache_path, index=False)
        return float(cache[key]["best_val_f1"])

    ga = GeneticAlgorithm(
        objective,
        population_size=16,
        offspring_per_generation=8,
        mutation_rate=0.25,
        seed=args.seed,
    )
    final_population, ga_history, population_log = ga.run(generations=12)
    ga_history_df = pd.DataFrame(ga_history)
    population_df = pd.DataFrame(population_log)
    ga_history_df.to_csv(tables / "ga_progress.csv", index=False)
    population_df.to_csv(tables / "ga_population.csv", index=False)
    plot_ga_progress(ga_history_df, figures / "ga_progress.pdf")
    plot_ga_population(population_df, figures / "ga_population_map.pdf")

    ga_best = max(final_population, key=lambda item: float(item.fitness))
    ga_choice = {
        "batch_size": ga_best.batch_size,
        "activation": ga_best.activation,
        "validation_f1": float(ga_best.fitness),
        "best_epoch": int(cache[(ga_best.batch_size, ga_best.activation)]["best_epoch"]),
    }
    write_json(output / "ga_selected.json", ga_choice)

    bo_best, bo_evaluations = run_bayesian_optimization(
        objective, init_points=9, iterations=27, seed=args.seed, verbose=2
    )
    bo_df = pd.DataFrame(bo_evaluations)
    bo_df.to_csv(tables / "bo_progress.csv", index=False)
    plot_bo_progress(bo_df, figures / "bo_progress.pdf")
    plot_bo_search_map(bo_df, figures / "bo_search_map.pdf")
    bo_choice = {
        "batch_size": bo_best["batch_size"],
        "activation": bo_best["activation"],
        "validation_f1": bo_best["target"],
        "best_epoch": int(cache[(bo_best["batch_size"], bo_best["activation"])]["best_epoch"]),
    }
    write_json(output / "bo_selected.json", bo_choice)

    seed_rows: list[dict] = []
    stability_cache: dict[tuple[int, str, int], object] = {}
    for method, choice in [("GA", ga_choice), ("BO", bo_choice)]:
        epochs: list[int] = []
        for seed in [101, 202, 303, 404, 505]:
            stability_key = (choice["batch_size"], choice["activation"], seed)
            if stability_key not in stability_cache:
                stability_cache[stability_key] = train_with_validation(
                    split.train_x,
                    split.train_y,
                    split.val_x,
                    split.val_y,
                    choice["batch_size"],
                    choice["activation"],
                    seed,
                    max_epochs=160,
                    patience=20,
                )
            result = stability_cache[stability_key]
            epochs.append(result.best_epoch)
            seed_rows.append(
                {
                    "method": method,
                    "seed": seed,
                    "batch_size": choice["batch_size"],
                    "activation": choice["activation"],
                    "best_val_f1": result.best_val_f1,
                    "best_epoch": result.best_epoch,
                }
            )
        choice["final_training_epochs"] = int(np.median(epochs))

    stability = pd.DataFrame(seed_rows)
    stability.to_csv(tables / "seed_stability.csv", index=False)
    plot_seed_stability(stability, figures / "seed_stability.pdf")

    combined_x = np.concatenate([split.train_x, split.val_x])
    combined_y = np.concatenate([split.train_y, split.val_y])
    final_rows: list[dict] = []
    histories: dict[str, pd.DataFrame] = {}
    for method, choice in [("GA", ga_choice), ("BO", bo_choice)]:
        history, test_f1, state_dict = train_full_and_test(
            combined_x,
            combined_y,
            split.test_x,
            split.test_y,
            choice["batch_size"],
            choice["activation"],
            choice["final_training_epochs"],
            args.seed + 1,
        )
        history_df = pd.DataFrame(history)
        history_df.to_csv(tables / f"{method.lower()}_final_training.csv", index=False)
        histories[method] = history_df
        torch.save(state_dict, checkpoints / f"{method.lower()}_model.pt")
        final_rows.append(
            {
                "method": method,
                "batch_size": choice["batch_size"],
                "activation": choice["activation"],
                "search_validation_f1": choice["validation_f1"],
                "training_epochs": choice["final_training_epochs"],
                "final_train_f1": float(history_df.iloc[-1]["train_f1"]),
                "test_f1": test_f1,
            }
        )
    final_df = pd.DataFrame(final_rows)
    final_df.to_csv(tables / "final_results.csv", index=False)
    plot_training_curves(histories["GA"], histories["BO"], figures / "final_training_f1.pdf")

    write_json(output / "ga_selected.json", ga_choice)
    write_json(output / "bo_selected.json", bo_choice)
    print("\nFinal results")
    print(final_df.to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
