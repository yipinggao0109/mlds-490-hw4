from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"relu": "#3569b8", "sigmoid": "#d65f32", "tanh": "#3a923a"}


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_ga_progress(history: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(history["generation"], history["mean_fitness"], marker="o", label="Average")
    ax.plot(history["generation"], history["max_fitness"], marker="s", label="Highest")
    ax.fill_between(
        history["generation"],
        history["mean_fitness"] - history["fitness_std"],
        history["mean_fitness"] + history["fitness_std"],
        alpha=0.16,
        label="Average ± 1 SD",
    )
    ax.set(xlabel="Generation", ylabel="Validation macro-F1", title="Genetic algorithm progress")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    _save(fig, path)


def plot_ga_population(population: pd.DataFrame, path: Path) -> None:
    # A population map is more informative than a second line chart: it shows
    # which regions survived, their age, and whether diversity collapsed.
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    jitter = {"relu": -0.18, "sigmoid": 0.0, "tanh": 0.18}
    for activation, group in population.groupby("activation"):
        y = group["generation"] + jitter[activation]
        sizes = 25 + 35 * group["age"]
        scatter = ax.scatter(
            group["batch_size"],
            y,
            s=sizes,
            c=group["fitness"],
            cmap="viridis",
            vmin=0,
            vmax=1,
            alpha=0.72,
            edgecolor="white",
            linewidth=0.3,
            label=activation,
        )
    ax.set_xscale("log", base=2)
    ax.set(
        xlabel="Batch size (log2 scale)",
        ylabel="Generation (activation shown by vertical offset)",
        title="GA population map: fitness color and age size",
    )
    ax.grid(alpha=0.2)
    ax.legend(title="Activation", frameon=False, loc="upper right")
    colorbar = fig.colorbar(scatter, ax=ax, pad=0.02)
    colorbar.set_label("Validation macro-F1")
    _save(fig, path)


def plot_bo_progress(evaluations: pd.DataFrame, path: Path) -> None:
    values = evaluations["target"].to_numpy()
    best = np.maximum.accumulate(values)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.scatter(evaluations["iteration"], values, s=35, alpha=0.65, label="Evaluation")
    ax.plot(evaluations["iteration"], best, color="#c43c39", linewidth=2, label="Best so far")
    ax.set(
        xlabel="Function evaluation",
        ylabel="Validation macro-F1",
        title="Bayesian optimization progress",
    )
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    _save(fig, path)


def plot_bo_search_map(evaluations: pd.DataFrame, path: Path) -> None:
    activation_y = {"relu": 0, "sigmoid": 1, "tanh": 2}
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    y = evaluations["activation"].map(activation_y)
    scatter = ax.scatter(
        evaluations["batch_size"],
        y,
        c=evaluations["iteration"],
        s=35 + 170 * evaluations["target"],
        cmap="plasma",
        alpha=0.74,
        edgecolor="black",
        linewidth=0.25,
    )
    ax.set_xscale("log", base=2)
    ax.set_yticks([0, 1, 2], ["ReLU", "sigmoid", "tanh"])
    ax.set(
        xlabel="Batch size (log2 scale)",
        ylabel="Activation",
        title="BO search path: iteration color and F1 bubble size",
    )
    ax.grid(axis="x", alpha=0.2)
    colorbar = fig.colorbar(scatter, ax=ax, pad=0.02)
    colorbar.set_label("Evaluation order")
    _save(fig, path)


def plot_training_curves(ga_history: pd.DataFrame, bo_history: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
    for ax, history, title, color in [
        (axes[0], ga_history, "GA-selected model", "#3569b8"),
        (axes[1], bo_history, "BO-selected model", "#d65f32"),
    ]:
        ax.plot(history["epoch"], history["train_f1"], color=color, linewidth=2)
        ax.set(xlabel="Training epoch", title=title)
        ax.grid(alpha=0.25)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Training macro-F1")
    fig.suptitle("Training on the combined training and validation sets", y=1.02)
    _save(fig, path)


def plot_seed_stability(stability: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    methods = list(stability["method"].unique())
    positions = np.arange(len(methods))
    for position, method in zip(positions, methods):
        group = stability[stability["method"] == method]
        x = position + np.linspace(-0.09, 0.09, len(group))
        ax.scatter(x, group["best_val_f1"], s=55, alpha=0.8)
        ax.plot(
            [position - 0.16, position + 0.16], [group["best_val_f1"].mean()] * 2, color="black"
        )
    ax.set_xticks(positions, methods)
    ax.set(
        ylabel="Best validation macro-F1",
        title="Selected configurations across five training seeds",
    )
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, path)


def plot_synthetic_validation(results: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))
    for ax, method, color in zip(axes, ["GA", "BO"], ["#3569b8", "#d65f32"]):
        group = results[results["method"] == method]
        ax.hist(group["distance_to_optimum"], bins=8, color=color, alpha=0.8)
        success = 100 * group["success"].mean()
        ax.set(
            xlabel="Distance from known optimum batch size",
            ylabel="Runs",
            title=f"{method}: {success:.0f}% success",
        )
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Recovery of a known optimum on synthetic objectives", y=1.02)
    _save(fig, path)
