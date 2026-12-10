# MLDS 490 Assignment 4: AutoML

This repository contains the code and experiment outputs for Assignment 4. It tunes the mini-batch size and hidden-layer activation for digit classification on the Federated EMNIST data from Assignment 3. The evaluation metric is macro-averaged F1.

## Repository contents

- `src/mlds490_hw4/`: data loading, neural network training, genetic algorithm, Bayesian optimization, and plotting utilities
- `scripts/run_experiments.py`: runs both searches, seed stability experiments, final training, and held-out testing
- `scripts/run_validation.py`: runs the quantitative validation experiments described in the report
- `tests/`: focused tests for roulette selection, crossover bounds, activation handling, and categorical parameter decoding
- `results/figures/`: all figures used in the report
- `results/tables/`: complete search logs and validation results
- `mlds_assignment4.pdf`: assignment instructions

The dataset and trained checkpoints are intentionally excluded from Git because they are not needed to review the implementation.

## Setup

Python 3.11 or later is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Place the two Assignment 3 files in one directory:

```text
Assignment3-data/
  train_data.npy
  test_data.npy
```

The loader filters labels 0 through 9. It pools the digit samples from the training clients, creates a stratified 80/20 training-validation split with seed 490, and keeps `test_data.npy` separate until final evaluation.

## Run the experiments

From the repository root, replace the data path as needed:

```bash
python scripts/run_experiments.py \
  --data-dir "/path/to/Assignment3-data" \
  --output-dir results
```

Then run the validation experiments:

```bash
python scripts/run_validation.py \
  --data-dir "/path/to/Assignment3-data" \
  --results-dir results
```

Run the focused tests and style check with:

```bash
pytest
ruff check src scripts tests
```

The experiment script automatically uses Apple MPS when PyTorch reports it as available and otherwise uses the CPU. A full clean run can take substantial time because each search candidate is trained to convergence and the selected configurations are repeated across five additional seeds.

## Main result

With the fixed split and seed used in the report, the genetic algorithm selected batch size 75 with ReLU, while Bayesian optimization selected batch size 16 with sigmoid. After retraining on the combined training and validation data, their held-out test macro-F1 scores were 0.9212 and 0.9596, respectively. Complete per-generation and per-evaluation records are available in `results/tables/ga_progress.csv` and `results/tables/bo_progress.csv`.
