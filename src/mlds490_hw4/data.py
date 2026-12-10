from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class DataSplit:
    train_x: np.ndarray
    train_y: np.ndarray
    val_x: np.ndarray
    val_y: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray


def _collect_digit_clients(records: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    images: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    clients: list[np.ndarray] = []
    for client_id, record in enumerate(records):
        y = np.asarray(record["labels"], dtype=np.int64)
        keep = (y >= 0) & (y <= 9)
        if np.any(keep):
            x = np.asarray(record["images"], dtype=np.float32)[keep]
            images.append(x)
            labels.append(y[keep])
            clients.append(np.full(keep.sum(), client_id, dtype=np.int64))
    if not images:
        raise ValueError("No digit samples were found")
    return np.concatenate(images), np.concatenate(labels), np.concatenate(clients)


def load_digit_data(data_dir: str | Path, seed: int = 490) -> tuple[DataSplit, dict]:
    data_dir = Path(data_dir)
    train_path = data_dir / "train_data.npy"
    test_path = data_dir / "test_data.npy"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError("Expected train_data.npy and test_data.npy in the data directory")

    train_records = np.load(train_path, allow_pickle=True)
    test_records = np.load(test_path, allow_pickle=True)
    all_x, all_y, all_clients = _collect_digit_clients(train_records)
    test_x, test_y, test_clients = _collect_digit_clients(test_records)

    indices = np.arange(len(all_y))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.20,
        random_state=seed,
        shuffle=True,
        stratify=all_y,
    )
    split = DataSplit(
        train_x=all_x[train_idx],
        train_y=all_y[train_idx],
        val_x=all_x[val_idx],
        val_y=all_y[val_idx],
        test_x=test_x,
        test_y=test_y,
    )
    metadata = {
        "split_seed": seed,
        "original_train_clients": len(train_records),
        "original_test_clients": len(test_records),
        "digit_train_clients": int(np.unique(all_clients).size),
        "digit_test_clients": int(np.unique(test_clients).size),
        "pooled_digit_samples": len(all_y),
        "train_samples": len(train_idx),
        "validation_samples": len(val_idx),
        "test_samples": len(test_y),
        "train_class_counts": np.bincount(split.train_y, minlength=10).tolist(),
        "validation_class_counts": np.bincount(split.val_y, minlength=10).tolist(),
        "test_class_counts": np.bincount(split.test_y, minlength=10).tolist(),
        "train_validation_overlap": int(np.intersect1d(train_idx, val_idx).size),
        "pixel_min": float(min(all_x.min(), test_x.min())),
        "pixel_max": float(max(all_x.max(), test_x.max())),
    }
    return split, metadata
