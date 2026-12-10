from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .model import DigitMLP


@dataclass
class TrainingResult:
    best_val_f1: float
    best_epoch: int
    history: list[dict[str, float]]
    state_dict: dict[str, torch.Tensor]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def choose_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def macro_f1(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    predictions: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            logits = model(x_batch.to(device))
            predictions.append(logits.argmax(dim=1).cpu().numpy())
            labels.append(y_batch.numpy())
    return float(
        f1_score(
            np.concatenate(labels),
            np.concatenate(predictions),
            labels=np.arange(10),
            average="macro",
            zero_division=0,
        )
    )


def _loader(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(y).long())
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=0,
        drop_last=False,
    )


def train_with_validation(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    batch_size: int,
    activation: str,
    seed: int,
    max_epochs: int = 30,
    patience: int = 5,
    learning_rate: float = 0.01,
) -> TrainingResult:
    if not 16 <= batch_size <= 1024:
        raise ValueError("batch_size must be in [16, 1024]")
    set_seed(seed)
    device = choose_device()
    model = DigitMLP(activation).to(device)
    train_loader = _loader(train_x, train_y, batch_size, True, seed)
    eval_train_loader = _loader(train_x, train_y, 1024, False, seed)
    val_loader = _loader(val_x, val_y, 1024, False, seed)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[80, 120, 145], gamma=0.2
    )
    criterion = nn.CrossEntropyLoss()

    history: list[dict[str, float]] = []
    best_val = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(y_batch)

        train_f1 = macro_f1(model, eval_train_loader, device)
        val_f1 = macro_f1(model, val_loader, device)
        history.append(
            {
                "epoch": float(epoch),
                "loss": running_loss / len(train_y),
                "train_f1": train_f1,
                "val_f1": val_f1,
            }
        )
        scheduler.step()
        if val_f1 > best_val + 1e-4:
            best_val = val_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break

    return TrainingResult(best_val, best_epoch, history, best_state)


def train_full_and_test(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    batch_size: int,
    activation: str,
    epochs: int,
    seed: int,
    learning_rate: float = 0.01,
) -> tuple[list[dict[str, float]], float, dict[str, torch.Tensor]]:
    set_seed(seed)
    device = choose_device()
    model = DigitMLP(activation).to(device)
    train_loader = _loader(train_x, train_y, batch_size, True, seed)
    eval_train_loader = _loader(train_x, train_y, 1024, False, seed)
    test_loader = _loader(test_x, test_y, 1024, False, seed)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=1e-4
    )
    milestones = sorted({max(1, int(epochs * fraction)) for fraction in (0.50, 0.75, 0.90)})
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.2)
    criterion = nn.CrossEntropyLoss()
    history: list[dict[str, float]] = []

    for epoch in range(1, max(1, epochs) + 1):
        model.train()
        running_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(y_batch)
        history.append(
            {
                "epoch": float(epoch),
                "loss": running_loss / len(train_y),
                "train_f1": macro_f1(model, eval_train_loader, device),
            }
        )
        scheduler.step()
    return history, macro_f1(model, test_loader, device), copy.deepcopy(model.state_dict())
