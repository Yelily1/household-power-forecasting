from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from src.data import WindowDataset, inverse_target
from src.models import build_model


@dataclass(frozen=True)
class TrainResult:
    model: str
    horizon: int
    seed: int
    mse: float
    mae: float
    best_val_loss: float
    epochs_run: int
    y_true: np.ndarray
    y_pred: np.ndarray
    history: pd.DataFrame


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def resolve_device(choice: str = "auto") -> torch.device:
    if choice == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(choice)


def train_one(
    model_name: str,
    horizon: int,
    seed: int,
    train_dataset: WindowDataset,
    test_dataset: WindowDataset,
    target_mean: float,
    target_scale: float,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: str = "auto",
    patience: int = 8,
) -> TrainResult:
    set_seed(seed)
    dev = resolve_device(device)
    n_features = train_dataset.x.shape[-1]
    model = build_model(model_name, n_features=n_features, horizon=horizon).to(dev)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    val_size = max(1, int(len(train_dataset) * 0.15))
    fit_size = len(train_dataset) - val_size
    generator = torch.Generator().manual_seed(seed)
    fit_dataset, val_dataset = random_split(train_dataset, [fit_size, val_size], generator)

    fit_loader = DataLoader(fit_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    best_state = None
    best_val = float("inf")
    bad_epochs = 0
    epochs_run = 0
    history_rows = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for x, y in fit_loader:
            x = x.to(dev)
            y = y.to(dev)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())
        scheduler.step()

        model.eval()
        val_losses = []
        val_preds = []
        val_trues = []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(dev)
                y = y.to(dev)
                pred = model(x)
                val_losses.append(criterion(pred, y).item())
                val_preds.append(pred.cpu().numpy())
                val_trues.append(y.cpu().numpy())
        val_loss = float(np.mean(val_losses))
        val_pred = inverse_target(np.concatenate(val_preds, axis=0), target_mean, target_scale)
        val_true = inverse_target(np.concatenate(val_trues, axis=0), target_mean, target_scale)
        val_mse = float(np.mean((val_pred - val_true) ** 2))
        val_mae = float(np.mean(np.abs(val_pred - val_true)))
        history_rows.append(
            {
                "epoch": epoch,
                "train_loss_scaled": float(np.mean(train_losses)),
                "val_loss_scaled": val_loss,
                "val_mse": val_mse,
                "val_mae": val_mae,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        epochs_run = epoch
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
        if bad_epochs >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(dev)
    model.eval()

    preds = []
    trues = []
    with torch.no_grad():
        for x, y in test_loader:
            pred = model(x.to(dev)).cpu().numpy()
            preds.append(pred)
            trues.append(y.numpy())
    y_pred_scaled = np.concatenate(preds, axis=0)
    y_true_scaled = np.concatenate(trues, axis=0)
    y_pred = inverse_target(y_pred_scaled, target_mean, target_scale)
    y_true = inverse_target(y_true_scaled, target_mean, target_scale)
    mse = float(np.mean((y_pred - y_true) ** 2))
    mae = float(np.mean(np.abs(y_pred - y_true)))

    return TrainResult(
        model=model_name,
        horizon=horizon,
        seed=seed,
        mse=mse,
        mae=mae,
        best_val_loss=best_val,
        epochs_run=epochs_run,
        y_true=y_true,
        y_pred=y_pred,
        history=pd.DataFrame(history_rows),
    )
