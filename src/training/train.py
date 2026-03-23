"""Training routines for the advanced LSTM model and the ML baseline."""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np

from src.models.advanced_model import AdvancedForecastingModel
from src.models.baselines import MLBaseline
from src.models.loss_functions import MultiObjectiveLoss
from src.utils.logger import get_logger

logger = get_logger(__name__)


def train_advanced_model(
    train_loader: DataLoader,
    val_loader: DataLoader,
    input_dim: int,
    hidden_dim: int,
    num_layers: int,
    output_horizon: int,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0,
    epochs: int = 50,
    lr: float = 0.001,
    patience: int = 10,
    lstm_dropout: float = 0.2,
    fc_dropout: float = 0.2,
) -> AdvancedForecastingModel:
    """
    Train the LSTM forecasting model with early stopping.

    Args:
        train_loader:   DataLoader for training sequences.
        val_loader:     DataLoader for validation sequences.
        input_dim:      Number of input features.
        hidden_dim:     LSTM hidden-state size.
        num_layers:     Number of LSTM layers.
        output_horizon: Steps ahead to forecast.
        alpha:          MAE loss weight.
        beta:           MaxAE loss weight.
        gamma:          MAPE loss weight.
        epochs:         Maximum training epochs.
        lr:             Adam learning rate.
        patience:       Early-stopping patience (epochs without improvement).
        lstm_dropout:   LSTM internal dropout.
        fc_dropout:     FC head dropout.

    Returns:
        Best-validation AdvancedForecastingModel (state loaded automatically).
    """
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    logger.info("Training advanced model on %s …", device)

    model = AdvancedForecastingModel(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        output_horizon=output_horizon,
        lstm_dropout=lstm_dropout,
        fc_dropout=fc_dropout,
    ).to(device)

    criterion = MultiObjectiveLoss(alpha=alpha, beta=beta, gamma=gamma)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_loss: float = float("inf")
    best_state: Dict[str, torch.Tensor] = {}
    patience_ctr: int = 0
    t_start = time.time()

    for epoch in range(epochs):
        # ── Training phase ──────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            preds = model(X_batch)
            loss  = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * X_batch.size(0)
        train_loss /= len(train_loader.dataset)

        # ── Validation phase ─────────────────────────────────────────────
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                preds    = model(X_batch)
                loss     = criterion(preds, y_batch)
                val_loss += loss.item() * X_batch.size(0)
        val_loss /= len(val_loader.dataset)

        if epoch % 10 == 0:
            logger.info(
                "Epoch %d/%d | Train Loss: %.4f | Val Loss: %.4f",
                epoch, epochs, train_loss, val_loss,
            )

        # ── Early stopping ───────────────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr  = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                logger.info("Early stopping triggered at epoch %d.", epoch)
                break

    logger.info("Training completed in %.2fs", time.time() - t_start)
    model.load_state_dict(best_state)
    return model


def train_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    horizon: int,
) -> MLBaseline:
    """
    Train the LightGBM baseline model.

    Args:
        X_train: Training feature array.
        y_train: Training target array.
        horizon: Forecast horizon.

    Returns:
        Fitted MLBaseline instance.
    """
    logger.info("Training ML Baseline (LightGBM) …")
    t_start  = time.time()
    baseline = MLBaseline(horizon=horizon)
    baseline.fit(X_train, y_train)
    logger.info("Baseline training completed in %.2fs", time.time() - t_start)
    return baseline
