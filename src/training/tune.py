"""Optuna Hyperparameter Optimization pipeline for FedEx Demand Forecasting."""

from __future__ import annotations

import os
from typing import Any

import optuna
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from src.data.data_module import FedExDataModule
from src.models.advanced_model import AdvancedForecastingModel
from src.models.loss_functions import MultiObjectiveLoss
from src.utils.config_loader import config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def str_to_horizon(horizon_str: str) -> int:
    # Safely convert 'short_term' -> 1, etc.
    horizons = {
        "short_term": config.get("data.preprocessing.horizons.short_term", 1),
        "medium_term": config.get("data.preprocessing.horizons.medium_term", 7),
        "long_term": config.get("data.preprocessing.horizons.long_term", 30),
    }
    return horizons.get(horizon_str, 7)


def objective(trial: optuna.Trial, horizon_name: str, dm: FedExDataModule, device: torch.device) -> float:
    """
    Optuna objective function for tuning the Temporal Attention LSTM architecture
    and the Asymmetric Multi-Objective Loss weights.
    """
    # 1. Propose Hyperparameters
    hidden_dim = trial.suggest_categorical("hidden_dim", [32, 64, 128, 256])
    num_layers = trial.suggest_int("num_layers", 1, 3)
    lstm_dropout = trial.suggest_float("lstm_dropout", 0.0, 0.5) if num_layers > 1 else 0.0
    lr = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
    
    # Asymmetric Loss weights
    alpha = trial.suggest_float("loss_alpha", 0.5, 2.0)
    beta = trial.suggest_float("loss_beta", 0.5, 3.0)
    gamma = trial.suggest_float("loss_gamma", 0.5, 2.0)
    under_penalty = trial.suggest_float("under_penalty", 1.0, 5.0)

    horizon = str_to_horizon(horizon_name)
    input_dim = config.get("model.architecture.input_dim", 4)
    epochs = config.get("model.training.epochs", 50)
    
    # 2. Build Model & Data
    model = AdvancedForecastingModel(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        output_horizon=horizon,
        lstm_dropout=lstm_dropout,
    ).to(device)

    criterion = MultiObjectiveLoss(
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        under_penalty=under_penalty,
        over_penalty=1.0, # Keep over-penalty fixed at 1.0 as the baseline
    )
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_loader, val_loader = dm.get_dataloaders()

    # 3. Train with Early Stopping
    best_val_loss = float("inf")
    patience = 5
    patience_ctr = 0

    for epoch in range(epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                loss = criterion(model(X_batch), y_batch)
                val_loss += loss.item() * X_batch.size(0)
        val_loss /= len(val_loader.dataset)

        trial.report(val_loss, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                break

    return best_val_loss


def run_tuning(n_trials: int = 20) -> None:
    """Run Optuna hyperparameter optimization for all horizons."""
    config.load()
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    
    logger.info("Initializing Optuna HPO for Advanced Temporal Attention LSTM...")

    data_path = config.get("data.source.save_path", "results/fedex_live_data.csv")
    if not os.path.exists(data_path):
        from src.data.generate_dataset import generate_fedex_volume_data
        generate_fedex_volume_data(save_path=data_path)

    for horizon_name in ["short_term", "medium_term", "long_term"]:
        logger.info("--- Tuning %s horizon ---", horizon_name)
        horizon_val = str_to_horizon(horizon_name)
        
        dm = FedExDataModule(
            data_path=data_path,
            seq_length=config.get("data.preprocessing.seq_length", 30),
            horizon=horizon_val,
            batch_size=config.get("model.training.batch_size", 64),
        )
        dm.setup()
        
        study = optuna.create_study(direction="minimize")
        study.optimize(lambda trial: objective(trial, horizon_name, dm, device), n_trials=n_trials)

        logger.info("Best trial for %s:", horizon_name)
        logger.info("  Value (Loss): %f", study.best_trial.value)
        logger.info("  Params: ")
        for key, value in study.best_trial.params.items():
            logger.info("    %s: %s", key, value)

if __name__ == "__main__":
    run_tuning(n_trials=10) # 10 trials for demonstration
