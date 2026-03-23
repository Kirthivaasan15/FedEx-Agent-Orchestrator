"""PyTorch Dataset and DataModule for FedEx demand forecasting."""

from __future__ import annotations

import os
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from src.utils.logger import get_logger

logger = get_logger(__name__)

# These base temporal features are always computed from the Date column.
# External enrichment features are discovered dynamically from the CSV.
_BASE_TEMPORAL_FEATURES = ["DayOfWeek", "Month", "DayOfYear"]


class SequenceDataset(Dataset[Tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset wrapping pre-built (X, y) numpy arrays as tensors."""

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def create_sequences(
    data: np.ndarray,
    seq_length: int,
    horizon: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Slide a window over a time series to create (X, y) sequence pairs.

    Args:
        data:       2-D array of shape (T, features). Target is column 0.
        seq_length: Length of each input sequence.
        horizon:    Number of future steps to predict.

    Returns:
        Tuple of arrays X (N, seq_length, features) and y (N, horizon).
    """
    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    for i in range(len(data) - seq_length - horizon + 1):
        X_list.append(data[i : i + seq_length])
        y_list.append(data[i + seq_length : i + seq_length + horizon, 0])
    return np.array(X_list), np.array(y_list)


class FedExDataModule:
    """Orchestrates data loading, feature engineering, scaling, and batching."""

    def __init__(
        self,
        data_path: str,
        seq_length: int = 30,
        horizon: int = 7,
        batch_size: int = 32,
        train_split: float = 0.8,
    ) -> None:
        self.data_path   = data_path
        self.seq_length  = seq_length
        self.horizon     = horizon
        self.batch_size  = batch_size
        self.train_split = train_split
        self.scaler      = StandardScaler()

        # Populated after setup()
        self.X_train:     np.ndarray = np.array([])
        self.y_train:     np.ndarray = np.array([])
        self.X_test:      np.ndarray = np.array([])
        self.y_test:      np.ndarray = np.array([])
        self.feature_cols: List[str] = []
        self.input_dim:    int       = 0

    def setup(self) -> None:
        """Load CSV, engineer date features, scale, and build sequence arrays."""
        df = pd.read_csv(self.data_path)
        df["Date"]      = pd.to_datetime(df["Date"])
        df["DayOfWeek"] = df["Date"].dt.dayofweek
        df["Month"]     = df["Date"].dt.month
        df["DayOfYear"] = df["Date"].dt.dayofyear

        # Dynamically discover all numeric feature columns
        # Volume stays first (index 0) as the regression target
        base_features = ["Volume"] + _BASE_TEMPORAL_FEATURES
        enriched_cols = [
            c for c in df.select_dtypes(include=[np.number]).columns
            if c not in base_features
        ]
        self.feature_cols = base_features + enriched_cols
        self.input_dim    = len(self.feature_cols)

        data = df[self.feature_cols].values

        split_idx    = int(len(data) * self.train_split)
        train_scaled = self.scaler.fit_transform(data[:split_idx])
        test_scaled  = self.scaler.transform(data[split_idx:])

        self.X_train, self.y_train = create_sequences(train_scaled, self.seq_length, self.horizon)
        self.X_test,  self.y_test  = create_sequences(test_scaled,  self.seq_length, self.horizon)

        logger.info(
            "Data module setup: train=%d sequences, test=%d sequences "
            "(horizon=%d, input_dim=%d, features=%s)",
            len(self.X_train), len(self.X_test),
            self.horizon, self.input_dim, self.feature_cols,
        )

    def get_dataloaders(self) -> Tuple[DataLoader, DataLoader]:  # type: ignore[type-arg]
        """Return (train_loader, test_loader) DataLoader pair."""
        train_dl = DataLoader(
            SequenceDataset(self.X_train, self.y_train),
            batch_size=self.batch_size,
            shuffle=True,
        )
        test_dl = DataLoader(
            SequenceDataset(self.X_test, self.y_test),
            batch_size=self.batch_size,
            shuffle=False,
        )
        return train_dl, test_dl

    def inverse_transform_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """
        Inverse-scale predictions back to the original volume units.

        Args:
            y_scaled: 1-D array of scaled target values.

        Returns:
            1-D array of original-scale volumes.
        """
        dummy = np.zeros((len(y_scaled), self.scaler.mean_.shape[0]))
        dummy[:, 0] = y_scaled
        return self.scaler.inverse_transform(dummy)[:, 0]

    def save_scaler(self, save_path: str) -> None:
        """Persist the fitted scaler to *save_path* using joblib."""
        import joblib  # noqa: PLC0415

        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        joblib.dump(self.scaler, save_path)
        logger.info("Scaler saved → %s", save_path)

    def load_scaler(self, load_path: str) -> None:
        """Restore a previously fitted scaler from *load_path*."""
        import joblib  # noqa: PLC0415

        self.scaler = joblib.load(load_path)
        logger.info("Scaler loaded ← %s", load_path)
