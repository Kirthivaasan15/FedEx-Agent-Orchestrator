"""RandomForest baseline model for FedEx demand forecasting comparison."""

from __future__ import annotations

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.multioutput import MultiOutputRegressor


class MLBaseline:
    """
    LightGBM-backed multi-output baseline.

    Wraps a LGBMRegressor inside MultiOutputRegressor so it can predict
    all *horizon* steps simultaneously.

    Args:
        horizon: Number of forecast steps.
    """

    def __init__(self, horizon: int = 1) -> None:
        self.horizon = horizon
        self._model  = MultiOutputRegressor(
            LGBMRegressor(n_estimators=100, n_jobs=1, verbose=-1)
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fit the baseline on flattened sequence features.

        Args:
            X: Training features of shape (N, seq_length, n_features).
            y: Training targets of shape (N, horizon).
        """
        X_flat = X.reshape(X.shape[0], -1)
        self._model.fit(X_flat, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Generate predictions.

        Args:
            X: Feature array of shape (N, seq_length, n_features).

        Returns:
            Predictions of shape (N, horizon).
        """
        X_flat = X.reshape(X.shape[0], -1)
        return self._model.predict(X_flat)
