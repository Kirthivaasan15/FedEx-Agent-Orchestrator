"""Model inference server — loads trained models and runs prediction."""

from __future__ import annotations

import os
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
import torch

from src.models.advanced_model import AdvancedForecastingModel
from src.utils.config_loader import config
from src.utils.logger import get_logger

config.load()
logger = get_logger(__name__)

_HORIZONS: Dict[str, int] = {
    "short_term":  config.get("data.preprocessing.horizons.short_term",  1),
    "medium_term": config.get("data.preprocessing.horizons.medium_term", 7),
    "long_term":   config.get("data.preprocessing.horizons.long_term",  30),
}


class FedExInferenceServer:
    """
    Loads trained LSTM models and the fitted scaler, then runs inference.

    Args:
        model_dir: Directory containing ``adv_model_*.pth`` and ``scaler.pkl``.
    """

    def __init__(self, model_dir: str = "results/models/") -> None:
        self.model_dir = model_dir
        self.device    = torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

        scaler_path = os.path.join(model_dir, "scaler.pkl")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(
                f"Scaler not found at {scaler_path}. Run `python main.py` first."
            )
        self.scaler = joblib.load(scaler_path)
        self._models: Dict[str, AdvancedForecastingModel] = {}
        logger.info("InferenceServer ready on device '%s'.", self.device)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, recent_data_df: pd.DataFrame, horizon_name: str) -> List[float]:
        """
        Predict demand using a trained LSTM for the requested horizon.

        Args:
            recent_data_df: DataFrame with at least 30 rows and 'Date', 'Volume'.
            horizon_name:   One of 'short_term', 'medium_term', 'long_term'.

        Returns:
            List of float predictions in original volume units.

        Raises:
            ValueError: If fewer than 30 rows are provided.
        """
        model    = self._load_model(horizon_name)
        sequence = self._prepare_input(recent_data_df).to(self.device)

        with torch.no_grad():
            preds_scaled = model(sequence).cpu().numpy()   # (1, horizon)

        dummy        = np.zeros((preds_scaled.shape[1], self.scaler.mean_.shape[0]))
        dummy[:, 0]  = preds_scaled[0]
        preds_real   = self.scaler.inverse_transform(dummy)[:, 0]
        return preds_real.tolist()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_model(self, horizon_name: str) -> AdvancedForecastingModel:
        """Lazy-load and cache a horizon model."""
        if horizon_name not in self._models:
            path = os.path.join(self.model_dir, f"adv_model_{horizon_name}.pth")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Model not found at {path}")

            model = AdvancedForecastingModel(
                input_dim=self.scaler.mean_.shape[0], # Dynamically match trained checkpoint

                hidden_dim=config.get("model.architecture.hidden_dim", 128),
                num_layers=config.get("model.architecture.num_layers", 3),
                output_horizon=_HORIZONS[horizon_name],
                lstm_dropout=config.get("model.architecture.lstm_dropout", 0.2),
                fc_dropout=config.get("model.architecture.fc_dropout", 0.2),
            )
            model.load_state_dict(torch.load(path, map_location=self.device))
            model.to(self.device).eval()
            self._models[horizon_name] = model
            logger.info("Model '%s' loaded from %s.", horizon_name, path)

        return self._models[horizon_name]

    def _prepare_input(self, df: pd.DataFrame) -> torch.Tensor:
        """
        Feature-engineer and scale the last 30 rows of *df* using the same
        enrichment pipeline applied during training.

        Args:
            df: DataFrame with 'Date' and 'Volume' columns.

        Returns:
            Tensor of shape (1, seq_length, input_dim).
        """
        from src.data.generate_dataset import enrich_with_external_features
        from src.data.data_module import _BASE_TEMPORAL_FEATURES

        seq_length: int = config.get("data.preprocessing.seq_length", 30)

        df = df.copy()
        df["Date"]      = pd.to_datetime(df["Date"])
        df["DayOfWeek"] = df["Date"].dt.dayofweek
        df["Month"]     = df["Date"].dt.month
        df["DayOfYear"] = df["Date"].dt.dayofyear

        # Apply the same external enrichment used at training time
        try:
            df = enrich_with_external_features(df)
        except Exception:
            logger.warning("Enrichment skipped at inference — using base features only.")

        # Select features in the same order as training (determined by scaler shape)
        n_features = self.scaler.mean_.shape[0]
        base_features = ["Volume"] + _BASE_TEMPORAL_FEATURES
        extra_cols = [
            c for c in df.select_dtypes(include=["number"]).columns
            if c not in base_features
        ]
        feature_cols = (base_features + extra_cols)[:n_features]

        # Pad with zeros if enrichment produced fewer columns than expected
        if len(df.columns.intersection(feature_cols)) < n_features:
            for col in feature_cols:
                if col not in df.columns:
                    df[col] = 0.0

        if len(df) < seq_length:
            raise ValueError(
                f"Need at least {seq_length} days of data, got {len(df)}."
            )

        df = df.tail(seq_length)[feature_cols]
        scaled = self.scaler.transform(df.values)
        return torch.tensor(scaled, dtype=torch.float32).unsqueeze(0)
