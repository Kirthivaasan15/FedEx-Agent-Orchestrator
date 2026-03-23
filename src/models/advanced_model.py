"""Advanced LSTM-based multi-step demand forecasting model."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdvancedForecastingModel(nn.Module):
    """
    Multi-layer LSTM with a fully-connected head for time-series forecasting.

    Architecture:
        LSTM (N layers, hidden_dim) → Temporal Attention → FC head → horizon outputs

    Args:
        input_dim:       Number of input features per time-step.
        hidden_dim:      LSTM hidden-state size.
        num_layers:      Number of stacked LSTM layers.
        output_horizon:  Number of future steps to predict.
        lstm_dropout:    Dropout between LSTM layers (ignored when num_layers=1).
        fc_dropout:      Dropout inside the FC projection head.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        output_horizon: int,
        lstm_dropout: float = 0.2,
        fc_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.hidden_dim  = hidden_dim
        self.num_layers  = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout if num_layers > 1 else 0.0,
        )

        # Learnable temporal attention vector
        self.attention = nn.Linear(hidden_dim, 1)

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(fc_dropout),
            nn.Linear(hidden_dim // 2, output_horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, seq_length, input_dim).

        Returns:
            Predictions of shape (batch_size, output_horizon).
        """
        lstm_out, _ = self.lstm(x)           # (B, T, hidden)

        # Temporal Attention Mechanism
        # Score each timestep: (B, T, hidden) -> (B, T, 1)
        attn_weights = self.attention(lstm_out)
        attn_weights = F.softmax(attn_weights, dim=1)  # Normalize across time (T)
        
        # Apply weights: (B, T, hidden) * (B, T, 1) -> sum along T -> (B, hidden)
        context_vector = torch.sum(lstm_out * attn_weights, dim=1)

        return self.fc(context_vector)       # (B, output_horizon)
