"""Custom multi-objective loss combining MAE, MaxAE, and MAPE."""

from __future__ import annotations

import torch
import torch.nn as nn


class MultiObjectiveLoss(nn.Module):
    """
    Weighted sum of MAE, Maximum-Absolute-Error, and MAPE with an
    Asymmetric Cost-Sensitive Penalty.

    In logistics, under-forecasting (missed SLA) is often more expensive
    than over-forecasting (wasted space). This loss explicitly penalizes
    under-forecasting by a designated factor.

    Loss = alpha * AsymMAE + beta * AsymMaxAE + gamma * AsymMAPE

    Args:
        alpha: Weight for Mean Absolute Error.
        beta:  Weight for Maximum Absolute Error.
        gamma: Weight for Mean Absolute Percentage Error.
        under_penalty: Multiplier applied to forecasting errors when pred < true.
        over_penalty:  Multiplier applied to forecasting errors when pred > true.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 1.0,
        under_penalty: float = 3.0,
        over_penalty: float = 1.0,
    ) -> None:
        super().__init__()
        self.alpha         = alpha
        self.beta          = beta
        self.gamma         = gamma
        self.under_penalty = under_penalty
        self.over_penalty  = over_penalty

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """
        Compute combined multi-objective loss.

        Args:
            y_pred: Predicted values (batch_size, horizon).
            y_true: Ground-truth values (batch_size, horizon).

        Returns:
            Scalar loss tensor.
        """
        # Calculate raw error
        errors = y_pred - y_true
        
        # Apply asymmetric cost matrix
        # If error < 0 (pred is lower than true -> under-forecast): apply under_penalty
        # If error >= 0 (pred is higher than true -> over-forecast): apply over_penalty
        penalty_weights = torch.where(errors < 0, self.under_penalty, self.over_penalty)
        
        abs_err = torch.abs(errors) * penalty_weights

        mae    = torch.mean(abs_err)
        max_ae = torch.max(abs_err)
        mape   = torch.mean(abs_err / (torch.abs(y_true) + 1e-8))
        
        return self.alpha * mae + self.beta * max_ae + self.gamma * mape
