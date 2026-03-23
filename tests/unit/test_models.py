"""Unit tests for AdvancedForecastingModel and MultiObjectiveLoss."""

from __future__ import annotations

import torch
import torch.nn as nn
import pytest

from src.models.advanced_model import AdvancedForecastingModel
from src.models.loss_functions import MultiObjectiveLoss


# ---------------------------------------------------------------------------
# AdvancedForecastingModel
# ---------------------------------------------------------------------------


class TestAdvancedForecastingModel:
    def test_initialization(self, model_config: dict) -> None:
        model = AdvancedForecastingModel(**model_config)
        assert isinstance(model, nn.Module)

    def test_forward_output_shape(
        self, model_config: dict, sample_tensor_batch: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        X, _ = sample_tensor_batch
        model = AdvancedForecastingModel(**model_config)
        with torch.no_grad():
            out = model(X)
        assert out.shape == (X.shape[0], model_config["output_horizon"])

    def test_training_step_does_not_raise(
        self, model_config: dict, sample_tensor_batch: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        X, y = sample_tensor_batch
        model = AdvancedForecastingModel(**model_config)
        opt   = torch.optim.Adam(model.parameters(), lr=1e-3)

        model.train()
        opt.zero_grad()
        loss = nn.MSELoss()(model(X), y)
        loss.backward()
        opt.step()
        assert loss.item() >= 0.0

    def test_train_eval_mode_switch(self, model_config: dict) -> None:
        model = AdvancedForecastingModel(**model_config)
        model.train()
        assert model.training is True
        model.eval()
        assert model.training is False

    def test_cpu_device(self, model_config: dict) -> None:
        model = AdvancedForecastingModel(**model_config).to("cpu")
        assert next(model.parameters()).device.type == "cpu"

    def test_single_layer_no_dropout(self) -> None:
        """LSTM dropout must be 0 when num_layers==1 (PyTorch restriction)."""
        model = AdvancedForecastingModel(
            input_dim=4, hidden_dim=64, num_layers=1, output_horizon=1
        )
        assert model.lstm.dropout == 0.0

    def test_gradient_flows(
        self, model_config: dict, sample_tensor_batch: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        X, y  = sample_tensor_batch
        model = AdvancedForecastingModel(**model_config)
        preds = model(X)
        loss  = nn.MSELoss()(preds, y)
        loss.backward()
        for param in model.parameters():
            if param.requires_grad:
                assert param.grad is not None


# ---------------------------------------------------------------------------
# MultiObjectiveLoss
# ---------------------------------------------------------------------------


class TestMultiObjectiveLoss:
    def test_initialization(self) -> None:
        fn = MultiObjectiveLoss(alpha=1.0, beta=2.0, gamma=1.5)
        assert fn.alpha == 1.0 and fn.beta == 2.0 and fn.gamma == 1.5

    def test_returns_scalar(self) -> None:
        fn    = MultiObjectiveLoss()
        y_p   = torch.randn(16, 7)
        y_t   = torch.randn(16, 7)
        loss  = fn(y_p, y_t)
        assert loss.ndim == 0

    def test_non_negative(self) -> None:
        fn   = MultiObjectiveLoss(alpha=1.0, beta=2.0, gamma=1.5)
        y_p  = torch.randn(16, 7)
        y_t  = torch.randn(16, 7)
        assert fn(y_p, y_t).item() >= 0.0

    def test_zero_loss_when_perfect(self) -> None:
        fn  = MultiObjectiveLoss(alpha=1.0, beta=1.0, gamma=1.0)
        y   = torch.ones(8, 3) * 5.0
        assert fn(y, y).item() == pytest.approx(0.0, abs=1e-5)

    def test_no_nan_on_zero_y_true(self) -> None:
        fn   = MultiObjectiveLoss()
        y_p  = torch.ones(8, 3)
        y_t  = torch.zeros(8, 3)
        loss = fn(y_p, y_t)
        assert not torch.isnan(loss) and not torch.isinf(loss)

    def test_gradient_backprop(self) -> None:
        fn    = MultiObjectiveLoss(alpha=1.0, beta=2.0, gamma=1.5)
        y_p   = torch.randn(8, 7, requires_grad=True)
        y_t   = torch.randn(8, 7)
        loss  = fn(y_p, y_t)
        loss.backward()
        assert y_p.grad is not None

    def test_weights_affect_loss(self) -> None:
        y_p   = torch.randn(8, 7)
        y_t   = torch.zeros(8, 7)
        fn_lo = MultiObjectiveLoss(alpha=0.1, beta=0.1, gamma=0.1)
        fn_hi = MultiObjectiveLoss(alpha=10.0, beta=10.0, gamma=10.0)
        assert fn_hi(y_p, y_t).item() > fn_lo(y_p, y_t).item()
