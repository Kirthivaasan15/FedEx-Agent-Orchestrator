"""Shared pytest fixtures and test configuration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from typing import Generator

from src.utils.config_loader import config


@pytest.fixture(scope="session", autouse=True)
def setup_test_config() -> None:
    """Load the base config (without file logging) before any test runs."""
    config.load(config_path="config/config.yaml", env="dev")


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    """100-day time-series DataFrame with realistic volume magnitudes."""
    dates   = pd.date_range(start="2023-01-01", periods=200, freq="D")
    volumes = np.random.randint(800_000, 1_500_000, size=200)
    return pd.DataFrame({"Date": dates, "Volume": volumes})


@pytest.fixture
def sample_tensor_batch() -> tuple[torch.Tensor, torch.Tensor]:
    """Random (X, y) batch matching the default model geometry."""
    batch_size     = 16
    seq_length     = 30
    input_dim      = 4    # Volume, DayOfWeek, Month, DayOfYear
    output_horizon = 7    # medium_term default

    X = torch.randn(batch_size, seq_length, input_dim)
    y = torch.randn(batch_size, output_horizon)
    return X, y


@pytest.fixture
def model_config() -> dict[str, int]:
    """Model architecture hyper-params from config."""
    return {
        "input_dim":      config.get("model.architecture.input_dim",  4),
        "hidden_dim":     config.get("model.architecture.hidden_dim", 128),
        "num_layers":     config.get("model.architecture.num_layers", 3),
        "output_horizon": 7,   # medium_term
    }


@pytest.fixture
def api_client() -> Generator:
    """FastAPI TestClient with real app (models may or may not be loaded)."""
    from fastapi.testclient import TestClient
    from api import app

    with TestClient(app) as client:
        yield client
