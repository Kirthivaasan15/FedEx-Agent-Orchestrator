"""Unit tests for data generation and the FedExDataModule pipeline."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.data_module import FedExDataModule, SequenceDataset, create_sequences
from src.data.generate_dataset import (
    _fill_calendar_gaps,
    _generate_synthetic_fallback,
    generate_fedex_volume_data,
)


# ---------------------------------------------------------------------------
# generate_fedex_volume_data
# ---------------------------------------------------------------------------


class TestGenerateDataset:
    def test_returns_dataframe_with_required_columns(self, tmp_path: Path) -> None:
        save = str(tmp_path / "data.csv")
        df = generate_fedex_volume_data(start_date="2023-01-01", save_path=save)
        assert isinstance(df, pd.DataFrame)
        assert {"Date", "Volume"}.issubset(df.columns)
        assert len(df) > 0

    def test_synthetic_fallback_on_yfinance_failure(self, tmp_path: Path) -> None:
        save = str(tmp_path / "data.csv")
        with patch("yfinance.Ticker") as mock_ticker:
            mock_ticker.return_value.history.side_effect = RuntimeError("network")
            df = generate_fedex_volume_data(start_date="2023-01-01", save_path=save)
        assert len(df) > 0

    def test_csv_is_written(self, tmp_path: Path) -> None:
        save = str(tmp_path / "dataset.csv")
        generate_fedex_volume_data(start_date="2023-06-01", save_path=save)
        assert Path(save).exists()

    def test_volume_values_are_positive(self, tmp_path: Path) -> None:
        save = str(tmp_path / "data.csv")
        df = generate_fedex_volume_data(start_date="2023-01-01", save_path=save)
        assert (df["Volume"] >= 0).all()


# ---------------------------------------------------------------------------
# Synthetic fallback
# ---------------------------------------------------------------------------


class TestSyntheticFallback:
    def test_output_shape(self) -> None:
        df = _generate_synthetic_fallback("2023-01-01", "2023-03-31")
        assert len(df) == 90

    def test_columns(self) -> None:
        df = _generate_synthetic_fallback("2023-01-01", "2023-03-01")
        assert "Date" in df.columns and "Volume" in df.columns


# ---------------------------------------------------------------------------
# Calendar gap filling
# ---------------------------------------------------------------------------


class TestFillCalendarGaps:
    def test_fills_all_calendar_days(self) -> None:
        trading_days = pd.bdate_range("2023-01-02", "2023-01-13")
        df = pd.DataFrame({"Date": trading_days, "Volume": np.ones(len(trading_days)) * 1_000_000})
        filled = _fill_calendar_gaps(df)
        assert len(filled) == 12   # Jan 2–13 inclusive

    def test_weekend_volumes_are_lower(self) -> None:
        trading_days = pd.bdate_range("2023-01-02", "2023-01-13")
        df = pd.DataFrame({"Date": trading_days, "Volume": np.ones(len(trading_days)) * 1_000_000})
        filled = _fill_calendar_gaps(df)
        filled["Date"] = pd.to_datetime(filled["Date"])
        weekends = filled[filled["Date"].dt.dayofweek >= 5]
        weekdays = filled[filled["Date"].dt.dayofweek < 5]
        assert weekends["Volume"].mean() < weekdays["Volume"].mean()


# ---------------------------------------------------------------------------
# create_sequences
# ---------------------------------------------------------------------------


class TestCreateSequences:
    def test_output_shapes(self) -> None:
        data = np.random.randn(100, 4)
        X, y = create_sequences(data, seq_length=30, horizon=7)
        assert X.shape == (64, 30, 4)   # 100 - 30 - 7 + 1 = 64
        assert y.shape == (64, 7)

    def test_target_is_first_column(self) -> None:
        data              = np.zeros((50, 4))
        data[:, 0]        = np.arange(50)   # Volume increases sequentially
        X, y              = create_sequences(data, seq_length=10, horizon=1)
        first_y_value     = y[0, 0]
        expected          = data[10, 0]
        assert first_y_value == pytest.approx(expected)


# ---------------------------------------------------------------------------
# SequenceDataset
# ---------------------------------------------------------------------------


class TestSequenceDataset:
    def test_length(self) -> None:
        X = np.random.randn(50, 30, 4)
        y = np.random.randn(50, 7)
        ds = SequenceDataset(X, y)
        assert len(ds) == 50

    def test_getitem_returns_tensors(self) -> None:
        X = np.random.randn(10, 30, 4)
        y = np.random.randn(10, 7)
        ds = SequenceDataset(X, y)
        xi, yi = ds[0]
        assert isinstance(xi, torch.Tensor)
        assert isinstance(yi, torch.Tensor)

    def test_tensor_shapes(self) -> None:
        X = np.random.randn(10, 30, 4)
        y = np.random.randn(10, 7)
        ds = SequenceDataset(X, y)
        xi, yi = ds[0]
        assert xi.shape == (30, 4)
        assert yi.shape == (7,)


# ---------------------------------------------------------------------------
# FedExDataModule
# ---------------------------------------------------------------------------


class TestFedExDataModule:
    def _get_module(self, sample_dataframe: pd.DataFrame, **kw) -> FedExDataModule:
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            sample_dataframe.to_csv(f.name, index=False)
            dm = FedExDataModule(f.name, seq_length=30, horizon=7, batch_size=8, **kw)
            dm.setup()
        return dm

    def test_setup_runs_without_error(self, sample_dataframe: pd.DataFrame) -> None:
        dm = self._get_module(sample_dataframe)
        assert dm.X_train.shape[1] == 30

    def test_train_val_split_ratio(self, sample_dataframe: pd.DataFrame) -> None:
        """Train set must contain more sequences than the val set."""
        dm = self._get_module(sample_dataframe, train_split=0.8)
        tl, vl = dm.get_dataloaders()
        # After sliding-window compression, ratio is approximate — just assert
        # that training is larger than validation.
        assert len(tl.dataset) > len(vl.dataset)

    def test_batch_shape(self, sample_dataframe: pd.DataFrame) -> None:
        dm   = self._get_module(sample_dataframe)
        tl, _= dm.get_dataloaders()
        X, y = next(iter(tl))
        assert X.shape[1] == 30
        assert X.shape[2] == 4
        assert y.shape[1] == 7

    def test_inverse_transform_restores_scale(self, sample_dataframe: pd.DataFrame) -> None:
        dm = self._get_module(sample_dataframe)
        scaled = dm.scaler.transform(
            np.column_stack([
                sample_dataframe["Volume"].values[:5],
                np.zeros((5, 3)),
            ])
        )[:, 0]
        restored = dm.inverse_transform_target(scaled)
        np.testing.assert_allclose(
            restored, sample_dataframe["Volume"].values[:5], rtol=1e-4
        )
