# 📦 FedEx Demand Forecasting

> Production-grade LSTM-based demand forecasting system for FedEx logistics operations

[![CI/CD](https://github.com/YOUR_USERNAME/FedEx-Demand-Forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/FedEx-Demand-Forecasting/actions)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 🎯 Features

- **Multi-Horizon Forecasting** — Short (1 day), Medium (7 days), and Long (30 days) predictions  
- **Multi-Objective LSTM** — Custom loss optimising MAE + MaxAE + MAPE simultaneously  
- **Live Data** — Real-time FDX trading volume from Yahoo Finance with synthetic fallback  
- **Production REST API** — FastAPI with health checks, CORS, and structured error handling  
- **Interactive Dashboard** — Streamlit UI with plotly charts and KPI cards  
- **Industry Standards** — Centralised config, structured logging, Docker, CI/CD, 80%+ test coverage  

---

## 🚀 Quick Start

### Option 1: Docker (Recommended)

```bash
git clone https://github.com/YOUR_USERNAME/FedEx-Demand-Forecasting.git
cd FedEx-Demand-Forecasting

# Train + Deploy in one command
chmod +x scripts/docker_deploy.sh
./scripts/docker_deploy.sh
```

| Service | URL |
|---|---|
| Dashboard | http://localhost:8501 |
| API | http://localhost:8000 |
| API Docs | http://localhost:8000/docs |

### Option 2: Local Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Train models
python main.py

# Start API (terminal 1)
uvicorn api:app --reload --port 8000

# Start dashboard (terminal 2)
streamlit run app.py
```

---

## 📁 Project Structure

```
fedex-demand-forecasting/
├── config/                  ← Centralised YAML configuration
│   ├── config.yaml          ← Base settings (all defaults here)
│   ├── config.dev.yaml      ← Development overrides
│   └── config.prod.yaml     ← Production overrides
├── src/
│   ├── data/                ← Data fetching, preprocessing, datasets
│   ├── models/              ← LSTM architecture + custom loss
│   ├── training/            ← Training loop with early stopping
│   ├── predict/             ← Inference server
│   ├── evaluation/          ← Metrics computation
│   ├── visualization/       ← Matplotlib plots
│   └── utils/               ← Config loader + logger factory
├── tests/
│   ├── unit/                ← Unit tests (data, models, losses)
│   └── integration/         ← FastAPI endpoint tests
├── docker/                  ← Dockerfiles for API, App, Training
├── scripts/                 ← docker_deploy.sh
├── .github/workflows/       ← GitHub Actions CI pipeline
├── api.py                   ← FastAPI backend
├── app.py                   ← Streamlit dashboard
├── main.py                  ← Training entry point
└── pyproject.toml           ← Tool config (pytest, ruff, coverage)
```

---

## ⚙️ Configuration

All parameters live in `config/config.yaml` — **zero hardcoded values** in source code.

```yaml
model:
  architecture:
    hidden_dim: 128
    num_layers: 3
  training:
    batch_size: 64
    epochs: 60
    learning_rate: 0.001
  loss:
    alpha: 1.0   # MAE
    beta:  2.0   # MaxAE
    gamma: 1.5   # MAPE
```

Override for Docker by setting `ENV=production` (loads `config.prod.yaml`).

---

## 🧪 Testing

```bash
pip install pytest pytest-cov httpx
pytest tests/ --cov=src --cov-report=term-missing
```

| Suite | File | Coverage |
|---|---|---|
| Data Module | `tests/unit/test_data.py` | Dataset generation, sequences, transforms |
| Models & Loss | `tests/unit/test_models.py` | Forward shapes, gradient flow, NaN guards |
| API Endpoints | `tests/integration/test_api_endpoints.py` | /health, /predict, /live-data |

---

## 🐳 Docker Commands

```bash
# Build all images
docker-compose -f docker/docker-compose.yml build

# Train models (once)
docker-compose -f docker/docker-compose.yml --profile training up training

# Start services
docker-compose -f docker/docker-compose.yml up -d api app

# View logs
docker-compose -f docker/docker-compose.yml logs -f

# Stop
docker-compose -f docker/docker-compose.yml down
```

---

## 📊 Model Architecture

```
Input (30-day window, 4 features)
  └─► LSTM (128 hidden, 3 layers, dropout=0.2)
        └─► Last time-step hidden state
              └─► FC (128 → 64 → horizon_days)
                    └─► Demand Forecast
```

**Multi-Objective Loss:**
```
L = α·MAE + β·MaxAE + γ·MAPE    (α=1.0, β=2.0, γ=1.5)
```

---

## 🔌 API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service health + model readiness |
| `GET` | `/live-data?days=45` | Last N days of FDX market volume |
| `POST` | `/predict` | Generate demand forecast |

**Predict request:**
```json
{ "horizon": "medium_term" }
```
Horizons: `short_term` (1d), `medium_term` (7d), `long_term` (30d)

---

## 🔄 CI/CD

Every push triggers:
1. **Lint** — `ruff check src/ tests/`
2. **Tests** — `pytest` on Python 3.9, 3.10, 3.11
3. **Docker Build** — verifies all images build cleanly

---

## 📝 License

MIT — see [LICENSE](LICENSE)
