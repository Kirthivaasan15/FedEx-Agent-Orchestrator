"""
FedEx AI Demand Forecasting – Streamlit Dashboard
Connects to the FastAPI backend for live data and real-time predictions.
All configuration is injected from config/config.yaml.
"""

from __future__ import annotations

import time

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from src.utils.config_loader import config
from src.utils.logger import get_logger

config.load()
logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Page configuration (from config.yaml)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title=config.get("app.title", "FedEx AI Demand Forecaster"),
    page_icon=config.get("app.page_icon", "📦"),
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL: str = config.get("app.api_url", "http://127.0.0.1:8000")

# ---------------------------------------------------------------------------
# Custom CSS — dark premium theme
# ---------------------------------------------------------------------------

st.markdown("""
<style>
    [data-testid="stAppViewContainer"] { background: #0f172a; color: #e2e8f0; }
    [data-testid="stSidebar"] { background: #1e293b; }
    h1, h2, h3 { color: #38bdf8; }
    .metric-card {
        background: #1e293b; border-radius: 12px; padding: 1rem 1.5rem;
        border-left: 4px solid #38bdf8; margin-bottom: 0.75rem;
    }
    .metric-label { font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-value { font-size: 1.6rem; font-weight: 700; color: #f1f5f9; }
    .status-ok  { color: #4ade80; font-weight: 600; }
    .status-err { color: #f87171; font-weight: 600; }
    .stButton>button {
        background: linear-gradient(135deg, #0ea5e9, #6366f1);
        color: white; border: none; border-radius: 8px;
        padding: 0.6rem 1.4rem; font-weight: 600;
        width: 100%;
    }
    .stButton>button:hover { opacity: 0.88; }
    .stSelectbox>div>div { background: #1e293b; color: #e2e8f0; border-color: #334155; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## 📦 FedEx AI Forecaster")
    st.markdown("---")
    st.markdown("**Data Source**")
    st.markdown(f"Live {config.get('data.source.ticker', 'FDX')} market volume via Yahoo Finance")
    st.markdown("**Model**")
    st.markdown("PyTorch LSTM — Multi-Objective Loss (MAE + MaxAE + MAPE)")
    st.markdown("**Architecture**")
    st.markdown("Microservice: FastAPI backend + Streamlit UI")
    st.markdown("---")

    # API health check
    st.markdown("**API Status**")
    try:
        h = requests.get(f"{API_URL}/health", timeout=3).json()
        ready = h.get("models_loaded", False)
        status_class = "status-ok" if ready else "status-err"
        status_text  = "Online ✓" if ready else "Models not trained"
        st.markdown(f"<span class='{status_class}'>{status_text}</span>", unsafe_allow_html=True)
        logger.debug("API health: %s", h)
        if not ready:
            st.warning("Run `python main.py` to train models, then restart the API.")
            st.stop()
    except Exception as exc:
        logger.warning("API unreachable: %s", exc)
        st.markdown("<span class='status-err'>Offline ✗ – start the FastAPI server</span>", unsafe_allow_html=True)
        st.code(f"uvicorn api:app --reload --port {config.get('api.port', 8000)}")
        st.stop()

# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------

st.title("📦 FedEx Real-Time Demand Forecasting")
st.caption("Powered by live Yahoo Finance data · PyTorch LSTM · FastAPI")

col_ctrl, col_chart = st.columns([1, 3], gap="large")

with col_ctrl:
    st.markdown("### Forecast Controls")
    horizon_label = st.selectbox(
        "Horizon",
        ["Short Term (1 Day)", "Medium Term (7 Days)", "Long Term (30 Days)"],
        index=0,
    )
    horizon_map: dict[str, str] = {
        "Short Term (1 Day)":    "short_term",
        "Medium Term (7 Days)":  "medium_term",
        "Long Term (30 Days)":   "long_term",
    }
    horizon = horizon_map[horizon_label]

    run_btn     = st.button("🚀 Generate Forecast",    use_container_width=True)
    st.markdown("---")
    st.markdown("### Live Market Data")
    preview_btn = st.button("📡 Preview Live FDX Data", use_container_width=True)

with col_chart:
    if run_btn:
        with st.spinner("Querying live FDX data & running LSTM inference…"):
            t0 = time.time()
            try:
                resp = requests.post(
                    f"{API_URL}/predict",
                    json={"horizon": horizon},
                    timeout=30,
                )
                resp.raise_for_status()
                data = resp.json()
                latency = time.time() - t0
                logger.info("Forecast received in %.2fs", latency)

                hist_dates = pd.to_datetime(data["historical_dates"])
                hist_vols  = data["historical_volumes"]
                fore_dates = pd.to_datetime(data["forecast_dates"])
                fore_vols  = data["predicted_volumes"]

                # KPI cards
                k1, k2, k3 = st.columns(3)
                with k1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Next Forecast</div>
                        <div class="metric-value">{fore_vols[0]:,}</div>
                    </div>""", unsafe_allow_html=True)
                with k2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Peak in Horizon</div>
                        <div class="metric-value">{max(fore_vols):,}</div>
                    </div>""", unsafe_allow_html=True)
                with k3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">API Latency</div>
                        <div class="metric-value">{latency:.2f}s</div>
                    </div>""", unsafe_allow_html=True)

                # Chart
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=hist_dates, y=hist_vols,
                    mode="lines", name="Live Historical (FDX)",
                    line=dict(color="#38bdf8", width=2),
                    fill="tozeroy", fillcolor="rgba(56,189,248,0.08)",
                ))
                fig.add_trace(go.Scatter(
                    x=fore_dates, y=fore_vols,
                    mode="lines+markers", name=f"LSTM Forecast ({horizon})",
                    line=dict(color="#a78bfa", width=3, dash="dash"),
                    marker=dict(size=6, color="#a78bfa"),
                ))
                fig.add_trace(go.Scatter(
                    x=[hist_dates[-1], fore_dates[0]],
                    y=[hist_vols[-1], fore_vols[0]],
                    mode="lines",
                    line=dict(color="#64748b", width=1, dash="dot"),
                    showlegend=False,
                ))
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#0f172a",
                    plot_bgcolor="#0f172a",
                    xaxis=dict(showgrid=True, gridcolor="#1e293b"),
                    yaxis=dict(showgrid=True, gridcolor="#1e293b", title="Volume (FDX proxy)"),
                    title=dict(
                        text=f"FedEx Demand Forecast — {horizon_label}",
                        font=dict(color="#e2e8f0", size=16),
                    ),
                    legend=dict(bgcolor="#1e293b", bordercolor="#334155"),
                    hovermode="x unified",
                    margin=dict(l=0, r=0, t=50, b=0),
                )
                st.plotly_chart(fig, use_container_width=True)

                with st.expander("📋 Forecast Detail Table"):
                    df_out = pd.DataFrame({
                        "Date":             [d.strftime("%Y-%m-%d") for d in fore_dates],
                        "Predicted Volume": [f"{v:,}" for v in fore_vols],
                    })
                    st.dataframe(df_out, use_container_width=True, hide_index=True)

                st.caption(f"ℹ️ {data.get('data_source', '')}")

            except requests.exceptions.RequestException as exc:
                logger.error("API call failed: %s", exc)
                st.error(f"API call failed: {exc}")
            except Exception as exc:
                logger.exception("Unexpected dashboard error.")
                st.error(f"Unexpected error: {exc}")

    elif preview_btn:
        with st.spinner("Fetching live FDX data…"):
            try:
                resp = requests.get(f"{API_URL}/live-data?days=45", timeout=15)
                resp.raise_for_status()
                raw = resp.json()
                df_live = pd.DataFrame(raw["data"])
                df_live["Date"] = pd.to_datetime(df_live["Date"])
                logger.info("Live data preview: %d rows.", len(df_live))

                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(
                    x=df_live["Date"], y=df_live["Volume"],
                    mode="lines", name="FDX Daily Volume",
                    line=dict(color="#34d399", width=2),
                    fill="tozeroy", fillcolor="rgba(52,211,153,0.08)",
                ))
                fig2.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
                    title=dict(text="Live FDX Market Volume (Last 45 Days)",
                               font=dict(color="#e2e8f0")),
                    xaxis=dict(gridcolor="#1e293b"),
                    yaxis=dict(gridcolor="#1e293b", title="Volume"),
                    margin=dict(l=0, r=0, t=50, b=0),
                )
                st.plotly_chart(fig2, use_container_width=True)
                st.caption(f"Fetched {raw['days_returned']} calendar days of FDX data")

            except Exception as exc:
                logger.error("Live data fetch failed: %s", exc)
                st.error(f"Could not fetch live data: {exc}")

    else:
        st.info("Select a forecast horizon on the left and click **Generate Forecast**.")
