"""Minimal dark-mode Streamlit dashboard for the FastAPI Financial Forecasting service.

Usage:
    pip install -e ".[ui]"
    streamlit run app_ui.py
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import plotly.graph_objects as go
import requests
import streamlit as st

DEFAULT_API_URL = "http://127.0.0.1:8000"
TICKERS = ["EEM", "QQQ", "IWM", "TLT", "GLD", "XLK", "XLF", "XLE", "XLV", "DIA", "VNQ"]
FORECAST_HORIZON_DAYS = 5
DEMO_WIDTH_THRESHOLD = 3.0


def _ticker_seed(ticker: str) -> int:
    digest = hashlib.sha256(ticker.encode("utf-8")).hexdigest()[:8]
    return int(digest, 16)


def _generate_demo_forecast(ticker: str, simulate_wide_interval: bool) -> dict[str, Any]:
    """Generate deterministic realistic synthetic forecast output for offline UI preview."""
    rng = np.random.default_rng(_ticker_seed(ticker))
    q50 = float(rng.normal(0.08, 0.35))
    half_width = float(rng.uniform(1.75, 2.25)) if simulate_wide_interval else float(rng.uniform(0.85, 1.30))
    q10 = q50 - half_width
    q90 = q50 + half_width
    width = max(0.0, q90 - q10)
    low_confidence = width > DEMO_WIDTH_THRESHOLD
    signal = float(np.clip(q50 / max(width, 0.1), -5.0, 5.0))
    return {
        "backend": "demo-synthetic",
        "model_name": "tcn (demo)",
        "inference_ms": None,
        "prediction": {
            "ticker": ticker,
            "quantiles": {
                "q10": round(q10, 4),
                "q50": round(q50, 4),
                "q90": round(q90, 4),
            },
            "signal": round(signal, 4),
            "interval_width": round(width, 4),
            "low_confidence": low_confidence,
            "fallback_reason": "wide_quantile_interval" if low_confidence else None,
        },
    }


def _build_synthetic_window(ticker: str, lookback: int, num_features: int) -> list[list[float]]:
    rng = np.random.default_rng(_ticker_seed(ticker))
    window = rng.normal(0.0, 0.75, size=(lookback, num_features)).astype(np.float32)
    return [[round(float(v), 5) for v in row] for row in window]


def _check_api_ready(base_url: str) -> tuple[bool, dict[str, Any], str | None]:
    url = f"{base_url.rstrip('/')}/ready"
    try:
        resp = requests.get(url, timeout=2.0)
        if resp.status_code == 200:
            return True, dict(resp.json()), None
        return False, {}, f"API responded HTTP {resp.status_code} at /ready (model bundle not loaded?)."
    except requests.RequestException as exc:
        return False, {}, f"Could not reach API at {base_url}: {exc}"


def _call_predict_api(
    base_url: str,
    ticker: str,
    lookback: int,
    num_features: int,
) -> tuple[dict[str, Any], float | None]:
    url = f"{base_url.rstrip('/')}/predict"
    payload = {
        "ticker": ticker,
        "features": _build_synthetic_window(ticker, lookback, num_features),
    }
    resp = requests.post(url, json=payload, timeout=10.0)
    resp.raise_for_status()
    header_ms = resp.headers.get("X-Inference-Ms")
    latency_ms = float(header_ms) if header_ms is not None else resp.json().get("inference_ms")
    return dict(resp.json()), latency_ms


def _build_forecast_chart(ticker: str, q10: float, q50: float, q90: float, low_confidence: bool) -> go.Figure:
    """Plot recent context plus forecast median (q50) and shaded 80% uncertainty band (q10-q90)."""
    rng = np.random.default_rng(_ticker_seed(ticker) + 7)
    hist_steps = np.arange(-20, 1)
    hist_vals = np.cumsum(rng.normal(0.0, 0.12, size=len(hist_steps)))
    hist_vals = hist_vals - hist_vals[-1]  # Anchor realized excess return cleanly at 0.0 on day t

    fut_steps = np.arange(0, FORECAST_HORIZON_DAYS + 1)
    frac = np.sqrt(fut_steps / float(FORECAST_HORIZON_DAYS))
    band_q50 = q50 * (fut_steps / float(FORECAST_HORIZON_DAYS))
    band_q10 = q10 * frac
    band_q90 = q90 * frac

    accent = "#F59E0B" if low_confidence else "#38BDF8"
    fill_color = "rgba(245, 158, 11, 0.20)" if low_confidence else "rgba(56, 189, 248, 0.20)"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_steps,
            y=hist_vals,
            mode="lines",
            name="Recent Context (t-20..t)",
            line={"color": "#94A3B8", "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([fut_steps, fut_steps[::-1]]),
            y=np.concatenate([band_q90, band_q10[::-1]]),
            fill="toself",
            fillcolor=fill_color,
            line={"color": "rgba(0,0,0,0)"},
            hoverinfo="skip",
            name="80% Uncertainty Band (q10–q90)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fut_steps,
            y=band_q50,
            mode="lines+markers",
            name="Forecast Median (q50)",
            line={"color": accent, "width": 3},
            marker={"size": 7},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[FORECAST_HORIZON_DAYS],
            y=[q90],
            mode="markers",
            name=f"q90 ({q90:+.3f})",
            marker={"color": "#22C55E", "size": 9, "symbol": "triangle-up"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[FORECAST_HORIZON_DAYS],
            y=[q10],
            mode="markers",
            name=f"q10 ({q10:+.3f})",
            marker={"color": "#EF4444", "size": 9, "symbol": "triangle-down"},
        )
    )

    fig.add_hline(y=0.0, line_dash="dot", line_color="#475569")
    fig.add_vline(x=0, line_dash="dash", line_color="#64748B", annotation_text="Anchor (t)")
    fig.update_layout(
        template="plotly_dark",
        title=f"{ticker} — {FORECAST_HORIZON_DAYS}-Day Vol-Scaled Excess Return Forecast",
        xaxis_title="Trading Days Relative to Forecast Anchor (t)",
        yaxis_title="Vol-Scaled Excess Log-Return (σ units)",
        hovermode="x unified",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#111827",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
        margin={"l": 48, "r": 24, "t": 72, "b": 48},
        height=440,
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Financial Time-Series Forecast Dashboard",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        .stApp { background-color: #0E1117; color: #F1F5F9; }
        div[data-testid="stMetric"] {
            background-color: #161B26;
            border: 1px solid #263042;
            border-radius: 10px;
            padding: 12px 16px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Financial Time-Series Forecasting Dashboard")
    st.caption(
        "Quantile excess-return forecasts (q10 / q50 / q90) from the causal PyTorch TCN "
        "served via FastAPI + ONNX Runtime."
    )

    with st.sidebar:
        st.header("Controls")
        ticker = st.selectbox("Ticker", options=TICKERS, index=0)
        api_url = st.text_input("API Base URL", value=DEFAULT_API_URL)
        demo_mode = st.toggle(
            "Demo / Fallback Mode",
            value=False,
            help="Preview the dashboard with deterministic synthetic forecasts when FastAPI is offline.",
        )
        simulate_wide = st.checkbox(
            "Simulate Wide Interval (Demo Alert)",
            value=False,
            disabled=not demo_mode,
        )

    result: dict[str, Any] | None = None
    latency_ms: float | None = None

    if demo_mode:
        st.sidebar.info("Demo Mode active — displaying deterministic synthetic data.")
        result = _generate_demo_forecast(ticker, simulate_wide_interval=simulate_wide)
    else:
        is_ready, ready_meta, err_msg = _check_api_ready(api_url)
        if not is_ready:
            st.error(
                f"{err_msg}\n\nStart the FastAPI server (`uvicorn deployment.api.app:app --port 8000`) "
                "or enable **Demo / Fallback Mode** in the sidebar to preview offline."
            )
            st.stop()

        lookback = int(ready_meta.get("lookback") or 60)
        num_features = int(ready_meta.get("num_features") or 44)
        st.sidebar.success(
            f"API Ready · `{ready_meta.get('backend')}` · `{ready_meta.get('model_name')}` "
            f"({lookback}×{num_features})"
        )
        try:
            result, latency_ms = _call_predict_api(api_url, ticker, lookback, num_features)
        except requests.RequestException as exc:
            st.error(f"Prediction request failed: {exc}")
            st.stop()

    pred = result["prediction"]
    quantiles = pred["quantiles"]
    q10 = float(quantiles.get("q10", 0.0))
    q50 = float(quantiles.get("q50", 0.0))
    q90 = float(quantiles.get("q90", 0.0))
    interval_width = float(pred.get("interval_width", max(0.0, q90 - q10)))
    low_confidence = bool(pred.get("low_confidence", False))
    fallback_reason = pred.get("fallback_reason")

    if low_confidence:
        st.warning(
            f"**LOW CONFIDENCE WARNING** — `fallback_reason: {fallback_reason or 'wide_quantile_interval'}`. "
            f"Predicted 80% interval width (`{interval_width:.3f}`) exceeds the configured safety threshold; "
            "treat directional signal conservatively.",
            icon="⚠️",
        )
    else:
        st.success(
            f"Confidence Check Passed · Model: `{result.get('model_name')}` · "
            f"Backend: `{result.get('backend')}` · Signal: `{pred.get('signal', 0.0):+.3f}`"
        )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Median Return (q50)", f"{q50:+.4f}")
    c2.metric("Lower 80% (q10)", f"{q10:+.4f}")
    c3.metric("Upper 80% (q90)", f"{q90:+.4f}")
    c4.metric("Interval Width (q90 - q10)", f"{interval_width:.4f}")
    c5.metric(
        "Inference Latency",
        f"{latency_ms:.2f} ms" if latency_ms is not None else "Demo Mode",
    )

    fig = _build_forecast_chart(ticker, q10, q50, q90, low_confidence)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("API Response Payload"):
        st.json(result)


if __name__ == "__main__":
    main()
