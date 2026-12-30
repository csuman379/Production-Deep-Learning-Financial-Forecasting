# Production Deep Learning: Financial Time-Series Forecasting

[![CI](https://github.com/csuman379/Production-Deep-Learning-Financial-Forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/csuman379/Production-Deep-Learning-Financial-Forecasting/actions/workflows/ci.yml)

An end-to-end, leak-free **cross-sectional probabilistic excess-return forecasting** system built with PyTorch, LightGBM, MLflow/DVC, ONNX Runtime, FastAPI, and Docker — engineered for reproducible local Windows development and free Colab/Kaggle GPU training.

---

## Architecture

```mermaid
flowchart LR
    A["Market Data (yfinance / Synthetic)"] --> B["Validation Gates (schema, gaps, OHLC, outliers)"]
    B --> C["Causal Feature Pipeline (44 features; SPY bench)"]
    C --> D["Purged & Embargoed Split + Train-Only FoldScaler"]
    D --> E1["Baselines (Zero, Ridge, LightGBM)"]
    D --> E2["PyTorch Causal TCN (RevIN + Monotonic Quantiles)"]
    E1 --> F["Evaluation, Calibration & Top-10 Error Analysis"]
    E2 --> F
    E2 --> G["MLflow Tracking + DVC DAG"]
    E2 --> H["ONNX Export & Numerical Parity Check"]
    H --> I["FastAPI (/health, /ready, /predict, /predict_batch) + Multi-Stage Docker"]
    F --> J["Drift Monitoring (PSI, KS, Rolling IC Decay)"]
```

---

## Problem & Approach

Instead of the flawed textbook task of *"predict tomorrow's raw close price"* (where echoing yesterday's close scores a deceptive R² > 0.98), this project forecasts **5-day forward volatility-scaled benchmark-excess log-return quantiles (`q ∈ {0.1, 0.5, 0.9}`)** across 25 liquid cross-asset ETFs (`SPY` as benchmark, excluded from tradable targets):

$$y_{i,t}^{(h)} = \frac{\ln(P_{i,t+h}/P_{i,t}) - \ln(B_{t+h}/B_t)}{\sigma_{i,t}\sqrt{h}}$$

* **Strict leakage prevention:** Purged & embargoed chronological/walk-forward CV (`PurgedWalkForwardSplitter`, `chronological_split_masks`), train-fold-only winsorization & robust median/MAD scaling (`FoldScaler`), and automated **future-perturbation unit tests** on both the feature pipeline and the neural network backbone.
* **Causal PyTorch TCN:** Dilated left-padded convolutions (`_CausalConv1d`), strictly causal per-timestep `_ChannelLayerNorm`, optional `RevIN` instance normalization, ticker embeddings, Kaiming/Xavier initialization, dropout, and a **non-crossing monotonic quantile head** (`q10 ≤ q50 ≤ q90` by construction).
* **Execution-honest evaluation:** Evaluates Pinball loss, CRPS, RMSE, OOS R², empirical quantile calibration, Rank IC/ICIR with **Newey-West HAC t-stats**, Deflated Sharpe Ratio (DSR), `t+1` open-execution net-of-cost backtests, and confidence-bucketed error analysis.
* **Production parity:** Self-contained model bundles (`best.pt` / `model.onnx` + `scaler.json` + `config.json`) shared across offline evaluation, ONNX Runtime parity verification (`max_abs_diff < 1e-4`), and FastAPI serving with `torch.inference_mode()` and wide-interval fallback flags.

---

## Held-Out Test Results *(Synthetic 2-Epoch Smoke-Test Placeholder)*

> **Important:** The numbers below come from a **2-epoch CPU smoke test on synthetic ETF data** (`25 tickers × 900 days`, 44 causal features, 3,000 held-out test rows) generated strictly to verify zero train/eval skew and pipeline integrity. They are **placeholders** until full multi-epoch GPU training is run on real daily ETF OHLCV data.

| Model | Pinball ↓ | RMSE ↓ | OOS R² ↑ | CRPS ↓ | Cov(80%) | q10 Calib | q50 Calib | q90 Calib | Rank IC ↑ | NW t-stat | Dir Hit Rate | Dir PR-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zero` *(random walk)* | 0.1889 | 0.7705 | -0.0025 | 0.3778 | 0.839 | 0.067 | 0.476 | 0.906 | 0.0000 | 0.00 | 0.486 | 0.514 |
| `ridge` | 0.1903 | 0.7753 | -0.0148 | 0.3805 | 0.831 | 0.067 | 0.473 | 0.898 | -0.0007 | -0.02 | 0.508 | 0.511 |
| `lgbm` | **0.1845** | 0.7706 | -0.0026 | **0.3691** | 0.780 | 0.101 | 0.475 | 0.881 | **0.0087** | 0.29 | 0.481 | **0.517** |
| `tcn` *(2-ep CPU)* | 0.1932 | 0.7868 | -0.0453 | 0.3865 | 0.845 | 0.080 | 0.560 | 0.925 | -0.0213 | -0.80 | 0.504 | 0.510 |

*(Note: Checkpoint reload evaluation in `evaluate.py` matched `train.py` bit-for-bit: `0.19323` pinball, `0.78684` RMSE, `-0.0213` Rank IC. On real tabular daily returns, LightGBM is intentionally a tough benchmark — TCN must beat or diversify it out-of-sample to earn production complexity.)*

---

## Engineering Decisions & Trade-offs

* **Caught & fixed a real neural causality leak:** `nn.GroupNorm(num_groups=1, ...)` in TCN residual blocks leaked future timesteps via sequence-wide mean/variance (`test_tcn_causality.py` caught 480/480 mismatched elements). Replaced with per-timestep `_ChannelLayerNorm` normalizing strictly across channels `C`.
* **Root-anchored `.gitignore`:** Using `/data/` and `/artifacts/` instead of unanchored `data/` keeps `src/fin_forecast/data/` tracked in Git and checked by Ruff/mypy.
* **Benchmark target isolation:** `SPY` stays present for causal benchmark regime/beta features and `bench_next_open_ret`, but its `target` is masked to `NaN` so models never waste capacity fitting identically-zero excess returns.
* **CI-enforced quality gates:** GitHub Actions runs `ruff`, strict `mypy` (with full `torch`/`lightgbm` stubs), and all **19 pytest tests** (feature causality, TCN causality, embargoed splits, scaler isolation, metrics/DSR, ONNX parity, API contract, and training reproducibility).
* **T4/P100-aware AMP & checkpointing:** `torch.cuda.is_bf16_supported()` auto-selects `bf16` on Ampere+ vs. `fp16` + `GradScaler` on free Colab/Kaggle T4/P100 GPUs and `fp32` on CPU. Epoch-level `last.pt` stores optimizer, scheduler, scaler, and all RNG states for preemption recovery.
* **Confidence-aware serving:** FastAPI validates strict Pydantic matrices (rejecting ragged/blank/NaN inputs with `422`), uses `torch.inference_mode()` (or ONNX Runtime CPU), and flags `low_confidence: true` (`fallback_reason: "wide_quantile_interval"`) whenever `q90 - q10` exceeds `UNCERTAINTY_WIDTH_THRESHOLD`.

---

## Quickstart

### 1. Local Development (Windows PowerShell)

```powershell
# Setup environment (CPU-only PyTorch keeps local installs lightweight)
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[lgbm,serve,dev]"

# Verify code quality & all tests
ruff check src scripts tests deployment
mypy src/fin_forecast
pytest -v

# Quick 2-epoch offline CPU smoke test (synthetic data)
python -m fin_forecast.training.train --config configs/config.yaml --synthetic --epochs 2 --device cpu
python -m fin_forecast.training.evaluate --config configs/config.yaml --synthetic --compare-baselines
```

For real ETF market data and walk-forward CV:
```powershell
pip install -e ".[data,tracking]"
python scripts/download_data.py --config configs/base.yaml
python scripts/build_features.py --config configs/base.yaml
python scripts/train.py --config configs/base.yaml --model lgbm
python -m fin_forecast.training.train --config configs/config.yaml
python -m fin_forecast.training.evaluate --config configs/config.yaml --compare-baselines
python scripts/export_onnx.py --config configs/base.yaml --bundle-dir artifacts/models/tcn_standalone
```

*(See [dvc.yaml](dvc.yaml) to reproduce the full DAG with `dvc repro`.)*

### 2. Docker Serving (`deployment/Dockerfile`)

```bash
# Build slim multi-stage, non-root serving image (cached third-party wheel layer)
docker build -f deployment/Dockerfile -t fin-forecast-api:latest .

# Run API mounting an exported ONNX or PyTorch bundle
docker run --rm -p 8000:8000 \
  -v "$(pwd)/artifacts/bundles:/app/artifacts/bundles:ro" \
  -e MODEL_BUNDLE_DIR=/app/artifacts/bundles/tcn_latest \
  -e UNCERTAINTY_WIDTH_THRESHOLD=3.0 \
  fin-forecast-api:latest

# Or launch API + optional MLflow server via Compose
docker compose -f deployment/docker/docker-compose.yml up --build
```

Endpoints: `GET /health`, `GET /ready`, `POST /predict` (single asset with uncertainty fallback flag), `POST /predict_batch`.

### 3. Streamlit Forecast Dashboard (`app_ui.py`)

```powershell
pip install -e ".[ui]"
streamlit run app_ui.py
```

*(Supports live FastAPI mode and an offline **Demo / Fallback Mode** toggle in the sidebar.)*

### 4. Free Cloud GPUs (Colab / Kaggle)

Keep logic in Git and use the 5-cell thin launcher in [notebooks/README.md](notebooks/README.md) — **do not overwrite Colab/Kaggle's pre-installed CUDA `torch`**. Run `pip install -e ".[data,lgbm,tracking]"`, pass `--resume-from` to recover from disconnects, and prefer Kaggle *"Save & Run All"* for uninterrupted background walk-forward runs.

---

## Repository Structure

```text
configs/                  # Centralized YAML (config.yaml, base.yaml, models/, data/, features/, train/)
dvc.yaml                  # Reproducible end-to-end pipeline DAG
src/fin_forecast/
  data/                   # Ingestion, Parquet I/O, validation, purged CV splits, PyTorch DataLoaders
  features/               # Causal transforms, cross-sectional ops, target labeling, FoldScaler
  models/                 # Zero/Ridge/LightGBM baselines, causal TCN, RevIN, pinball losses
  training/               # TorchTrainer (AMP/resume), standalone train.py, evaluate.py, MLflow tracker
  evaluation/             # Metrics (IC/NW t-stat/CRPS/PR-AUC), PSR/DSR, backtester, plots, reports
  inference/              # ONNX export/parity, ForecastPredictor (inference_mode), batch scoring
  monitoring/             # PSI/KS feature drift & rolling Rank IC decay
deployment/
  Dockerfile              # Multi-stage slim non-root serving image with wheel caching
  api/                    # FastAPI server (/health, /ready, /predict, /predict_batch) & Pydantic schemas
  docker/                 # docker-compose.yml (API + MLflow profile)
  batch/                  # Nightly GitHub Actions scoring workflow template
scripts/                  # Thin CLI entrypoints (download, features, walk-forward train, eval, export)
tests/                    # Causality, purged CV, scaler, metrics, TCN, train, eval, ONNX parity, API tests
notebooks/                # Thin Colab/Kaggle GPU launcher instructions
```

---

## Limitations & Next Steps

* **Synthetic placeholders vs. real data:** Current README metrics reflect a 2-epoch CPU smoke run; full GPU experiments on 2010–2026 daily ETFs (and sensitivity sweeps across 0–25 bps transaction costs) are the next benchmark milestone.
* **Free data caveats:** `yfinance` adjusted bars work well for long-lived ETFs, but extending to single-name equities requires point-in-time constituent lists to avoid survivorship bias and vendor corporate-action validation.
* **Planned upgrades:** Add `PatchTST` / `iTransformer` alongside `TCN`, run Optuna sweeps logged to DagsHub MLflow with Deflated Sharpe Ratio multiple-testing adjustment, switch ONNX export from `dynamic_axes` to `dynamic_shapes` (silencing PyTorch deprecation warnings), and add live broker/paper-trading telemetry with calibrated `UNCERTAINTY_WIDTH_THRESHOLD` from validation interval quantiles.
