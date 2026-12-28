# Financial Time-Series Forecasting (PyTorch + MLOps)

End-to-end, leak-free **cross-sectional probabilistic excess-return forecasting** pipeline designed for local Windows development and free Colab/Kaggle GPU training.

## Defaults
- **Universe:** 25 liquid cross-asset ETFs (US equities/sectors, international, bonds, commodities, credit, REITs, USD), daily adjusted OHLCV, benchmark `SPY`.
- **Target:** Forward `h = 5` trading-day volatility-scaled excess log-return quantiles `q in {0.1, 0.5, 0.9}` (plus optional triple-barrier classification helper).
- **Benchmark ladder:** `zero` (random walk + empirical residuals) → `ridge` → `lgbm` (quantile GBDT) → `tcn` (PyTorch causal dilated TCN with RevIN and monotonic quantile head).
- **Validation:** Purged & embargoed walk-forward CV with train-fold-only robust scaling (`FoldScaler`) and automated future-perturbation causality tests.

## Quickstart (Local Windows PowerShell)

```powershell
# 1. Create venv & install core + dev + optional LightGBM/serving deps
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[lgbm,serve,dev]"

# Optional: lightweight CPU-only PyTorch for local TCN/ONNX testing
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2. Run unit, causality, and synthetic end-to-end tests
pytest

# 3. Smoke-test full pipeline offline with synthetic ETF data
python scripts/download_data.py --config configs/base.yaml --synthetic
python scripts/build_features.py --config configs/base.yaml
python scripts/train.py --config configs/base.yaml --model zero
python scripts/train.py --config configs/base.yaml --model ridge
python scripts/evaluate.py --config configs/base.yaml --models zero ridge
```

## Real Market Data + Cloud GPU Training (Colab / Kaggle)

1. Locally or in the cloud, pull real ETF OHLCV (requires `pip install -e ".[data]"`):
   ```bash
   python scripts/download_data.py --config configs/base.yaml
   python scripts/build_features.py --config configs/base.yaml
   ```
2. On Colab/Kaggle, use the thin launcher snippet in [notebooks/README.md](notebooks/README.md) so you keep **Colab/Kaggle's pre-installed CUDA PyTorch** and write resumeable checkpoints (`last.pt` / `best.pt`) to durable storage.
3. Export the best TCN fold to ONNX and verify PyTorch vs. ONNX parity + CPU latency:
   ```bash
   python scripts/export_onnx.py --config configs/base.yaml --bundle-dir artifacts/models/tcn/fold_00
   ```
4. Serve locally with FastAPI:
   ```bash
   $env:MODEL_BUNDLE_DIR="artifacts/bundles/tcn_latest"
   uvicorn deployment.api.app:app --host 0.0.0.0 --port 8000
   ```

## Repository Layout
- `configs/` — YAML hyperparameters for data, features, models, walk-forward CV, backtest costs, and serving.
- `src/fin_forecast/` — reusable library (`data`, `features`, `models`, `training`, `evaluation`, `inference`, `monitoring`, `utils`).
- `scripts/` — thin CLI entrypoints (`download_data.py`, `build_features.py`, `train.py`, `evaluate.py`, `export_onnx.py`).
- `tests/` — causality leakage tests, embargo split tests, scaler isolation, metrics, TCN causality, end-to-end synthetic smoke, ONNX parity, API contract.
- `deployment/` — FastAPI server, multi-stage CPU Dockerfile, Compose stack, and nightly batch scoring workflow template.
