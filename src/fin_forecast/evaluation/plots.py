"""Headless diagnostic plot generation (training curves, calibration, residual errors)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def _import_pyplot() -> Any | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except ImportError:
        logger.warning("matplotlib not installed; skipping plot generation.")
        return None


def plot_training_curves(
    history: Sequence[dict[str, float]],
    output_path: str | Path,
) -> Path | None:
    """Save 2-panel loss/RMSE/LR training curves PNG."""
    plt = _import_pyplot()
    if plt is None or not history:
        return None

    epochs = [int(h["epoch"]) + 1 for h in history]
    train_loss = [float(h["train_loss"]) for h in history]
    val_loss = [float(h["val_pinball"]) for h in history]
    val_rmse = [float(h.get("val_rmse", float("nan"))) for h in history]
    lrs = [float(h["lr"]) for h in history]
    best_idx = int(np.argmin(val_loss))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, train_loss, marker="o", label="Train Pinball")
    axes[0].plot(epochs, val_loss, marker="s", label="Val Pinball")
    axes[0].axvline(epochs[best_idx], linestyle="--", alpha=0.6, label=f"Best Epoch ({epochs[best_idx]})")
    axes[0].set_title("Pinball Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, val_rmse, marker="o", color="tab:green", label="Val RMSE")
    axes[1].set_title("Validation RMSE & Learning Rate")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val RMSE", color="tab:green")
    axes[1].grid(True, alpha=0.3)

    ax_lr = axes[1].twinx()
    ax_lr.plot(epochs, lrs, linestyle="--", color="tab:orange", label="LR")
    ax_lr.set_ylabel("Learning Rate", color="tab:orange")

    fig.tight_layout()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def plot_quantile_calibration(
    calibration_rows: Sequence[dict[str, float]],
    output_path: str | Path,
) -> Path | None:
    """Save quantile reliability diagram comparing nominal vs. empirical coverage."""
    plt = _import_pyplot()
    if plt is None or not calibration_rows:
        return None

    nominal = [float(r["nominal"]) for r in calibration_rows]
    empirical = [float(r["empirical"]) for r in calibration_rows]

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="gray", label="Ideal Calibration")
    ax.plot(nominal, empirical, marker="o", linewidth=2, color="tab:blue", label="Model Empirical")
    for nom, emp in zip(nominal, empirical, strict=True):
        ax.annotate(f"{emp:.3f}", (nom, emp), textcoords="offset points", xytext=(0, 8), ha="center")
    ax.set_title("Quantile Calibration Curve (Test Set)")
    ax.set_xlabel("Nominal Quantile")
    ax.set_ylabel("Empirical P(y <= q_hat)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def plot_error_distribution(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str | Path,
) -> Path | None:
    """Save residual distribution histogram and predicted-vs-actual scatter PNG."""
    plt = _import_pyplot()
    if plt is None or len(y_true) == 0:
        return None

    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    resid = yt - yp

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(resid, bins=40, color="tab:blue", alpha=0.8, edgecolor="white")
    axes[0].axvline(0.0, color="tab:red", linestyle="--")
    axes[0].set_title(f"Test Residuals (mean={np.mean(resid):.3f}, std={np.std(resid):.3f})")
    axes[0].set_xlabel("y_true - y_pred (vol-scaled return)")
    axes[0].set_ylabel("Count")
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(yp, yt, alpha=0.25, s=12, color="tab:purple")
    lo = float(min(np.min(yp), np.min(yt)))
    hi = float(max(np.max(yp), np.max(yt)))
    axes[1].plot([lo, hi], [lo, hi], linestyle="--", color="gray")
    axes[1].set_title("Predicted Median vs. Actual")
    axes[1].set_xlabel("Predicted q50")
    axes[1].set_ylabel("Actual Target")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target
