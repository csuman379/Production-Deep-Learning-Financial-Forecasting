"""Markdown and JSON tearsheet generation across models and baselines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_comparison_report(
    results: dict[str, dict[str, Any]],
    output_dir: Path,
    report_name: str = "model_comparison",
) -> tuple[Path, Path]:
    """Write structured JSON and readable Markdown summary comparing models."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{report_name}.json"
    md_path = output_dir / f"{report_name}.md"

    json_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")

    lines = [
        "# Model Comparison Tearsheet",
        "",
        "| Model | RMSE | OOS R² | Pinball | CRPS | Cov(80%) | Rank IC | ICIR | NW t-stat | Net Sharpe (5bps) | DSR (5bps) | Max DD (5bps) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model_name, payload in results.items():
        m = payload.get("forecast_metrics", {})
        bt = payload.get("backtest", {})
        bt5 = bt.get("5bps") or (next(iter(bt.values())) if bt else {})
        lines.append(
            f"| `{model_name}` "
            f"| {m.get('rmse', 0.0):.4f} "
            f"| {m.get('oos_r2', 0.0):.4f} "
            f"| {m.get('pinball_loss', 0.0):.4f} "
            f"| {m.get('approx_crps', 0.0):.4f} "
            f"| {m.get('coverage_outer', 0.0):.3f} "
            f"| {m.get('rank_ic_mean', 0.0):.4f} "
            f"| {m.get('rank_icir', 0.0):.3f} "
            f"| {m.get('rank_ic_nw_tstat', 0.0):.2f} "
            f"| {bt5.get('sharpe', 0.0):.2f} "
            f"| {bt5.get('dsr', 0.0):.2f} "
            f"| {bt5.get('max_drawdown', 0.0):.3f} |"
        )
    lines.append("")
    lines.append("## Regime Rank IC")
    lines.append("")
    lines.append("| Model | Low Vol | Mid Vol | High Vol |")
    lines.append("| :--- | ---: | ---: | ---: |")
    for model_name, payload in results.items():
        reg = payload.get("regime_metrics", {})
        lines.append(
            f"| `{model_name}` "
            f"| {reg.get('rank_ic_low_vol', 0.0):.4f} "
            f"| {reg.get('rank_ic_mid_vol', 0.0):.4f} "
            f"| {reg.get('rank_ic_high_vol', 0.0):.4f} |"
        )
    lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def write_baseline_vs_tcn_report(
    results: dict[str, dict[str, Any]],
    output_dir: Path,
    report_name: str = "baseline_vs_tcn",
) -> tuple[Path, Path]:
    """Write held-out test comparison Markdown table and JSON (baselines vs. TCN)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{report_name}.json"
    md_path = output_dir / f"{report_name}.md"
    json_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")

    lines = [
        "# Held-Out Test Comparison: Baselines vs. TCN",
        "",
        "| Model | Pinball | RMSE | OOS R² | CRPS | Cov(80%) | q10 Calib | q50 Calib | q90 Calib | Rank IC | NW t-stat | Dir Hit Rate | Dir PR-AUC |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model_name, payload in results.items():
        m = payload.get("metrics", {})
        cal = {round(float(r["nominal"]), 2): float(r["empirical"]) for r in payload.get("calibration", [])}
        q10_c = f"{cal[0.1]:.3f}" if 0.1 in cal else "-"
        q50_c = f"{cal[0.5]:.3f}" if 0.5 in cal else "-"
        q90_c = f"{cal[0.9]:.3f}" if 0.9 in cal else "-"
        lines.append(
            f"| `{model_name}` "
            f"| {m.get('pinball_loss', 0.0):.4f} "
            f"| {m.get('rmse', 0.0):.4f} "
            f"| {m.get('oos_r2', 0.0):.4f} "
            f"| {m.get('approx_crps', 0.0):.4f} "
            f"| {m.get('coverage_outer', 0.0):.3f} "
            f"| {q10_c} "
            f"| {q50_c} "
            f"| {q90_c} "
            f"| {m.get('rank_ic_mean', 0.0):.4f} "
            f"| {m.get('rank_ic_nw_tstat', 0.0):.2f} "
            f"| {m.get('hit_rate_sign', 0.0):.3f} "
            f"| {m.get('dir_pr_auc', 0.0):.3f} |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path
