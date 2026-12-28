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
