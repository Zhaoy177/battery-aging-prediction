#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd


WORKSPACE = Path(__file__).resolve().parents[1]
JOBS_DIR = WORKSPACE / "product" / "jobs"
OUT_DIR = WORKSPACE / "product" / "output" / "task2_time_llm_ablation"
SCENARIO_RE = re.compile(r"^task2_sparse(24|45|60)_(k2e|k2p|panb)_soc(50|100)$")


@dataclass(frozen=True)
class VariantSpec:
    key: str
    label: str


VARIANTS: List[VariantSpec] = [
    VariantSpec("baseline_only", "Baseline only"),
    VariantSpec("time_llm_only", "Time-LLM only"),
    VariantSpec("time_llm_plus_baseline", "Time-LLM + baseline"),
]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def dataframe_to_markdown(df: pd.DataFrame, float_fmt: str = "{:.6f}") -> str:
    headers = list(df.columns)
    rows: List[List[str]] = []
    for _, row in df.iterrows():
        vals: List[str] = []
        for col in headers:
            val = row[col]
            if isinstance(val, (float, np.floating)):
                vals.append(float_fmt.format(float(val)))
            else:
                vals.append(str(val))
        rows.append(vals)
    table = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for vals in rows:
        table.append("| " + " | ".join(vals) + " |")
    return "\n".join(table)


def first_crossing_time(t: Sequence[float], y: Sequence[float], threshold: float = 0.90) -> Optional[float]:
    tt = np.asarray(t, dtype=float)
    yy = np.asarray(y, dtype=float)
    if len(tt) == 0 or len(yy) == 0:
        return None
    idx = np.where(yy <= threshold)[0]
    if len(idx) == 0:
        if len(tt) < 2:
            return None
        y1, y2 = yy[-2], yy[-1]
        t1, t2 = tt[-2], tt[-1]
        slope = (y2 - y1) / max(t2 - t1, 1e-9)
        if slope >= -1e-9:
            return None
        return float(t2 + (threshold - y2) / slope)
    i = int(idx[0])
    if i == 0:
        return float(tt[0])
    y1, y2 = yy[i - 1], yy[i]
    t1, t2 = tt[i - 1], tt[i]
    if y2 == y1:
        return float(t2)
    alpha = (threshold - y1) / (y2 - y1)
    return float(t1 + alpha * (t2 - t1))


def robust_rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    n = min(len(yt), len(yp))
    if n == 0:
        return math.nan
    diff = yt[:n] - yp[:n]
    return float(np.sqrt(np.mean(diff * diff)))


def robust_mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    n = min(len(yt), len(yp))
    if n == 0:
        return math.nan
    return float(np.mean(np.abs(yt[:n] - yp[:n])))


def build_eol_error_days(
    hist_t: Sequence[float],
    fut_t: Sequence[float],
    hist_true: Sequence[float],
    true_y: Sequence[float],
    pred_y: Sequence[float],
    threshold: float = 0.90,
) -> Optional[float]:
    if not hist_t or not fut_t or not hist_true or not true_y or not pred_y:
        return None
    t_all = [float(x) for x in hist_t] + [float(x) for x in fut_t]
    true_all = [float(x) for x in hist_true] + [float(x) for x in true_y]
    pred_all = [float(x) for x in hist_true] + [float(x) for x in pred_y]
    true_t = first_crossing_time(t_all, true_all, threshold=threshold)
    pred_t = first_crossing_time(t_all, pred_all, threshold=threshold)
    if true_t is None or pred_t is None:
        return None
    return float(abs(pred_t - true_t))


def iter_task2_scenarios() -> Iterable[Path]:
    for path in sorted(JOBS_DIR.iterdir()):
        if path.is_dir() and SCENARIO_RE.match(path.name):
            yield path


def compute_variant_metrics_for_forecast(forecast_fp: Path) -> Dict[str, Dict[str, float]]:
    with open(forecast_fp, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    rows_by_variant: Dict[str, List[Dict[str, float]]] = {variant.key: [] for variant in VARIANTS}
    for cell_id, rec in payload.items():
        hist_t = rec.get("hist_t", [])
        fut_t = rec.get("fut_t", [])
        hist_true = rec.get("hist_true", [])
        true_y = rec.get("true_y", [])
        baseline_y = rec.get("baseline_y", [])
        pred_y_model = rec.get("pred_y_model", [])
        pred_y = rec.get("pred_y", [])

        variants_data = {
            "baseline_only": baseline_y,
            "time_llm_only": pred_y_model,
            "time_llm_plus_baseline": pred_y,
        }
        for variant_key, variant_pred in variants_data.items():
            rmse = robust_rmse(true_y, variant_pred)
            mae = robust_mae(true_y, variant_pred)
            eol_err = build_eol_error_days(hist_t, fut_t, hist_true, true_y, variant_pred, threshold=0.90)
            rows_by_variant[variant_key].append(
                {
                    "cell_id": str(cell_id),
                    "rmse": rmse,
                    "mae": mae,
                    "eol90_mae_days": eol_err,
                }
            )

    metrics: Dict[str, Dict[str, float]] = {}
    for variant in VARIANTS:
        df = pd.DataFrame(rows_by_variant[variant.key])
        metrics[variant.key] = {
            "n_cells": int(len(df)),
            "rmse": float(df["rmse"].mean()) if len(df) else math.nan,
            "mae": float(df["mae"].mean()) if len(df) else math.nan,
            "eol90_mae_days": float(df["eol90_mae_days"].dropna().mean()) if len(df["eol90_mae_days"].dropna()) else math.nan,
            "n_eol_cells": int(df["eol90_mae_days"].notna().sum()) if len(df) else 0,
        }
    return metrics


def main() -> None:
    ensure_dir(OUT_DIR)
    scenario_rows: List[Dict[str, object]] = []

    for scenario_dir in iter_task2_scenarios():
        time_llm_dir = scenario_dir / "runs" / scenario_dir.name / "time_llm_baseline_run"
        forecast_candidates = list(time_llm_dir.glob("forecast_*.json"))
        if not forecast_candidates:
            continue
        forecast_fp = forecast_candidates[0]
        metrics = compute_variant_metrics_for_forecast(forecast_fp)
        row: Dict[str, object] = {"scenario": scenario_dir.name, "forecast_json": str(forecast_fp)}
        for variant in VARIANTS:
            m = metrics[variant.key]
            row[f"{variant.key}_rmse"] = m["rmse"]
            row[f"{variant.key}_mae"] = m["mae"]
            row[f"{variant.key}_eol90_mae_days"] = m["eol90_mae_days"]
            row[f"{variant.key}_n_cells"] = m["n_cells"]
            row[f"{variant.key}_n_eol_cells"] = m["n_eol_cells"]
        scenario_rows.append(row)

    scenario_df = pd.DataFrame(scenario_rows).sort_values("scenario").reset_index(drop=True)
    scenario_csv = OUT_DIR / "task2_time_llm_ablation_by_scenario.csv"
    scenario_df.to_csv(scenario_csv, index=False)

    overall_rows: List[Dict[str, object]] = []
    for variant in VARIANTS:
        overall_rows.append(
            {
                "strategy": variant.label,
                "test_rmse": float(scenario_df[f"{variant.key}_rmse"].mean()),
                "test_mae": float(scenario_df[f"{variant.key}_mae"].mean()),
                "test_eol90_mae_days": float(scenario_df[f"{variant.key}_eol90_mae_days"].mean()),
                "n_scenarios": int(len(scenario_df)),
                "mean_cells_per_scenario": float(scenario_df[f"{variant.key}_n_cells"].mean()),
                "mean_eol_cells_per_scenario": float(scenario_df[f"{variant.key}_n_eol_cells"].mean()),
            }
        )
    overall_df = pd.DataFrame(overall_rows)
    overall_csv = OUT_DIR / "task2_time_llm_ablation_overall.csv"
    overall_df.to_csv(overall_csv, index=False)

    best_rmse = overall_df.loc[overall_df["test_rmse"].idxmin(), "strategy"]
    best_mae = overall_df.loc[overall_df["test_mae"].idxmin(), "strategy"]
    best_eol = overall_df.loc[overall_df["test_eol90_mae_days"].idxmin(), "strategy"]
    summary = {
        "n_scenarios": int(len(scenario_df)),
        "best_by_test_rmse": str(best_rmse),
        "best_by_test_mae": str(best_mae),
        "best_by_test_eol90_mae_days": str(best_eol),
    }
    with open(OUT_DIR / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    md_lines = [
        "# Task2 Time-LLM Ablation",
        "",
        "This standalone analysis compares three variants reconstructed from the saved `task2` Time-LLM forecast artifacts:",
        "",
        "- `Baseline only`",
        "- `Time-LLM only`",
        "- `Time-LLM + baseline`",
        "",
        f"- Number of scenarios: `{len(scenario_df)}`",
        f"- Best by test RMSE: `{best_rmse}`",
        f"- Best by test MAE: `{best_mae}`",
        f"- Best by test EOL90 MAE: `{best_eol}`",
        "",
        "## Overall",
        "",
        dataframe_to_markdown(overall_df),
        "",
        "## Files",
        "",
        f"- Scenario-level CSV: `{scenario_csv}`",
        f"- Overall CSV: `{overall_csv}`",
    ]
    (OUT_DIR / "README.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    def _fmt(x: float) -> str:
        return f"{x:.6f}" if abs(x) < 10 else f"{x:.2f}"

    latex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Task2 Time-LLM ablation over 18 sparse-temperature scenarios. Metrics are averaged on the test set.}",
        "\\label{tab:task2_time_llm_ablation}",
        "\\begin{tabular}{lccc}",
        "\\hline",
        "\\textbf{Strategy} & \\textbf{Test RMSE} & \\textbf{Test MAE} & \\textbf{Test EOL90 MAE (days)} \\\\",
        "\\hline",
    ]
    for _, row in overall_df.iterrows():
        latex_lines.append(
            f"{row['strategy']} & {_fmt(float(row['test_rmse']))} & {_fmt(float(row['test_mae']))} & {_fmt(float(row['test_eol90_mae_days']))} \\\\"
        )
    latex_lines.extend(["\\hline", "\\end{tabular}", "\\end{table}", ""])
    (OUT_DIR / "task2_time_llm_ablation_table.tex").write_text("\n".join(latex_lines), encoding="utf-8")

    print(f"Saved scenario metrics to: {scenario_csv}")
    print(f"Saved overall metrics to: {overall_csv}")
    print(f"Saved latex table to: {OUT_DIR / 'task2_time_llm_ablation_table.tex'}")


if __name__ == "__main__":
    main()
