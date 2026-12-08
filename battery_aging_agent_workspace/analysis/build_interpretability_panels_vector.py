#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import r2_score


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = WORKSPACE_ROOT / "product" / "output"
SOURCE_SCRIPT = WORKSPACE_ROOT / "analysis" / "build_feature_importance_viz.py"
OUT_DIR = OUTPUT_ROOT / "paper_panels" / "interpretability_vector"


def load_source_module():
    spec = importlib.util.spec_from_file_location("build_feature_importance_viz", SOURCE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BF = load_source_module()


CONFIGS: List[Dict[str, str]] = [
    {
        "metric": "EOL90",
        "task_label": "Task1",
        "task_family": "task1",
        "target": "pred_eol90_remaining_days",
        "feature_set": "compact_v2_notime",
        "source_dir": str(OUTPUT_ROOT / "feature_importance_task1_pred_eol90_remaining_days_compact_v2_notime"),
    },
    {
        "metric": "EOL90",
        "task_label": "Task2",
        "task_family": "task2",
        "target": "pred_eol90_remaining_days",
        "feature_set": "compact_v2_notime",
        "source_dir": str(OUTPUT_ROOT / "feature_importance_task2_pred_eol90_remaining_days_compact_v2_notime"),
    },
    {
        "metric": "EOL90",
        "task_label": "Task3",
        "task_family": "task3_holdout",
        "target": "pred_eol90_remaining_days",
        "feature_set": "compact_v2_notime",
        "source_dir": str(OUTPUT_ROOT / "feature_importance_task3_holdout_pred_eol90_remaining_days_compact_v2_notime"),
    },
    {
        "metric": "RMSE",
        "task_label": "Task1",
        "task_family": "task1",
        "target": "rmse_pred_segment",
        "feature_set": "compact_v2",
        "source_dir": str(OUTPUT_ROOT / "feature_importance_task1_rmse_pred_segment_compact_v2"),
    },
    {
        "metric": "RMSE",
        "task_label": "Task2",
        "task_family": "task2",
        "target": "rmse_pred_segment",
        "feature_set": "compact_v2",
        "source_dir": str(OUTPUT_ROOT / "feature_importance_task2_rmse_pred_segment_compact_v2"),
    },
    {
        "metric": "RMSE",
        "task_label": "Task3",
        "task_family": "task3_holdout",
        "target": "rmse_pred_segment",
        "feature_set": "compact_v2",
        "source_dir": str(OUTPUT_ROOT / "feature_importance_task3_holdout_rmse_pred_segment_compact_v2"),
    },
]


def load_dataset(cfg: Dict[str, str]):
    source_dir = Path(cfg["source_dir"])
    dataset_fp = source_dir / "feature_dataset.csv"
    summary_fp = source_dir / "summary.json"
    df = pd.read_csv(dataset_fp)
    summary = json.loads(summary_fp.read_text(encoding="utf-8"))
    usable, y, feature_cols = BF.prepare_xy(df, cfg["target"], cfg["task_family"], cfg["feature_set"])
    model, _, contributions = BF.fit_global_ridge(usable[feature_cols], y)
    preds = model.predict(usable[feature_cols])
    r2 = float(r2_score(y, preds))
    top_k = len(summary.get("top_features", [])) or 15
    chosen_features, _ = _pick_features(feature_cols, contributions, top_k)
    group_names, matrix = BF.group_importance_matrix(usable, cfg["target"], feature_cols, chosen_features)
    return usable, feature_cols, contributions, chosen_features, group_names, matrix, r2, top_k


def _pick_features(feature_cols, contributions, top_k):
    import numpy as np

    mean_abs = np.mean(np.abs(contributions), axis=0)
    order = np.argsort(mean_abs)[::-1][:top_k]
    chosen_features = [feature_cols[i] for i in order]
    return chosen_features, order


def draw_panel(ax_left, ax_right, cfg: Dict[str, str]):
    usable, feature_cols, contributions, chosen_features, group_names, matrix, r2, top_k = load_dataset(cfg)
    _, scatter = BF.draw_beeswarm(
        ax_left,
        usable,
        feature_cols,
        contributions,
        top_k,
        title="",
        target=cfg["target"],
    )
    im = BF.draw_heatmap(
        ax_right,
        group_names,
        chosen_features,
        matrix,
        title="",
    )
    ax_right.set_xlabel("condition-wise importance", labelpad=12)
    ax_left.text(
        0.98,
        0.02,
        f"$R^2$ = {r2:.3f}\nTarget: {BF.target_label(cfg['target'])}",
        transform=ax_left.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
    )
    return scatter, im


def save_row(metric: str, cfgs: List[Dict[str, str]]) -> Dict[str, str]:
    fig = plt.figure(figsize=(34.0, 7.0))
    gs = fig.add_gridspec(1, 6, width_ratios=[1.45, 1.40, 1.40, 2.10, 1.45, 1.40], wspace=0.72)
    manifest_rows = []
    pair_title_axes = []

    for i, cfg in enumerate(cfgs):
        ax_left = fig.add_subplot(gs[0, 2 * i])
        ax_right = fig.add_subplot(gs[0, 2 * i + 1])
        scatter, im = draw_panel(ax_left, ax_right, cfg)
        cbar_left = fig.colorbar(scatter, ax=ax_left, fraction=0.046, pad=0.02)
        cbar_left.set_label("Feature value")
        cbar_left.set_ticks([0.0, 1.0])
        cbar_left.set_ticklabels(["Low", "High"])
        cbar_right = fig.colorbar(im, ax=ax_right, fraction=0.046, pad=0.02)
        cbar_right.set_label("Feature importance")
        pair_title_axes.append((cfg["task_label"], ax_left, ax_right))
        manifest_rows.append(cfg)

    for task_label, ax_left, ax_right in pair_title_axes:
        left = ax_left.get_position().x0
        right = ax_right.get_position().x1
        center = 0.5 * (left + right)
        top = max(ax_left.get_position().y1, ax_right.get_position().y1)
        fig.text(center, top + 0.025, f"{task_label} | {metric}", ha="center", va="bottom", fontsize=16)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"interpretability_{metric.lower()}_row_1x3_vector"
    pdf_fp = OUT_DIR / f"{stem}.pdf"
    svg_fp = OUT_DIR / f"{stem}.svg"
    png_fp = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_fp, bbox_inches="tight")
    fig.savefig(svg_fp, bbox_inches="tight")
    fig.savefig(png_fp, dpi=320, bbox_inches="tight")
    plt.close(fig)
    return {"pdf": str(pdf_fp), "svg": str(svg_fp), "png": str(png_fp)}


def save_grid(eol_paths: Dict[str, str], rmse_paths: Dict[str, str]) -> Dict[str, str]:
    eol_cfgs = [cfg for cfg in CONFIGS if cfg["metric"] == "EOL90"]
    rmse_cfgs = [cfg for cfg in CONFIGS if cfg["metric"] == "RMSE"]
    fig = plt.figure(figsize=(34.0, 13.8))
    gs = fig.add_gridspec(
        2,
        6,
        width_ratios=[1.45, 1.40, 1.40, 2.10, 1.45, 1.40],
        height_ratios=[1.0, 1.0],
        wspace=0.72,
        hspace=0.32,
    )

    for row_idx, cfgs in enumerate([eol_cfgs, rmse_cfgs]):
        pair_title_axes = []
        for i, cfg in enumerate(cfgs):
            ax_left = fig.add_subplot(gs[row_idx, 2 * i])
            ax_right = fig.add_subplot(gs[row_idx, 2 * i + 1])
            scatter, im = draw_panel(ax_left, ax_right, cfg)
            cbar_left = fig.colorbar(scatter, ax=ax_left, fraction=0.046, pad=0.02)
            cbar_left.set_label("Feature value")
            cbar_left.set_ticks([0.0, 1.0])
            cbar_left.set_ticklabels(["Low", "High"])
            cbar_right = fig.colorbar(im, ax=ax_right, fraction=0.046, pad=0.02)
            cbar_right.set_label("Feature importance")
            pair_title_axes.append((cfg["task_label"], cfg["metric"], ax_left, ax_right))
        for task_label, metric_label, ax_left, ax_right in pair_title_axes:
            left = ax_left.get_position().x0
            right = ax_right.get_position().x1
            center = 0.5 * (left + right)
            top = max(ax_left.get_position().y1, ax_right.get_position().y1)
            fig.text(center, top + 0.020, f"{task_label} | {metric_label}", ha="center", va="bottom", fontsize=15)

    stem = "interpretability_eol90_rmse_grid_2x3_vector"
    pdf_fp = OUT_DIR / f"{stem}.pdf"
    svg_fp = OUT_DIR / f"{stem}.svg"
    png_fp = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_fp, bbox_inches="tight")
    fig.savefig(svg_fp, bbox_inches="tight")
    fig.savefig(png_fp, dpi=320, bbox_inches="tight")
    plt.close(fig)
    return {"pdf": str(pdf_fp), "svg": str(svg_fp), "png": str(png_fp)}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eol_cfgs = [cfg for cfg in CONFIGS if cfg["metric"] == "EOL90"]
    rmse_cfgs = [cfg for cfg in CONFIGS if cfg["metric"] == "RMSE"]
    eol_paths = save_row("EOL90", eol_cfgs)
    rmse_paths = save_row("RMSE", rmse_cfgs)
    grid_paths = save_grid(eol_paths, rmse_paths)
    summary = {
        "eol90_row": eol_paths,
        "rmse_row": rmse_paths,
        "grid_2x3": grid_paths,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
