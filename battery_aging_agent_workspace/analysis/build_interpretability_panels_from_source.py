#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import r2_score


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = WORKSPACE_ROOT / "product" / "output"
PAPER_ROOT = OUTPUT_ROOT / "paper_panels" / "interpretability_from_source"
SOURCE_SCRIPT = WORKSPACE_ROOT / "analysis" / "build_feature_importance_viz.py"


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


def _load_font(size: int):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf",
    ]
    for fp in candidates:
        path = Path(fp)
        if path.is_file():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def build_single_panel(cfg: Dict[str, str]) -> Path:
    source_dir = Path(cfg["source_dir"])
    dataset_fp = source_dir / "feature_dataset.csv"
    summary_fp = source_dir / "summary.json"
    if not dataset_fp.is_file() or not summary_fp.is_file():
        raise FileNotFoundError(f"Missing source files in {source_dir}")

    df = pd.read_csv(dataset_fp)
    summary = json.loads(summary_fp.read_text(encoding="utf-8"))
    top_k = len(summary.get("top_features", [])) or 15

    usable, y, feature_cols = BF.prepare_xy(df, cfg["target"], cfg["task_family"], cfg["feature_set"])
    model, _, contributions = BF.fit_global_ridge(usable[feature_cols], y)
    preds = model.predict(usable[feature_cols])
    r2 = float(r2_score(y, preds))

    mean_abs = np.mean(np.abs(contributions), axis=0)
    order = np.argsort(mean_abs)[::-1][:top_k]
    chosen_features = [feature_cols[i] for i in order]
    group_names, matrix = BF.group_importance_matrix(usable, cfg["target"], feature_cols, chosen_features)

    fig = plt.figure(figsize=(16.8, max(7.8, 0.38 * len(chosen_features) + 2.3)))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.28)
    ax_left = fig.add_subplot(gs[0, 0])
    ax_right = fig.add_subplot(gs[0, 1])

    _, scatter = BF.draw_beeswarm(
        ax_left,
        usable,
        feature_cols,
        contributions,
        top_k,
        title=f"{cfg['task_label']} | {cfg['metric']}",
        target=cfg["target"],
    )
    im = BF.draw_heatmap(
        ax_right,
        group_names,
        chosen_features,
        matrix,
        title=f"{cfg['task_label']} | condition-wise importance",
    )

    ax_left.text(
        0.98,
        0.02,
        f"$R^2$ = {r2:.3f}\nTarget: {BF.target_label(cfg['target'])}",
        transform=ax_left.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
    )

    if scatter is not None:
        cbar_left = fig.colorbar(scatter, ax=ax_left, fraction=0.046, pad=0.03)
        cbar_left.set_label("Feature value")
        cbar_left.set_ticks([0.0, 1.0])
        cbar_left.set_ticklabels(["Low", "High"])
    cbar_right = fig.colorbar(im, ax=ax_right, fraction=0.046, pad=0.03)
    cbar_right.set_label("Feature importance")

    fig.tight_layout()
    panel_dir = PAPER_ROOT / "single_panels"
    panel_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{cfg['metric'].lower()}_{cfg['task_label'].lower()}_from_source"
    out_fp = panel_dir / f"{stem}.png"
    fig.savefig(out_fp, dpi=320, bbox_inches="tight")
    plt.close(fig)
    return out_fp


def stitch_row(images: List[Path], title_map: List[str], out_fp: Path) -> None:
    ims = [Image.open(fp).convert("RGB") for fp in images]
    common_height = max(im.height for im in ims)
    gap = 28
    outer_x = 20
    outer_y = 20
    total_w = sum(im.width for im in ims) + gap * (len(ims) - 1) + 2 * outer_x
    total_h = common_height + 2 * outer_y
    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    x = outer_x
    for im in ims:
        y = outer_y + (common_height - im.height) // 2
        canvas.paste(im, (x, y))
        x += im.width + gap
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_fp, dpi=(320, 320))
    canvas.save(out_fp.with_suffix(".pdf"), resolution=320.0)


def stitch_grid(row1: Path, row2: Path, out_fp: Path) -> None:
    im1 = Image.open(row1).convert("RGB")
    im2 = Image.open(row2).convert("RGB")
    common_w = max(im1.width, im2.width)
    gap = 30
    pad = 20
    total_h = im1.height + im2.height + gap + 2 * pad
    total_w = common_w + 2 * pad
    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    canvas.paste(im1, (pad + (common_w - im1.width) // 2, pad))
    canvas.paste(im2, (pad + (common_w - im2.width) // 2, pad + im1.height + gap))
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_fp, dpi=(320, 320))
    canvas.save(out_fp.with_suffix(".pdf"), resolution=320.0)


def main() -> int:
    PAPER_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    metric_to_images: Dict[str, List[Path]] = {"EOL90": [], "RMSE": []}
    metric_to_tasks: Dict[str, List[str]] = {"EOL90": [], "RMSE": []}

    for cfg in CONFIGS:
        out_fp = build_single_panel(cfg)
        metric_to_images[cfg["metric"]].append(out_fp)
        metric_to_tasks[cfg["metric"]].append(cfg["task_label"])
        manifest_rows.append(
            {
                "metric": cfg["metric"],
                "task": cfg["task_label"],
                "source_dir": cfg["source_dir"],
                "panel_png": str(out_fp),
                "target": cfg["target"],
                "feature_set": cfg["feature_set"],
            }
        )

    eol_row = PAPER_ROOT / "interpretability_eol90_row_1x3_from_source.png"
    rmse_row = PAPER_ROOT / "interpretability_rmse_row_1x3_from_source.png"
    stitch_row(metric_to_images["EOL90"], metric_to_tasks["EOL90"], eol_row)
    stitch_row(metric_to_images["RMSE"], metric_to_tasks["RMSE"], rmse_row)

    grid_fp = PAPER_ROOT / "interpretability_eol90_rmse_grid_2x3_from_source.png"
    stitch_grid(eol_row, rmse_row, grid_fp)

    manifest_fp = PAPER_ROOT / "interpretability_from_source_manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_fp, index=False)

    summary = {
        "eol90_row_png": str(eol_row),
        "rmse_row_png": str(rmse_row),
        "grid_png": str(grid_fp),
        "manifest_csv": str(manifest_fp),
    }
    (PAPER_ROOT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
