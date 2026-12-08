#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import pandas as pd


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = WORKSPACE_ROOT / "product" / "output"

plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "font.size": 10,
        "axes.titlesize": 12,
    }
)


def panel_items() -> List[Tuple[str, str, Path]]:
    return [
        (
            "Task1",
            "EOL90",
            OUTPUT_ROOT
            / "feature_importance_task1_pred_eol90_remaining_days_compact_v2_notime"
            / "feature_importance_panel_cd.png",
        ),
        (
            "Task2",
            "EOL90",
            OUTPUT_ROOT
            / "feature_importance_task2_pred_eol90_remaining_days_compact_v2_notime"
            / "feature_importance_panel_cd.png",
        ),
        (
            "Task3",
            "EOL90",
            OUTPUT_ROOT
            / "feature_importance_task3_holdout_pred_eol90_remaining_days_compact_v2_notime"
            / "feature_importance_panel_cd.png",
        ),
        (
            "Task1",
            "RMSE",
            OUTPUT_ROOT
            / "feature_importance_task1_rmse_pred_segment_compact_v2"
            / "feature_importance_panel_cd.png",
        ),
        (
            "Task2",
            "RMSE",
            OUTPUT_ROOT
            / "feature_importance_task2_rmse_pred_segment_compact_v2"
            / "feature_importance_panel_cd.png",
        ),
        (
            "Task3",
            "RMSE",
            OUTPUT_ROOT
            / "feature_importance_task3_holdout_rmse_pred_segment_compact_v2"
            / "feature_importance_panel_cd.png",
        ),
    ]


def panel_items_for(metric_family: str) -> List[Tuple[str, str, Path]]:
    return [item for item in panel_items() if item[1] == metric_family]


def save_grid(items: List[Tuple[str, str, Path]], nrows: int, ncols: int, out_prefix: Path) -> None:
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(6.2 * ncols, 5.3 * nrows))
    if not isinstance(axes, (list, tuple)):
        try:
            axes_flat = axes.flatten()
        except Exception:
            axes_flat = [axes]
    else:
        axes_flat = list(axes)
    manifest_rows = []

    for idx, ax in enumerate(axes_flat):
        if idx >= len(items):
            ax.axis("off")
            continue
        task, metric, fp = items[idx]
        img = plt.imread(fp)
        ax.imshow(img)
        ax.set_title(f"{task} | {metric}", pad=5)
        ax.axis("off")
        manifest_rows.append(
            {
                "panel_index": idx + 1,
                "task": task,
                "metric_family": metric,
                "source_panel_png": str(fp),
            }
        )

    fig.tight_layout(rect=[0, 0, 1, 1], w_pad=0.5, h_pad=0.7)
    png_fp = out_prefix.with_suffix(".png")
    pdf_fp = out_prefix.with_suffix(".pdf")
    csv_fp = out_prefix.parent / f"{out_prefix.name}_manifest.csv"
    json_fp = out_prefix.parent / f"{out_prefix.name}_manifest.json"
    fig.savefig(png_fp, dpi=250, bbox_inches="tight")
    fig.savefig(pdf_fp, bbox_inches="tight")
    plt.close(fig)

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(csv_fp, index=False)
    json_fp.write_text(json.dumps(manifest_rows, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    items = panel_items()
    missing = [str(fp) for _, _, fp in items if not fp.is_file()]
    if missing:
        raise FileNotFoundError("Missing panel files:\n" + "\n".join(missing))

    out_dir = OUTPUT_ROOT / "paper_panels"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(19, 11.5))
    axes_flat = axes.flatten()
    manifest_rows = []

    for idx, ((task, metric, fp), ax) in enumerate(zip(items, axes_flat), start=1):
        img = plt.imread(fp)
        ax.imshow(img)
        ax.set_title(f"{task} | {metric}", pad=5)
        ax.axis("off")
        manifest_rows.append(
            {
                "panel_index": idx,
                "task": task,
                "metric_family": metric,
                "source_panel_png": str(fp),
            }
        )

    fig.tight_layout(rect=[0, 0, 1, 1], w_pad=0.5, h_pad=0.7)

    png_fp = out_dir / "interpretability_grid_2rows_3cols.png"
    pdf_fp = out_dir / "interpretability_grid_2rows_3cols.pdf"
    csv_fp = out_dir / "interpretability_grid_2rows_3cols_manifest.csv"
    json_fp = out_dir / "interpretability_grid_2rows_3cols_manifest.json"

    fig.savefig(png_fp, dpi=250, bbox_inches="tight")
    fig.savefig(pdf_fp, bbox_inches="tight")
    plt.close(fig)

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(csv_fp, index=False)
    json_fp.write_text(json.dumps(manifest_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    save_grid(
        panel_items_for("EOL90"),
        nrows=1,
        ncols=3,
        out_prefix=out_dir / "interpretability_eol90_grid_1row_3cols",
    )
    save_grid(
        panel_items_for("RMSE"),
        nrows=1,
        ncols=3,
        out_prefix=out_dir / "interpretability_rmse_grid_1row_3cols",
    )

    print(
        json.dumps(
            {
                "png": str(png_fp),
                "pdf": str(pdf_fp),
                "eol90_png": str(out_dir / "interpretability_eol90_grid_1row_3cols.png"),
                "eol90_pdf": str(out_dir / "interpretability_eol90_grid_1row_3cols.pdf"),
                "rmse_png": str(out_dir / "interpretability_rmse_grid_1row_3cols.png"),
                "rmse_pdf": str(out_dir / "interpretability_rmse_grid_1row_3cols.pdf"),
                "manifest_csv": str(csv_fp),
                "manifest_json": str(json_fp),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
