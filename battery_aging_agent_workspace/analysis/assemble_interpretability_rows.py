#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = WORKSPACE_ROOT / "product" / "output"
PAPER_PANEL_ROOT = OUTPUT_ROOT / "paper_panels"

TITLE_BAND = 95
PANEL_GAP = 28
OUTER_PAD_X = 24
OUTER_PAD_Y = 18
BG = (255, 255, 255)


def row_items(metric_family: str) -> List[Tuple[str, Path]]:
    if metric_family == "EOL90":
        return [
            (
                "Task1",
                OUTPUT_ROOT
                / "feature_importance_task1_pred_eol90_remaining_days_compact_v2_notime"
                / "feature_importance_panel_cd.png",
            ),
            (
                "Task2",
                OUTPUT_ROOT
                / "feature_importance_task2_pred_eol90_remaining_days_compact_v2_notime"
                / "feature_importance_panel_cd.png",
            ),
            (
                "Task3",
                OUTPUT_ROOT
                / "feature_importance_task3_holdout_pred_eol90_remaining_days_compact_v2_notime"
                / "feature_importance_panel_cd.png",
            ),
        ]
    if metric_family == "RMSE":
        return [
            (
                "Task1",
                OUTPUT_ROOT
                / "feature_importance_task1_rmse_pred_segment_compact_v2"
                / "feature_importance_panel_cd.png",
            ),
            (
                "Task2",
                OUTPUT_ROOT
                / "feature_importance_task2_rmse_pred_segment_compact_v2"
                / "feature_importance_panel_cd.png",
            ),
            (
                "Task3",
                OUTPUT_ROOT
                / "feature_importance_task3_holdout_rmse_pred_segment_compact_v2"
                / "feature_importance_panel_cd.png",
            ),
        ]
    raise ValueError(metric_family)


def _load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf",
    ]
    for fp in candidates:
        if Path(fp).is_file():
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


def scrub_panel_markers(img: Image.Image) -> Image.Image:
    """Remove only the small '(c)/(d)' markers while preserving the top plot borders."""
    im = img.convert("RGB").copy()
    draw = ImageDraw.Draw(im)
    w, h = im.size

    rects = [
        (
            int(0.010 * w),
            int(0.010 * h),
            int(0.065 * w),
            int(0.060 * h),
        ),
        (
            int(0.505 * w),
            int(0.010 * h),
            int(0.565 * w),
            int(0.060 * h),
        ),
    ]
    for rect in rects:
        draw.rectangle(rect, fill=BG)
    return im


def build_row(metric_family: str) -> dict:
    items = row_items(metric_family)
    missing = [str(fp) for _, fp in items if not fp.is_file()]
    if missing:
        raise FileNotFoundError("Missing panel files:\n" + "\n".join(missing))

    PAPER_PANEL_ROOT.mkdir(parents=True, exist_ok=True)

    panels = []
    manifest_rows = []
    for idx, (task, fp) in enumerate(items, start=1):
        img = Image.open(fp)
        clean = scrub_panel_markers(img)
        panels.append((task, clean))
        manifest_rows.append(
            {
                "panel_index": idx,
                "task": task,
                "metric_family": metric_family,
                "source_panel_png": str(fp),
            }
        )

    common_height = max(im.height for _, im in panels)
    total_width = sum(im.width for _, im in panels) + PANEL_GAP * (len(panels) - 1)
    canvas_w = total_width + 2 * OUTER_PAD_X
    canvas_h = TITLE_BAND + common_height + 2 * OUTER_PAD_Y

    canvas = Image.new("RGB", (canvas_w, canvas_h), BG)
    draw = ImageDraw.Draw(canvas)
    title_font = _load_font(42)

    x = OUTER_PAD_X
    y = TITLE_BAND
    for task, im in panels:
        y_offset = y + (common_height - im.height) // 2
        canvas.paste(im, (x, y_offset))

        bbox = draw.textbbox((0, 0), task, font=title_font)
        text_w = bbox[2] - bbox[0]
        text_x = x + (im.width - text_w) // 2
        draw.text((text_x, 24), task, fill=(0, 0, 0), font=title_font)
        x += im.width + PANEL_GAP

    stem = f"interpretability_{metric_family.lower()}_row_1x3"
    png_fp = PAPER_PANEL_ROOT / f"{stem}.png"
    pdf_fp = PAPER_PANEL_ROOT / f"{stem}.pdf"
    csv_fp = PAPER_PANEL_ROOT / f"{stem}_manifest.csv"
    json_fp = PAPER_PANEL_ROOT / f"{stem}_manifest.json"

    canvas.save(png_fp, dpi=(360, 360))
    canvas.save(pdf_fp, resolution=360.0)

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(csv_fp, index=False)
    json_fp.write_text(json.dumps(manifest_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "png": str(png_fp),
        "pdf": str(pdf_fp),
        "manifest_csv": str(csv_fp),
        "manifest_json": str(json_fp),
    }


def main() -> int:
    eol = build_row("EOL90")
    rmse = build_row("RMSE")
    print(json.dumps({"EOL90": eol, "RMSE": rmse}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
