#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = WORKSPACE_ROOT / "product" / "output"
RAW_FP = (
    WORKSPACE_ROOT.parent
    / "Data_Comparison (Task 2)"
    / "Training_Data"
    / "json_files"
    / "df_files"
    / "df_cal_enhanced.json"
)
SUMMARY_FP = OUTPUT_ROOT / "task2_sparse24_k2e_soc100" / "battery_aging_agent_summary.json"
OUT_DIR = OUTPUT_ROOT / "task2_sparse24_dataset_vector"


TEMP_COLORS = {24: "#4C78A8", 45: "#F58518", 60: "#54A24B"}
SPLIT_COLORS = {"train": "#4C78A8", "val": "#F58518", "test": "#E45756"}


plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
    }
)


def load_split():
    data = json.loads(SUMMARY_FP.read_text(encoding="utf-8"))
    result = data["results"][0]["result"]
    return {
        "train_ids": [str(x) for x in result["train_ids"]],
        "val_ids": [str(x) for x in result["val_ids"]],
        "test_ids": [str(x) for x in result["test_ids"]],
        "scenario_label": data["results"][0]["scenario_label"],
        "target_temperature": data["task_rows"][0]["target_temperature"],
        "target_chemistry": data["task_rows"][0]["target_chemistry"],
        "target_soc": data["task_rows"][0]["target_soc"],
    }


def load_df() -> pd.DataFrame:
    df = pd.read_json(RAW_FP, lines=True)
    df["Cell_id"] = df["Cell_id"].astype(str)
    return df


def draw_temp_panel(ax_full, ax_zoom, df: pd.DataFrame) -> None:
    max_time = float(df["Calendar_DateTime(days)"].max())
    zoom_max = min(max_time, max(220.0, max_time * 0.12))
    for temp, group in sorted(df.groupby("Temperature"), key=lambda kv: kv[0]):
        color = TEMP_COLORS.get(int(temp), "#777777")
        for _, cell in group.groupby("Cell_id"):
            cell = cell.sort_values("Calendar_DateTime(days)")
            ax_full.plot(
                cell["Calendar_DateTime(days)"],
                cell["q_dis_rel"] * 100.0,
                color=color,
                alpha=0.45,
                linewidth=1.5,
            )
            ax_zoom.plot(
                cell["Calendar_DateTime(days)"],
                cell["q_dis_rel"] * 100.0,
                color=color,
                alpha=0.45,
                linewidth=1.5,
            )
    ax_full.set_title("Full Range")
    ax_zoom.set_title("Early-Life Zoom")
    ax_zoom.set_xlim(0, zoom_max)
    handles = [
        plt.Line2D([0], [0], color=TEMP_COLORS[t], lw=2.5, label=str(t))
        for t in [24, 45, 60]
        if t in set(df["Temperature"].astype(int))
    ]
    ax_full.legend(handles=handles, frameon=False, ncol=len(handles), loc="upper right")


def draw_split_panel(ax_full, ax_zoom, df: pd.DataFrame, train_ids, val_ids, test_ids) -> None:
    max_time = float(df["Calendar_DateTime(days)"].max())
    zoom_max = min(max_time, max(220.0, max_time * 0.12))
    train_set, val_set, test_set = set(train_ids), set(val_ids), set(test_ids)
    for cell_id, cell in df.groupby("Cell_id"):
        cell = cell.sort_values("Calendar_DateTime(days)")
        if cell_id in train_set:
            split = "train"
            alpha = 0.75
            lw = 1.8
        elif cell_id in val_set:
            split = "val"
            alpha = 0.75
            lw = 1.8
        elif cell_id in test_set:
            split = "test"
            alpha = 0.75
            lw = 1.8
        else:
            continue
        color = SPLIT_COLORS[split]
        ax_full.plot(cell["Calendar_DateTime(days)"], cell["q_dis_rel"] * 100.0, color=color, alpha=alpha, linewidth=lw)
        ax_zoom.plot(cell["Calendar_DateTime(days)"], cell["q_dis_rel"] * 100.0, color=color, alpha=alpha, linewidth=lw)
    ax_full.set_title("Split Overview")
    ax_zoom.set_title("Split Early-Life Zoom")
    ax_zoom.set_xlim(0, zoom_max)
    handles = [plt.Line2D([0], [0], color=SPLIT_COLORS[k], lw=2.5, label=k.title()) for k in ["train", "val", "test"]]
    ax_full.legend(handles=handles, frameon=False, loc="upper right")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    split = load_split()
    df = load_df()

    all_ids = set(split["train_ids"]) | set(split["val_ids"]) | set(split["test_ids"])
    df = df[df["Cell_id"].isin(all_ids)].copy()
    df = df[df["Cell_type"] == split["target_chemistry"]].copy()
    df = df[df["SOC"].astype(float) == float(split["target_soc"])].copy()

    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.6), constrained_layout=True)
    draw_temp_panel(axes[0], axes[1], df)
    draw_split_panel(axes[2], axes[3], df, split["train_ids"], split["val_ids"], split["test_ids"])

    for ax in axes:
        ax.set_xlabel("Calendar day")
        ax.set_ylabel("Capacity retention (%)")
        ax.grid(alpha=0.22, linestyle="-")
        ax.set_ylim(89.5, 100.5)

    title = f"Task2 sparse 24C | {split['target_chemistry']} | SOC{split['target_soc']}"
    fig.suptitle(title, fontsize=15)

    png_fp = OUT_DIR / "task2_sparse24_dataset_overview_vector.png"
    pdf_fp = OUT_DIR / "task2_sparse24_dataset_overview_vector.pdf"
    svg_fp = OUT_DIR / "task2_sparse24_dataset_overview_vector.svg"
    fig.savefig(png_fp, dpi=320, bbox_inches="tight")
    fig.savefig(pdf_fp, bbox_inches="tight")
    fig.savefig(svg_fp, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "source_summary_json": str(SUMMARY_FP),
        "source_df": str(RAW_FP),
        "target_temperature": split["target_temperature"],
        "target_chemistry": split["target_chemistry"],
        "target_soc": split["target_soc"],
        "train_count": len(split["train_ids"]),
        "val_count": len(split["val_ids"]),
        "test_count": len(split["test_ids"]),
        "png": str(png_fp),
        "pdf": str(pdf_fp),
        "svg": str(svg_fp),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
