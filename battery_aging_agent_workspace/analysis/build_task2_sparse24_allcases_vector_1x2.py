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
OUT_DIR = OUTPUT_ROOT / "task2_sparse24_allcases_vector_1x2"

SCENARIOS = [
    "task2_sparse24_k2e_soc50",
    "task2_sparse24_k2e_soc100",
    "task2_sparse24_k2p_soc50",
    "task2_sparse24_k2p_soc100",
    "task2_sparse24_panb_soc50",
    "task2_sparse24_panb_soc100",
]

TEMP_COLORS = {24: "#4C78A8", 45: "#F58518", 60: "#54A24B"}
SPLIT_COLORS = {"train": "#4C78A8", "val": "#F58518", "test": "#E45756"}

plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "font.size": 13,
        "axes.titlesize": 15,
        "axes.labelsize": 13,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10.5,
    }
)


def load_union_split():
    train_ids, val_ids, test_ids = set(), set(), set()
    for scenario in SCENARIOS:
        fp = OUTPUT_ROOT / scenario / "battery_aging_agent_summary.json"
        data = json.loads(fp.read_text(encoding="utf-8"))
        result = data["results"][0]["result"]
        train_ids |= {str(x) for x in result["train_ids"]}
        val_ids |= {str(x) for x in result["val_ids"]}
        test_ids |= {str(x) for x in result["test_ids"]}
    return {
        "train_ids": sorted(train_ids),
        "val_ids": sorted(val_ids),
        "test_ids": sorted(test_ids),
    }


def load_df() -> pd.DataFrame:
    df = pd.read_json(RAW_FP, lines=True)
    df["Cell_id"] = df["Cell_id"].astype(str)
    return df


def draw_temp_full_panel(ax, df: pd.DataFrame) -> None:
    for temp, group in sorted(df.groupby("Temperature"), key=lambda kv: kv[0]):
        color = TEMP_COLORS.get(int(temp), "#777777")
        for _, cell in group.groupby("Cell_id"):
            cell = cell.sort_values("Calendar_DateTime(days)")
            ax.plot(
                cell["Calendar_DateTime(days)"],
                cell["q_dis_rel"] * 100.0,
                color=color,
                alpha=0.34,
                linewidth=1.3,
            )
    ax.set_title("Full Range")
    handles = [
        plt.Line2D([0], [0], color=TEMP_COLORS[t], lw=2.5, label=str(t))
        for t in [24, 45, 60]
        if t in set(df["Temperature"].astype(int))
    ]
    ax.legend(handles=handles, frameon=False, ncol=len(handles), loc="upper right")


def draw_split_full_panel(ax, df: pd.DataFrame, train_ids, val_ids, test_ids) -> None:
    train_set, val_set, test_set = set(train_ids), set(val_ids), set(test_ids)
    for cell_id, cell in df.groupby("Cell_id"):
        cell = cell.sort_values("Calendar_DateTime(days)")
        if cell_id in train_set:
            split = "train"
            alpha = 0.62
            lw = 1.55
        elif cell_id in val_set:
            split = "val"
            alpha = 0.75
            lw = 1.75
        elif cell_id in test_set:
            split = "test"
            alpha = 0.75
            lw = 1.75
        else:
            continue
        ax.plot(
            cell["Calendar_DateTime(days)"],
            cell["q_dis_rel"] * 100.0,
            color=SPLIT_COLORS[split],
            alpha=alpha,
            linewidth=lw,
        )
    ax.set_title("Split Overview")
    handles = [
        plt.Line2D([0], [0], color=SPLIT_COLORS[k], lw=2.5, label=k.title())
        for k in ["train", "val", "test"]
    ]
    ax.legend(handles=handles, frameon=False, loc="upper right")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    split = load_union_split()
    df = load_df()
    all_ids = set(split["train_ids"]) | set(split["val_ids"]) | set(split["test_ids"])
    df = df[df["Cell_id"].isin(all_ids)].copy()
    df = df[df["SOC"].astype(float).isin([50.0, 100.0])].copy()

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.2), constrained_layout=True)
    draw_temp_full_panel(axes[0], df)
    draw_split_full_panel(axes[1], df, split["train_ids"], split["val_ids"], split["test_ids"])

    for ax in axes:
        ax.set_xlabel("Calendar day")
        ax.set_ylabel("Capacity retention (%)")
        ax.grid(alpha=0.22, linestyle="-")
        ax.set_ylim(89.5, 100.5)

    fig.suptitle("Task2 sparse 24C | all cell families | SOC50/100", fontsize=17)

    stem = "task2_sparse24_allcases_dataset_overview_vector_1x2"
    png_fp = OUT_DIR / f"{stem}.png"
    pdf_fp = OUT_DIR / f"{stem}.pdf"
    svg_fp = OUT_DIR / f"{stem}.svg"
    fig.savefig(png_fp, dpi=320, bbox_inches="tight")
    fig.savefig(pdf_fp, bbox_inches="tight")
    fig.savefig(svg_fp, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "scenarios": SCENARIOS,
        "source_df": str(RAW_FP),
        "train_count": len(split["train_ids"]),
        "val_count": len(split["val_ids"]),
        "test_count": len(split["test_ids"]),
        "panels": ["Full Range", "Split Overview"],
        "png": str(png_fp),
        "pdf": str(pdf_fp),
        "svg": str(svg_fp),
    }
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
