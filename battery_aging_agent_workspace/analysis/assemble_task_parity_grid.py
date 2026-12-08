#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = WORKSPACE_ROOT / "product" / "output"

plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
    }
)


def stable_task_names() -> List[str]:
    names: List[str] = []
    for temp in [24, 45, 60]:
        for soc in [50, 100]:
            names.append(f"task1_{temp}_soc{soc}")
    for temp in [24, 45, 60]:
        for chem in ["k2e", "k2p", "panb"]:
            for soc in [50, 100]:
                names.append(f"task2_sparse{temp}_{chem}_soc{soc}")
    for chem in ["lco", "lfp", "nca"]:
        for soc in [50, 100]:
            names.append(f"task3_sparse_{chem}_soc{soc}")
    names.append("task3_sparse_nmc_soc100")
    return names


def display_name(task: str) -> str:
    if task.startswith("task1_"):
        _, temp, soc = task.split("_")
        return f"T1 {temp} {soc.upper()}"
    if task.startswith("task2_sparse"):
        parts = task.split("_")
        temp = parts[1].replace("sparse", "")
        chem = parts[2].upper()
        soc = parts[3].upper()
        return f"T2 {temp} {chem} {soc}"
    if task.startswith("task3_sparse"):
        parts = task.split("_")
        chem = parts[2].upper()
        soc = parts[3].upper()
        return f"T3 {chem} {soc}"
    return task


def parity_path(task: str) -> Path:
    return OUTPUT_ROOT / task / "selected_results" / task / "analysis" / "cycle_life_parity_gru.png"


def prediction_json_path(task: str) -> Path:
    base = OUTPUT_ROOT / task / "selected_results" / task
    candidates = sorted(base.glob("df_cal_agent_test_predicted_lstm_*.json"))
    if not candidates:
        raise FileNotFoundError(f"No prediction json found for {task}")
    return candidates[-1]


def first_crossing_day(time_arr: Sequence[float], value_arr: Sequence[float], threshold: float = 0.90) -> Optional[float]:
    t = np.asarray(time_arr, dtype=float)
    q = np.asarray(value_arr, dtype=float)
    if len(t) < 2:
        return None
    for i in range(1, len(q)):
        prev_q = q[i - 1]
        curr_q = q[i]
        if np.isnan(prev_q) or np.isnan(curr_q):
            continue
        if prev_q >= threshold and curr_q <= threshold:
            prev_t = t[i - 1]
            curr_t = t[i]
            if np.isclose(curr_q, prev_q):
                return float(curr_t)
            ratio = (threshold - prev_q) / (curr_q - prev_q)
            return float(prev_t + ratio * (curr_t - prev_t))
    return None


def collect_items() -> List[Tuple[str, Path]]:
    items: List[Tuple[str, Path]] = []
    for task in stable_task_names():
        fp = parity_path(task)
        if fp.is_file():
            items.append((task, fp))
    return items


def load_eol90_pairs(task: str) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_json(prediction_json_path(task), lines=True)
    pred_days: List[float] = []
    true_days: List[float] = []
    for _, group in df.groupby("Cell_id"):
        group = group.sort_values("Calendar_DateTime(days)").reset_index(drop=True)
        pred_eol = first_crossing_day(
            group["Calendar_DateTime(days)_pred"].to_numpy(dtype=float),
            group["q_dis_rel_pred"].to_numpy(dtype=float),
            threshold=0.90,
        )
        true_eol = first_crossing_day(
            group["Calendar_DateTime(days)"].to_numpy(dtype=float),
            group["q_dis_rel"].to_numpy(dtype=float),
            threshold=0.90,
        )
        if pred_eol is None or true_eol is None:
            continue
        pred_days.append(pred_eol)
        true_days.append(true_eol)
    return np.asarray(pred_days, dtype=float), np.asarray(true_days, dtype=float)


def create_parity_grid(items: List[Tuple[str, Path]], out_dir: Path) -> None:
    ncols = 4
    nrows = 8
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(16, 30))
    axes_flat = axes.flatten()

    manifest_rows = []
    for idx, ax in enumerate(axes_flat):
        if idx >= len(items):
            ax.axis("off")
            continue
        task, fp = items[idx]
        img = plt.imread(fp)
        ax.imshow(img)
        ax.set_title(display_name(task), pad=4)
        ax.axis("off")
        manifest_rows.append(
            {
                "panel_index": idx + 1,
                "task": task,
                "label": display_name(task),
                "parity_png": str(fp),
            }
        )

    fig.suptitle("Parity Plots Across All Stable Tasks", fontsize=16, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.992])

    png_fp = out_dir / "all_tasks_parity_grid_4x8.png"
    pdf_fp = out_dir / "all_tasks_parity_grid_4x8.pdf"
    csv_fp = out_dir / "all_tasks_parity_grid_manifest.csv"
    json_fp = out_dir / "all_tasks_parity_grid_manifest.json"

    fig.savefig(png_fp, dpi=250, bbox_inches="tight")
    fig.savefig(pdf_fp, bbox_inches="tight")
    plt.close(fig)

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(csv_fp, index=False)
    json_fp.write_text(json.dumps(manifest_rows, ensure_ascii=False, indent=2), encoding="utf-8")


def create_eol90_grid(tasks: List[str], out_dir: Path) -> None:
    ncols = 4
    nrows = 8
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(16, 30))
    axes_flat = axes.flatten()

    manifest_rows = []
    for idx, ax in enumerate(axes_flat):
        if idx >= len(tasks):
            ax.axis("off")
            continue
        task = tasks[idx]
        pred, true = load_eol90_pairs(task)
        ax.set_title(display_name(task), pad=4)
        if len(pred) == 0:
            ax.text(0.5, 0.5, "No valid\nEOL90 pairs", ha="center", va="center", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_frame_on(True)
            manifest_rows.append(
                {
                    "panel_index": idx + 1,
                    "task": task,
                    "label": display_name(task),
                    "n_pairs": 0,
                    "eol90_mae_days": None,
                }
            )
            continue

        mae = float(np.mean(np.abs(pred - true)))
        lo = float(min(pred.min(), true.min()))
        hi = float(max(pred.max(), true.max()))
        pad = max((hi - lo) * 0.05, 1.0)
        lo -= pad
        hi += pad

        ax.scatter(pred, true, s=18, alpha=0.85, color="#c0506d", edgecolors="none")
        ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.0, color="#666666")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.text(
            0.98,
            0.04,
            f"MAE = {mae:.1f} d\nn = {len(pred)}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#CCCCCC", alpha=0.9),
        )
        if idx // ncols == nrows - 1:
            ax.set_xlabel("Predicted EOL90 day")
        else:
            ax.set_xlabel("")
        if idx % ncols == 0:
            ax.set_ylabel("Observed EOL90 day")
        else:
            ax.set_ylabel("")
        ax.grid(alpha=0.18)

        manifest_rows.append(
            {
                "panel_index": idx + 1,
                "task": task,
                "label": display_name(task),
                "n_pairs": int(len(pred)),
                "eol90_mae_days": mae,
            }
        )

    fig.suptitle("EOL90 Parity Plots Across All Stable Tasks", fontsize=16, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.992])

    png_fp = out_dir / "all_tasks_eol90_grid_4x8.png"
    pdf_fp = out_dir / "all_tasks_eol90_grid_4x8.pdf"
    csv_fp = out_dir / "all_tasks_eol90_grid_manifest.csv"
    json_fp = out_dir / "all_tasks_eol90_grid_manifest.json"

    fig.savefig(png_fp, dpi=250, bbox_inches="tight")
    fig.savefig(pdf_fp, bbox_inches="tight")
    plt.close(fig)

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(csv_fp, index=False)
    json_fp.write_text(json.dumps(manifest_rows, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    items = collect_items()
    if len(items) != 31:
        raise RuntimeError(f"Expected 31 parity plots, found {len(items)}")

    out_dir = OUTPUT_ROOT / "paper_panels"
    out_dir.mkdir(parents=True, exist_ok=True)

    create_parity_grid(items, out_dir)
    create_eol90_grid([task for task, _ in items], out_dir)

    print(
        json.dumps(
            {
                "n_panels": len(items),
                "parity_png": str(out_dir / "all_tasks_parity_grid_4x8.png"),
                "parity_pdf": str(out_dir / "all_tasks_parity_grid_4x8.pdf"),
                "eol90_png": str(out_dir / "all_tasks_eol90_grid_4x8.png"),
                "eol90_pdf": str(out_dir / "all_tasks_eol90_grid_4x8.pdf"),
                "parity_manifest_csv": str(out_dir / "all_tasks_parity_grid_manifest.csv"),
                "eol90_manifest_csv": str(out_dir / "all_tasks_eol90_grid_manifest.csv"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
