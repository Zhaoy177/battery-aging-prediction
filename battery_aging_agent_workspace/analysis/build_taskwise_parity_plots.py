#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


WORKSPACE = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = WORKSPACE / "product" / "output" / "paper_panels" / "taskwise_parity"

TASK1_NAMES = [
    "task1_24_soc50",
    "task1_24_soc100",
    "task1_45_soc50",
    "task1_45_soc100",
    "task1_60_soc50",
    "task1_60_soc100",
]
TASK2_NAMES = [
    "task2_sparse24_k2e_soc50",
    "task2_sparse24_k2e_soc100",
    "task2_sparse24_k2p_soc50",
    "task2_sparse24_k2p_soc100",
    "task2_sparse24_panb_soc50",
    "task2_sparse24_panb_soc100",
    "task2_sparse45_k2e_soc50",
    "task2_sparse45_k2e_soc100",
    "task2_sparse45_k2p_soc50",
    "task2_sparse45_k2p_soc100",
    "task2_sparse45_panb_soc50",
    "task2_sparse45_panb_soc100",
    "task2_sparse60_k2e_soc50",
    "task2_sparse60_k2e_soc100",
    "task2_sparse60_k2p_soc50",
    "task2_sparse60_k2p_soc100",
    "task2_sparse60_panb_soc50",
    "task2_sparse60_panb_soc100",
]
TASK3_NAMES = [
    "task3_sparse_lco_soc50",
    "task3_sparse_lco_soc100",
    "task3_sparse_lfp_soc50",
    "task3_sparse_lfp_soc100",
    "task3_sparse_nca_soc50",
    "task3_sparse_nca_soc100",
    "task3_sparse_nmc_soc100",
]

TASK2_COLORS = {"24C": "#4C78A8", "45C": "#F58518", "60C": "#54A24B"}
TASK3_COLORS = {"LCO": "#E45756", "LFP": "#4C78A8", "NCA": "#72B7B2", "NMC": "#B279A2"}
TASK1_COLOR = "#B54768"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_agent_module():
    agent_fp = WORKSPACE / "agent.py"
    spec = importlib.util.spec_from_file_location("taskwise_parity_agent", agent_fp)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import agent module from {agent_fp}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["taskwise_parity_agent"] = module
    spec.loader.exec_module(module)
    return module


def load_summary(task_name: str) -> Dict[str, Any]:
    fp = WORKSPACE / "product" / "output" / task_name / "battery_aging_agent_summary.json"
    with open(fp, "r", encoding="utf-8") as fh:
        return json.load(fh)


def metrics_for_task(agent_mod, task_name: str) -> pd.DataFrame:
    summary = load_summary(task_name)
    record = summary["results"][0]
    result = record["result"]
    resolved = record["resolved_scenario"]
    metrics = agent_mod.build_eol_metrics_from_prediction_json(result["test_prediction_json"], threshold=0.90)
    if len(metrics) == 0:
        return pd.DataFrame()
    metrics = metrics.copy()
    metrics["task_name"] = task_name
    metrics["task_type"] = result["task_type"]
    metrics["target_temperature"] = resolved.get("target_temperature")
    metrics["target_soc"] = resolved.get("target_soc")
    metrics["target_chemistry"] = resolved.get("target_chemistry")
    metrics["target_cell_chemistry"] = resolved.get("target_cell_chemistry")
    return metrics


def plot_parity(ax, df: pd.DataFrame, color_col: str | None = None, palette: Dict[str, str] | None = None, title: str = "") -> None:
    clean = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["true_eol_days", "pred_eol_days"]).copy()
    if len(clean) == 0:
        ax.set_title(title)
        ax.text(0.5, 0.5, "No valid EOL90 pairs", ha="center", va="center", transform=ax.transAxes)
        return

    lim_min = float(min(clean["true_eol_days"].min(), clean["pred_eol_days"].min()))
    lim_max = float(max(clean["true_eol_days"].max(), clean["pred_eol_days"].max()))

    if color_col is None:
        ax.scatter(clean["pred_eol_days"], clean["true_eol_days"], color=TASK1_COLOR, s=30, alpha=0.78)
    else:
        assert palette is not None
        for key, sub in clean.groupby(color_col):
            label = str(key)
            ax.scatter(
                sub["pred_eol_days"],
                sub["true_eol_days"],
                color=palette.get(label, "#666666"),
                s=30,
                alpha=0.80,
                label=label,
            )
        ax.legend(frameon=False, fontsize=9, loc="lower right")

    ax.plot([lim_min, lim_max], [lim_min, lim_max], "--", color="black", linewidth=1.0, alpha=0.55)
    mae = float(np.mean(np.abs(clean["pred_eol_days"] - clean["true_eol_days"])))
    mape = float(
        np.mean(np.abs(clean["pred_eol_days"] - clean["true_eol_days"]) / np.maximum(clean["true_eol_days"], 1e-6)) * 100.0
    )
    corr = float(np.corrcoef(clean["true_eol_days"], clean["pred_eol_days"])[0, 1]) if len(clean) > 1 else 1.0
    ax.text(
        0.63,
        0.08,
        f"MAPE={mape:.1f}%\nMAE={mae:.1f} d\nr={corr:.2f}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9,
    )
    ax.set_xlabel("Predicted EOL90 day")
    ax.set_ylabel("Observed EOL90 day")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    add_error_hist_inset(ax, clean, color_col=color_col, palette=palette)


def add_error_hist_inset(ax, clean: pd.DataFrame, color_col: str | None, palette: Dict[str, str] | None) -> None:
    errs = (clean["pred_eol_days"] - clean["true_eol_days"]).replace([np.inf, -np.inf], np.nan).dropna()
    if len(errs) == 0:
        return
    inset = inset_axes(
        ax,
        width="30%",
        height="30%",
        loc="upper left",
        bbox_to_anchor=(0.08, -0.02, 1, 1),
        bbox_transform=ax.transAxes,
        borderpad=0.9,
    )
    bins = min(10, max(4, len(errs) // 6))
    if color_col is None:
        inset.hist(errs, bins=bins, color=TASK1_COLOR, alpha=0.78, edgecolor="white", linewidth=0.35)
    else:
        assert palette is not None
        values = []
        colors = []
        labels = []
        for key, sub in clean.groupby(color_col):
            sub_errs = (sub["pred_eol_days"] - sub["true_eol_days"]).replace([np.inf, -np.inf], np.nan).dropna().values
            if len(sub_errs) == 0:
                continue
            values.append(sub_errs)
            label = str(key)
            labels.append(label)
            colors.append(palette.get(label, "#666666"))
        if values:
            inset.hist(values, bins=bins, stacked=True, color=colors, alpha=0.82, edgecolor="white", linewidth=0.3)
    inset.axvline(0.0, color="black", linestyle="--", linewidth=0.8, alpha=0.65)
    inset.set_title("Err", fontsize=8, pad=1.5)
    inset.tick_params(axis="both", labelsize=7, length=2)
    inset.grid(alpha=0.18)
    for spine in inset.spines.values():
        spine.set_alpha(0.6)


def main() -> None:
    ensure_dir(OUTPUT_ROOT)
    agent_mod = load_agent_module()

    task1_df = pd.concat([metrics_for_task(agent_mod, name) for name in TASK1_NAMES], ignore_index=True)
    task2_df = pd.concat([metrics_for_task(agent_mod, name) for name in TASK2_NAMES], ignore_index=True)
    task3_df = pd.concat([metrics_for_task(agent_mod, name) for name in TASK3_NAMES], ignore_index=True)

    if len(task2_df):
        task2_df["temp_label"] = task2_df["target_temperature"].map(lambda v: f"{int(float(v))}C")
    if len(task3_df):
        task3_df["chem_label"] = task3_df["target_cell_chemistry"].astype(str)

    manifest_rows = []
    for task_name, df in [("task1", task1_df), ("task2", task2_df), ("task3", task3_df)]:
        manifest_rows.append(
            {
                "task_group": task_name,
                "n_points": int(len(df)),
                "source_tasks": ",".join(sorted(df["task_name"].unique().tolist())) if len(df) else "",
            }
        )
    pd.DataFrame(manifest_rows).to_csv(OUTPUT_ROOT / "taskwise_parity_manifest.csv", index=False)

    # individual figures
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    plot_parity(ax, task1_df, title="Task1 | aggregate parity")
    fig.tight_layout()
    fig.savefig(OUTPUT_ROOT / "task1_aggregate_parity.png", dpi=180, bbox_inches="tight")
    fig.savefig(OUTPUT_ROOT / "task1_aggregate_parity.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    plot_parity(ax, task2_df, color_col="temp_label", palette=TASK2_COLORS, title="Task2 | parity by temperature")
    fig.tight_layout()
    fig.savefig(OUTPUT_ROOT / "task2_aggregate_parity_by_temperature.png", dpi=180, bbox_inches="tight")
    fig.savefig(OUTPUT_ROOT / "task2_aggregate_parity_by_temperature.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    plot_parity(ax, task3_df, color_col="chem_label", palette=TASK3_COLORS, title="Task3 | parity by chemistry")
    fig.tight_layout()
    fig.savefig(OUTPUT_ROOT / "task3_aggregate_parity_by_chemistry.png", dpi=180, bbox_inches="tight")
    fig.savefig(OUTPUT_ROOT / "task3_aggregate_parity_by_chemistry.pdf", bbox_inches="tight")
    plt.close(fig)

    # combined 1x3 panel
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.3))
    plot_parity(axes[0], task1_df, title="Task1")
    plot_parity(axes[1], task2_df, color_col="temp_label", palette=TASK2_COLORS, title="Task2")
    plot_parity(axes[2], task3_df, color_col="chem_label", palette=TASK3_COLORS, title="Task3")
    fig.tight_layout()
    fig.savefig(OUTPUT_ROOT / "task123_aggregate_parity_1x3.png", dpi=180, bbox_inches="tight")
    fig.savefig(OUTPUT_ROOT / "task123_aggregate_parity_1x3.pdf", bbox_inches="tight")
    plt.close(fig)

    # standalone histograms
    for df, name, color_col, palette, title in [
        (task1_df, "task1_aggregate_error_hist", None, None, "Task1 | error histogram"),
        (task2_df, "task2_aggregate_error_hist_by_temperature", "temp_label", TASK2_COLORS, "Task2 | error histogram"),
        (task3_df, "task3_aggregate_error_hist_by_chemistry", "chem_label", TASK3_COLORS, "Task3 | error histogram"),
    ]:
        clean = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["true_eol_days", "pred_eol_days"]).copy()
        errs = (clean["pred_eol_days"] - clean["true_eol_days"]).replace([np.inf, -np.inf], np.nan).dropna()
        fig, ax = plt.subplots(figsize=(6.0, 4.3))
        bins = min(12, max(5, len(errs) // 6)) if len(errs) else 6
        if color_col is None:
            ax.hist(errs, bins=bins, color=TASK1_COLOR, alpha=0.82, edgecolor="white", linewidth=0.4)
        else:
            vals, colors = [], []
            for key, sub in clean.groupby(color_col):
                sub_errs = (sub["pred_eol_days"] - sub["true_eol_days"]).replace([np.inf, -np.inf], np.nan).dropna().values
                if len(sub_errs) == 0:
                    continue
                vals.append(sub_errs)
                colors.append(palette[str(key)])
            ax.hist(vals, bins=bins, stacked=True, color=colors, alpha=0.84, edgecolor="white", linewidth=0.35)
            ax.legend([str(k) for k in sorted(clean[color_col].dropna().unique())], frameon=False, fontsize=9)
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_xlabel("Predicted error in EOL90 day")
        ax.set_ylabel("Cell count")
        ax.set_title(title)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(OUTPUT_ROOT / f"{name}.png", dpi=180, bbox_inches="tight")
        fig.savefig(OUTPUT_ROOT / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
