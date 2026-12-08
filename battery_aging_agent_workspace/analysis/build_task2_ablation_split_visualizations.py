#!/usr/bin/env python3
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd


WORKSPACE = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = WORKSPACE / "product" / "output" / "task2_ablation_split_visualizations"
SCENARIO_DIR = OUTPUT_ROOT / "scenario_plots"
CHEMISTRY_DIR = OUTPUT_ROOT / "chemistry_panels"
MANIFEST_FP = WORKSPACE / "product" / "test_inputs" / "task2_multichem_bundle_manifest.json"
FEWSHOT_FP = WORKSPACE / "product" / "output" / "task2_fewshot_only_gru_ablation" / "scenario_fewshot_only_manifest.json"
OTHER_TEMPS_FP = WORKSPACE / "product" / "output" / "task2_other_temps_only_gru_ablation" / "scenario_other_temps_only_manifest.json"
DF_FP = Path(
    "/home/scottyang/battery_aging_prediction/"
    "Battery_Aging_Prediction_New_Dataset-main/"
    "Battery_Aging_Prediction_New_Dataset-main/"
    "Data_Comparison (Task 2)/Training_Data/json_files/df_files/df_cal_enhanced.json"
)
ZIP_FP = WORKSPACE / "product" / "output" / "task2_ablation_split_visualizations_bundle.zip"

COLORS = {
    "official_train": "#1f77b4",
    "fewshot_train": "#2ca02c",
    "other_temps_train": "#9467bd",
    "val": "#ff7f0e",
    "test": "#d62728",
}

LABELS = {
    "official_train": "Original train",
    "fewshot_train": "Few-shot train",
    "other_temps_train": "Other-temp train",
    "val": "Val",
    "test": "Test",
}


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_json(fp: Path):
    with open(fp, "r", encoding="utf-8") as fh:
        return json.load(fh)


def norm_ids(ids: Iterable) -> List[str]:
    return [str(x) for x in ids]


def pretty_chem(chem: str) -> str:
    mapping = {
        "K2 Energy LFP18650E": "K2E",
        "K2 Energy LFP18650P": "K2P",
        "Panasonic NCR18650B": "PanB",
    }
    return mapping.get(chem, chem)


def plot_cell_group(ax, df: pd.DataFrame, ids: List[str], color: str, label: str, lw: float, alpha: float) -> None:
    first = True
    id_set = set(ids)
    if not id_set:
        return
    sub = df[df["Cell_id"].astype(str).isin(id_set)].copy()
    for cell_id, g in sub.groupby("Cell_id"):
        g = g.sort_values("Calendar_DateTime(days)")
        ax.plot(
            g["Calendar_DateTime(days)"].values,
            g["q_dis_rel"].values * 100.0,
            color=color,
            lw=lw,
            alpha=alpha,
            label=label if first else None,
        )
        first = False


def build_scenario_plot(df: pd.DataFrame, scenario_name: str, chem: str, temp: int, soc: int, official_train: List[str], fewshot_train: List[str], other_train: List[str], val_ids: List[str], test_ids: List[str], out_fp: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 6.2), dpi=180)

    plot_cell_group(ax, df, official_train, COLORS["official_train"], f'{LABELS["official_train"]} (n={len(official_train)})', lw=1.3, alpha=0.35)
    plot_cell_group(ax, df, fewshot_train, COLORS["fewshot_train"], f'{LABELS["fewshot_train"]} (n={len(fewshot_train)})', lw=2.2, alpha=0.9)
    plot_cell_group(ax, df, other_train, COLORS["other_temps_train"], f'{LABELS["other_temps_train"]} (n={len(other_train)})', lw=1.3, alpha=0.45)
    plot_cell_group(ax, df, val_ids, COLORS["val"], f'{LABELS["val"]} (n={len(val_ids)})', lw=1.8, alpha=0.8)
    plot_cell_group(ax, df, test_ids, COLORS["test"], f'{LABELS["test"]} (n={len(test_ids)})', lw=1.8, alpha=0.8)

    ax.set_title(f"{scenario_name} | {chem} | {temp}C | SOC{soc}", fontsize=12)
    ax.set_xlabel("Calendar day")
    ax.set_ylabel("Capacity retention (%)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=9, frameon=True)
    fig.tight_layout()
    fig.savefig(out_fp, bbox_inches="tight")
    plt.close(fig)


def build_chemistry_panel(df: pd.DataFrame, rows: List[Dict[str, object]], chem: str, out_fp: Path) -> None:
    rows = sorted(rows, key=lambda x: (int(x["target_soc"]), int(x["target_temperature"])))
    n = len(rows)
    ncols = 3
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 4.3 * nrows), dpi=180)
    if not isinstance(axes, (list, tuple)):
        axes = axes.flatten()
    else:
        axes = axes.flatten()

    for ax, row in zip(axes, rows):
        build_subplot(
            ax=ax,
            df=df,
            scenario_name=str(row["scenario_name"]),
            temp=int(row["target_temperature"]),
            soc=int(row["target_soc"]),
            official_train=row["official_train_ids"],
            fewshot_train=row["fewshot_train_ids"],
            other_train=row["other_temps_train_ids"],
            val_ids=row["val_ids"],
            test_ids=row["test_ids"],
        )
    for ax in axes[len(rows):]:
        ax.axis("off")

    fig.suptitle(f"Task2 split overview | {chem}", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_fp, bbox_inches="tight")
    plt.close(fig)


def build_subplot(ax, df: pd.DataFrame, scenario_name: str, temp: int, soc: int, official_train: List[str], fewshot_train: List[str], other_train: List[str], val_ids: List[str], test_ids: List[str]) -> None:
    plot_cell_group(ax, df, official_train, COLORS["official_train"], LABELS["official_train"], lw=1.0, alpha=0.28)
    plot_cell_group(ax, df, fewshot_train, COLORS["fewshot_train"], LABELS["fewshot_train"], lw=1.7, alpha=0.95)
    plot_cell_group(ax, df, other_train, COLORS["other_temps_train"], LABELS["other_temps_train"], lw=1.0, alpha=0.42)
    plot_cell_group(ax, df, val_ids, COLORS["val"], LABELS["val"], lw=1.25, alpha=0.8)
    plot_cell_group(ax, df, test_ids, COLORS["test"], LABELS["test"], lw=1.25, alpha=0.8)
    ax.set_title(f"{temp}C | SOC{soc}", fontsize=11)
    ax.set_xlabel("Calendar day")
    ax.set_ylabel("Capacity retention (%)")
    ax.grid(True, alpha=0.2)


def main() -> None:
    ensure_dir(OUTPUT_ROOT)
    ensure_dir(SCENARIO_DIR)
    ensure_dir(CHEMISTRY_DIR)

    official_manifest = load_json(MANIFEST_FP)
    fewshot_manifest = {row["scenario_name"]: row for row in load_json(FEWSHOT_FP)}
    other_manifest = {row["scenario_name"]: row for row in load_json(OTHER_TEMPS_FP)}
    df = pd.read_json(DF_FP, lines=True)

    summary_rows: List[Dict[str, object]] = []
    for _, entry in sorted(official_manifest.items()):
        sc = entry["scenario"]
        name = sc["name"]
        row = {
            "scenario_name": name,
            "target_chemistry": sc["target_chemistry"],
            "target_temperature": int(sc["target_temperature"]),
            "target_soc": int(sc["target_soc"]),
            "official_train_ids": norm_ids(sc["explicit_train_ids"]),
            "fewshot_train_ids": norm_ids(fewshot_manifest[name]["fewshot_train_ids"]),
            "other_temps_train_ids": norm_ids(other_manifest[name]["other_temps_train_ids"]),
            "val_ids": norm_ids(sc["explicit_val_ids"]),
            "test_ids": norm_ids(sc["explicit_test_ids"]),
        }
        summary_rows.append(row)

        out_fp = SCENARIO_DIR / f"{name}_split_overview.png"
        build_scenario_plot(
            df=df,
            scenario_name=name,
            chem=str(row["target_chemistry"]),
            temp=int(row["target_temperature"]),
            soc=int(row["target_soc"]),
            official_train=row["official_train_ids"],
            fewshot_train=row["fewshot_train_ids"],
            other_train=row["other_temps_train_ids"],
            val_ids=row["val_ids"],
            test_ids=row["test_ids"],
            out_fp=out_fp,
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df["official_train_count"] = summary_df["official_train_ids"].map(len)
    summary_df["fewshot_train_count"] = summary_df["fewshot_train_ids"].map(len)
    summary_df["other_temps_train_count"] = summary_df["other_temps_train_ids"].map(len)
    summary_df["val_count"] = summary_df["val_ids"].map(len)
    summary_df["test_count"] = summary_df["test_ids"].map(len)
    summary_df[
        [
            "scenario_name",
            "target_chemistry",
            "target_temperature",
            "target_soc",
            "official_train_count",
            "fewshot_train_count",
            "other_temps_train_count",
            "val_count",
            "test_count",
        ]
    ].to_csv(OUTPUT_ROOT / "task2_ablation_split_summary.csv", index=False)

    for chem, chem_df in summary_df.groupby("target_chemistry"):
        build_chemistry_panel(
            df=df,
            rows=chem_df.to_dict(orient="records"),
            chem=pretty_chem(str(chem)),
            out_fp=CHEMISTRY_DIR / f"{pretty_chem(str(chem))}_task2_split_panel.png",
        )

    readme = "\n".join(
        [
            "# Task2 Ablation Split Visualizations",
            "",
            "This directory visualizes the training/validation/test distribution for the Task2 ablation studies.",
            "",
            "Each scenario plot overlays:",
            "- Original train split",
            "- Few-shot train split",
            "- Other-temperature-only train split",
            "- Validation split",
            "- Test split",
            "",
            "Outputs:",
            f"- Scenario plots: `{SCENARIO_DIR}`",
            f"- Chemistry panels: `{CHEMISTRY_DIR}`",
            f"- Summary CSV: `{OUTPUT_ROOT / 'task2_ablation_split_summary.csv'}`",
        ]
    )
    (OUTPUT_ROOT / "README.md").write_text(readme + "\n", encoding="utf-8")

    import zipfile

    if ZIP_FP.exists():
        ZIP_FP.unlink()
    with zipfile.ZipFile(ZIP_FP, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for p in OUTPUT_ROOT.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(OUTPUT_ROOT.parent))

    print(f"Saved visualizations to: {OUTPUT_ROOT}")
    print(f"Saved zip to: {ZIP_FP}")


if __name__ == "__main__":
    main()
