#!/usr/bin/env python3
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib.pyplot as plt
import pandas as pd


WORKSPACE = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = WORKSPACE / "product" / "output" / "task2_experiment_dataset_distribution"
SCENARIO_PANEL_DIR = OUTPUT_ROOT / "scenario_panels"
MANIFEST_FP = WORKSPACE / "product" / "test_inputs" / "task2_multichem_bundle_manifest.json"
FEWSHOT_FP = WORKSPACE / "product" / "output" / "task2_fewshot_only_gru_ablation" / "scenario_fewshot_only_manifest.json"
OTHER_TEMPS_FP = WORKSPACE / "product" / "output" / "task2_other_temps_only_gru_ablation" / "scenario_other_temps_only_manifest.json"
DF_FP = Path(
    "/home/scottyang/battery_aging_prediction/"
    "Battery_Aging_Prediction_New_Dataset-main/"
    "Battery_Aging_Prediction_New_Dataset-main/"
    "Data_Comparison (Task 2)/Training_Data/json_files/df_files/df_cal_enhanced.json"
)
ZIP_FP = WORKSPACE / "product" / "output" / "task2_experiment_dataset_distribution_bundle.zip"

DATASET_COLORS = {
    "full_data": "#1f77b4",
    "fewshot_only": "#2ca02c",
    "other_temps_only": "#9467bd",
    "val": "#ff7f0e",
    "test": "#d62728",
}

EXPERIMENTS = [
    ("fewshot_only", "plain_mse_direct", "fewshot+plain_mse"),
    ("fewshot_only", "full_structured", "fewshot+structured"),
    ("fewshot_only", "monotonic_smoothness", "fewshot+mono_smooth"),
    ("full_data", "plain_mse_direct", "full_data+plain_mse"),
    ("full_data", "full_structured", "full_data+structured"),
    ("full_data", "monotonic_smoothness", "full_data+mono_smooth"),
    ("other_temps_only", "plain_mse_direct", "other_temps+plain_mse"),
    ("other_temps_only", "full_structured", "other_temps+structured"),
    ("other_temps_only", "monotonic_smoothness", "other_temps+mono_smooth"),
]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_json(fp: Path):
    with open(fp, "r", encoding="utf-8") as fh:
        return json.load(fh)


def norm_ids(ids: Iterable) -> List[str]:
    return [str(x) for x in ids]


def dataset_label(dataset_version: str) -> str:
    return {
        "full_data": "Full-data train",
        "fewshot_only": "Few-shot train",
        "other_temps_only": "Other-temp train",
    }[dataset_version]


def plot_ids(ax, df: pd.DataFrame, ids: List[str], color: str, label: str, lw: float, alpha: float) -> None:
    first = True
    id_set = set(ids)
    if not id_set:
        return
    sub = df[df["Cell_id"].astype(str).isin(id_set)].copy()
    for _, g in sub.groupby("Cell_id"):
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


def build_panel(df: pd.DataFrame, scenario_row: Dict[str, object], out_fp: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=180, sharey=True)
    dataset_order = ["full_data", "fewshot_only", "other_temps_only"]
    for ax, dataset_version in zip(axes, dataset_order):
        train_ids = scenario_row[f"{dataset_version}_train_ids"]
        plot_ids(ax, df, train_ids, DATASET_COLORS[dataset_version], dataset_label(dataset_version), lw=1.6, alpha=0.55)
        plot_ids(ax, df, scenario_row["val_ids"], DATASET_COLORS["val"], "Val", lw=1.4, alpha=0.8)
        plot_ids(ax, df, scenario_row["test_ids"], DATASET_COLORS["test"], "Test", lw=1.4, alpha=0.8)
        ax.set_title(
            f"{dataset_label(dataset_version)}\n"
            f"n={len(train_ids)}",
            fontsize=11,
        )
        ax.set_xlabel("Calendar day")
        ax.grid(True, alpha=0.2)
        if ax is axes[0]:
            ax.set_ylabel("Capacity retention (%)")
        ax.legend(loc="best", fontsize=8, frameon=True)

    fig.suptitle(
        f"{scenario_row['scenario_name']} | {scenario_row['target_chemistry']} | "
        f"{scenario_row['target_temperature']}C | SOC{scenario_row['target_soc']}",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_fp, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_dir(OUTPUT_ROOT)
    ensure_dir(SCENARIO_PANEL_DIR)

    official_manifest = load_json(MANIFEST_FP)
    fewshot_manifest = {row["scenario_name"]: row for row in load_json(FEWSHOT_FP)}
    other_manifest = {row["scenario_name"]: row for row in load_json(OTHER_TEMPS_FP)}
    df = pd.read_json(DF_FP, lines=True)

    scenario_rows: List[Dict[str, object]] = []
    experiment_rows: List[Dict[str, object]] = []

    for _, entry in sorted(official_manifest.items()):
        sc = entry["scenario"]
        scenario_name = sc["name"]
        full_train = norm_ids(sc["explicit_train_ids"])
        fewshot_train = norm_ids(fewshot_manifest[scenario_name]["fewshot_train_ids"])
        other_train = norm_ids(other_manifest[scenario_name]["other_temps_train_ids"])
        val_ids = norm_ids(sc["explicit_val_ids"])
        test_ids = norm_ids(sc["explicit_test_ids"])

        row = {
            "scenario_name": scenario_name,
            "target_chemistry": sc["target_chemistry"],
            "target_temperature": int(sc["target_temperature"]),
            "target_soc": int(sc["target_soc"]),
            "full_data_train_ids": full_train,
            "fewshot_only_train_ids": fewshot_train,
            "other_temps_only_train_ids": other_train,
            "val_ids": val_ids,
            "test_ids": test_ids,
        }
        scenario_rows.append(row)

        for dataset_version, loss_version, experiment_name in EXPERIMENTS:
            train_ids = row[f"{dataset_version}_train_ids"]
            experiment_rows.append(
                {
                    "experiment_name": experiment_name,
                    "dataset_version": dataset_version,
                    "loss_version": loss_version,
                    "scenario_name": scenario_name,
                    "target_chemistry": sc["target_chemistry"],
                    "target_temperature": int(sc["target_temperature"]),
                    "target_soc": int(sc["target_soc"]),
                    "train_count": len(train_ids),
                    "val_count": len(val_ids),
                    "test_count": len(test_ids),
                    "train_ids": ",".join(train_ids),
                    "val_ids": ",".join(val_ids),
                    "test_ids": ",".join(test_ids),
                }
            )

        build_panel(
            df=df,
            scenario_row=row,
            out_fp=SCENARIO_PANEL_DIR / f"{scenario_name}_dataset_distribution.png",
        )

    exp_df = pd.DataFrame(experiment_rows)
    exp_df.to_csv(OUTPUT_ROOT / "task2_experiment_dataset_distribution.csv", index=False)

    mapping_df = pd.DataFrame(
        [
            {
                "experiment_name": experiment_name,
                "dataset_version": dataset_version,
                "loss_version": loss_version,
                "train_split_rule": {
                    "full_data": "official Task2 train split",
                    "fewshot_only": "target-temperature few-shot cells only",
                    "other_temps_only": "other two temperatures only",
                }[dataset_version],
                "val_test_rule": "same official val/test split",
            }
            for dataset_version, loss_version, experiment_name in EXPERIMENTS
        ]
    )
    mapping_df.to_csv(OUTPUT_ROOT / "task2_experiment_mapping.csv", index=False)

    summary_df = (
        exp_df.groupby(["experiment_name", "target_chemistry", "target_temperature", "target_soc"], as_index=False)[
            ["train_count", "val_count", "test_count"]
        ]
        .first()
        .sort_values(["target_chemistry", "target_soc", "target_temperature", "experiment_name"])
        .reset_index(drop=True)
    )
    summary_df.to_csv(OUTPUT_ROOT / "task2_experiment_dataset_distribution_summary.csv", index=False)

    readme = "\n".join(
        [
            "# Task2 Experiment Dataset Distribution",
            "",
            "This directory summarizes which data splits are used by each Task2 ablation experiment.",
            "",
            "## Included experiment families",
            "- full_data + plain_mse_direct / full_structured / monotonic_smoothness",
            "- fewshot_only + plain_mse_direct / full_structured / monotonic_smoothness",
            "- other_temps_only + plain_mse_direct / full_structured / monotonic_smoothness",
            "",
            "Within the same dataset version, the three loss variants share the same train/val/test split.",
            "",
            "## Outputs",
            f"- Experiment mapping: `{OUTPUT_ROOT / 'task2_experiment_mapping.csv'}`",
            f"- Full scenario-experiment table: `{OUTPUT_ROOT / 'task2_experiment_dataset_distribution.csv'}`",
            f"- Compact summary: `{OUTPUT_ROOT / 'task2_experiment_dataset_distribution_summary.csv'}`",
            f"- Scenario panels: `{SCENARIO_PANEL_DIR}`",
        ]
    )
    (OUTPUT_ROOT / "README.md").write_text(readme + "\n", encoding="utf-8")

    if ZIP_FP.exists():
        ZIP_FP.unlink()
    with zipfile.ZipFile(ZIP_FP, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for p in OUTPUT_ROOT.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(OUTPUT_ROOT.parent))

    print(f"Saved outputs to: {OUTPUT_ROOT}")
    print(f"Saved zip to: {ZIP_FP}")


if __name__ == "__main__":
    main()
