#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd


WORKSPACE = Path(__file__).resolve().parents[1]
OFFICIAL_OUTPUT_ROOT = WORKSPACE / "product" / "output"
FIXED_THRESHOLD = 0.96

LOSS_VARIANTS: Dict[str, Path | None] = {
    "mse_only": WORKSPACE / "models" / "gru_ablation_task1_task3_mse_only" / "battery_model.py",
    "full_structured": None,
    "wo_monotonicity": WORKSPACE / "models" / "gru_ablation_task1_task3_wo_monotonic" / "battery_model.py",
    "wo_seam": WORKSPACE / "models" / "gru_ablation_task1_task3_wo_seam" / "battery_model.py",
    "wo_slope": WORKSPACE / "models" / "gru_ablation_task1_task3_wo_slope" / "battery_model.py",
    "wo_smoothness": WORKSPACE / "models" / "gru_ablation_task1_task3_wo_smoothness" / "battery_model.py",
    "wo_tail": WORKSPACE / "models" / "gru_ablation_task1_task3_wo_tail" / "battery_model.py",
}

TASK_SPECS = {
    "task1": {
        "names": [
            "task1_24_soc50",
            "task1_24_soc100",
            "task1_45_soc50",
            "task1_45_soc100",
            "task1_60_soc50",
            "task1_60_soc100",
        ],
        "task_type": "task1_standard_gru",
        "output_root": OFFICIAL_OUTPUT_ROOT / "task1_loss_ablation_t96",
        "group_fields": ["target_temperature", "target_soc"],
    },
    "task3": {
        "names": [
            "task3_sparse_lco_soc50",
            "task3_sparse_lco_soc100",
            "task3_sparse_lfp_soc50",
            "task3_sparse_lfp_soc100",
            "task3_sparse_nca_soc50",
            "task3_sparse_nca_soc100",
            "task3_sparse_nmc_soc100",
        ],
        "task_type": "task3_holdout_chemistry",
        "output_root": OFFICIAL_OUTPUT_ROOT / "task3_loss_ablation_t96",
        "group_fields": ["target_cell_chemistry", "target_soc"],
    },
}


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_copy(src: Path, dst: Path) -> None:
    if src.exists():
        ensure_dir(dst.parent)
        shutil.copy2(src, dst)


def dataframe_to_markdown(df: pd.DataFrame, float_fmt: str = "{:.6f}") -> str:
    headers = list(df.columns)
    rows: List[List[str]] = []
    for _, row in df.iterrows():
        vals: List[str] = []
        for col in headers:
            val = row[col]
            if isinstance(val, float):
                vals.append(float_fmt.format(val))
            else:
                vals.append(str(val))
        rows.append(vals)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for vals in rows:
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def load_agent_module():
    import importlib.util
    import sys

    agent_fp = WORKSPACE / "agent.py"
    module_name = "task1_task3_loss_ablation_agent"
    spec = importlib.util.spec_from_file_location(module_name, agent_fp)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import agent module from {agent_fp}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def official_summary_path(name: str) -> Path:
    return OFFICIAL_OUTPUT_ROOT / name / "battery_aging_agent_summary.json"


def load_official_scenario(name: str):
    with open(official_summary_path(name), "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data["results"][0]["resolved_scenario"], data["results"][0]["result"]


def build_scenario(agent_mod, resolved: Dict[str, Any]):
    Scenario = agent_mod.Scenario
    return Scenario(
        name=resolved["name"],
        target_chemistry=resolved.get("target_chemistry"),
        target_cell_chemistry=resolved.get("target_cell_chemistry"),
        target_temperature=resolved.get("target_temperature"),
        target_soc=resolved.get("target_soc"),
        task_hint=resolved.get("task_hint"),
        infer_from_dataset=False,
        explicit_train_ids=resolved.get("explicit_train_ids"),
        explicit_val_ids=resolved.get("explicit_val_ids"),
        explicit_test_ids=resolved.get("explicit_test_ids"),
        explicit_final_train_ids=resolved.get("explicit_final_train_ids"),
        explicit_final_test_ids=resolved.get("explicit_final_test_ids"),
        explicit_source_chemistries=resolved.get("explicit_source_chemistries"),
        model_data_root=resolved.get("model_data_root"),
        model_df_path=resolved.get("model_df_path"),
    )


def custom_paths(base_paths, out_root: Path, model_py: Path):
    return replace(
        base_paths,
        agent_out_dir=str(out_root),
        gru_dir=str(model_py.parent),
        gru_model_py=str(model_py),
    )


def copy_curve_comparisons(compare_root: Path, loss_version: str, result: Dict[str, Any]) -> None:
    target_root = compare_root / loss_version
    for src in result.get("test_curve_plots", []):
        safe_copy(Path(src), target_root / "test_curves" / Path(src).name)
    for src in result.get("val_curve_plots", []):
        safe_copy(Path(src), target_root / "val_curves" / Path(src).name)


def copy_official_curves(compare_root: Path, loss_version: str, official_result: Dict[str, Any]) -> None:
    copy_curve_comparisons(compare_root, loss_version, official_result)


def aggregate_group(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for keys, sub in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: key for col, key in zip(group_cols, keys)}
        row["n_scenarios"] = int(len(sub))
        row["test_rmse"] = float(sub["test_rmse"].mean())
        row["test_mae"] = float(sub["test_mae"].mean())
        valid_eol = pd.to_numeric(sub["test_eol90_mae_days"], errors="coerce")
        row["test_eol90_mae_days"] = float(valid_eol.mean()) if valid_eol.notna().any() else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_and_write(task_key: str, matrix_rows: List[Dict[str, Any]], meta_rows: List[Dict[str, Any]], output_root: Path) -> None:
    meta_df = pd.DataFrame(meta_rows)
    meta_df.to_csv(output_root / "scenario_manifest.csv", index=False)

    matrix_df = pd.DataFrame(matrix_rows).sort_values(["loss_version", "scenario_name"]).reset_index(drop=True)
    matrix_df.to_csv(output_root / f"{task_key}_loss_ablation_matrix.csv", index=False)

    agg_overall = aggregate_group(matrix_df, ["loss_version"]).assign(group="overall")
    if task_key == "task1":
        agg_temp = aggregate_group(matrix_df, ["target_temperature", "loss_version"]).assign(
            group=lambda x: x["target_temperature"].map(lambda v: f"{int(v)}C")
        ).drop(columns=["target_temperature"])
        agg_soc = aggregate_group(matrix_df, ["target_soc", "loss_version"]).assign(
            group=lambda x: x["target_soc"].map(lambda v: f"SOC{int(v)}")
        ).drop(columns=["target_soc"])
        agg = pd.concat([agg_overall, agg_temp, agg_soc], ignore_index=True, sort=False)
    else:
        agg_chem = aggregate_group(matrix_df, ["target_cell_chemistry", "loss_version"]).rename(
            columns={"target_cell_chemistry": "group"}
        )
        agg_soc = aggregate_group(matrix_df, ["target_soc", "loss_version"]).assign(
            group=lambda x: x["target_soc"].map(lambda v: f"SOC{int(v)}")
        ).drop(columns=["target_soc"])
        agg = pd.concat([agg_overall, agg_chem, agg_soc], ignore_index=True, sort=False)

    cols = ["group", "loss_version", "n_scenarios", "test_rmse", "test_mae", "test_eol90_mae_days"]
    agg = agg[cols]
    agg.to_csv(output_root / f"{task_key}_loss_ablation_aggregate.csv", index=False)

    comparison = agg.pivot(index="group", columns="loss_version", values=["test_rmse", "test_mae", "test_eol90_mae_days"])
    comparison.columns = [f"{metric}_{loss}" for metric, loss in comparison.columns]
    comparison = comparison.reset_index()
    comparison.to_csv(output_root / f"{task_key}_loss_ablation_comparison.csv", index=False)

    overall = agg[agg["group"] == "overall"].copy()
    tex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{task_key.upper()} full-dataset loss ablation at seen SOH = 0.96.}}",
        f"\\label{{tab:{task_key}_loss_ablation_t96}}",
        "\\begin{tabular}{lccc}",
        "\\hline",
        "\\textbf{Loss} & \\textbf{RMSE} & \\textbf{MAE} & \\textbf{EOL90} \\\\",
        "\\hline",
    ]
    for _, row in overall.iterrows():
        tex_lines.append(
            f"{row['loss_version']} & {row['test_rmse']:.6f} & {row['test_mae']:.6f} & {row['test_eol90_mae_days']:.2f} \\\\"
        )
    tex_lines += ["\\hline", "\\end{tabular}", "\\end{table}"]
    (output_root / f"{task_key}_loss_ablation_table.tex").write_text("\n".join(tex_lines), encoding="utf-8")

    readme = [
        f"# {task_key.upper()} Loss Ablation (t96)",
        "",
        "This directory contains full-dataset GRU loss ablation results with seen SOH fixed at 0.96.",
        "",
        "Loss variants:",
        "- mse_only",
        "- full_structured",
        "- wo_monotonicity",
        "- wo_seam",
        "- wo_slope",
        "- wo_smoothness",
        "- wo_tail",
        "",
        "## Aggregate",
        "",
        dataframe_to_markdown(agg.fillna('NaN')),
    ]
    (output_root / "README.md").write_text("\n".join(readme), encoding="utf-8")


def run_task(task_key: str) -> None:
    spec = TASK_SPECS[task_key]
    output_root: Path = spec["output_root"]
    runs_root = output_root / "runs"
    curves_root = output_root / "curve_comparisons"
    ensure_dir(output_root)
    ensure_dir(runs_root)
    ensure_dir(curves_root)

    agent_mod = load_agent_module()
    AgentPaths = agent_mod.AgentPaths
    AgentConfig = agent_mod.AgentConfig
    BatteryAgingPredictionAgent = agent_mod.BatteryAgingPredictionAgent
    base_paths = AgentPaths.defaults(WORKSPACE)

    official_data: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    scenarios = []
    meta_rows: List[Dict[str, Any]] = []
    for name in spec["names"]:
        resolved, official_result = load_official_scenario(name)
        official_data[name] = (resolved, official_result)
        scenarios.append(build_scenario(agent_mod, resolved))
        meta_rows.append(
            {
                "scenario_name": name,
                "target_chemistry": resolved.get("target_chemistry"),
                "target_cell_chemistry": resolved.get("target_cell_chemistry"),
                "target_temperature": resolved.get("target_temperature"),
                "target_soc": resolved.get("target_soc"),
                "train_count": len(resolved.get("explicit_train_ids") or []),
                "val_count": len(resolved.get("explicit_val_ids") or []),
                "test_count": len(resolved.get("explicit_test_ids") or []),
            }
        )

    matrix_rows: List[Dict[str, Any]] = []

    for scenario in scenarios:
        resolved, official_result = official_data[scenario.name]
        matrix_rows.append(
            {
                "scenario_name": scenario.name,
                "loss_version": "full_structured",
                "target_chemistry": resolved.get("target_chemistry"),
                "target_cell_chemistry": resolved.get("target_cell_chemistry"),
                "target_temperature": resolved.get("target_temperature"),
                "target_soc": resolved.get("target_soc"),
                "train_count": len(resolved.get("explicit_train_ids") or []),
                "test_rmse": official_result["test_rmse"],
                "test_mae": official_result["test_mae"],
                "test_eol90_mae_days": official_result["test_eol90_mae_days"],
                "val_rmse": official_result["val_rmse"],
                "val_mae": official_result["val_mae"],
                "val_eol90_mae_days": official_result["val_eol90_mae_days"],
                "test_curve_count": len(official_result.get("test_curve_plots", [])),
                "run_dir": official_result.get("chosen_output_dir"),
            }
        )
        copy_official_curves(curves_root / scenario.name, "full_structured", official_result)

    for loss_version, model_py in LOSS_VARIANTS.items():
        summary_fp = output_root / f"{loss_version}_run_summary.json"
        if loss_version == "full_structured":
            with open(summary_fp, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "task": task_key,
                        "loss_version": loss_version,
                        "results": [{"scenario_label": name, "result": official_data[name][1]} for name in spec["names"]],
                    },
                    fh,
                    ensure_ascii=False,
                    indent=2,
                )
            continue

        if summary_fp.exists():
            with open(summary_fp, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        else:
            payload = {"task": task_key, "loss_version": loss_version, "results": []}
        done = {item["scenario_label"] for item in payload["results"]}

        custom = custom_paths(base_paths, runs_root / loss_version, model_py)
        config = AgentConfig()
        config.task1_early_pred_threshold = FIXED_THRESHOLD
        config.task3_early_pred_threshold = FIXED_THRESHOLD
        config.early_pred_threshold = FIXED_THRESHOLD
        agent = BatteryAgingPredictionAgent(paths=custom, config=config)

        for scenario in scenarios:
            if scenario.name in done:
                continue
            scenario_out = runs_root / loss_version / scenario.name
            if scenario_out.exists():
                shutil.rmtree(scenario_out)
            ensure_dir(scenario_out)
            result = agent.run_gru_pipeline(scenario, spec["task_type"], str(scenario_out))
            payload["results"].append({"scenario_label": scenario.name, "result": result})
            with open(summary_fp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
            copy_curve_comparisons(curves_root / scenario.name, loss_version, result)

        for item in payload["results"]:
            result = item["result"]
            resolved = official_data[item["scenario_label"]][0]
            matrix_rows.append(
                {
                    "scenario_name": item["scenario_label"],
                    "loss_version": loss_version,
                    "target_chemistry": resolved.get("target_chemistry"),
                    "target_cell_chemistry": resolved.get("target_cell_chemistry"),
                    "target_temperature": resolved.get("target_temperature"),
                    "target_soc": resolved.get("target_soc"),
                    "train_count": len(resolved.get("explicit_train_ids") or []),
                    "test_rmse": result["test_rmse"],
                    "test_mae": result["test_mae"],
                    "test_eol90_mae_days": result["test_eol90_mae_days"],
                    "val_rmse": result["val_rmse"],
                    "val_mae": result["val_mae"],
                    "val_eol90_mae_days": result["val_eol90_mae_days"],
                    "test_curve_count": len(result.get("test_curve_plots", [])),
                    "run_dir": result.get("chosen_output_dir"),
                }
            )

    summarize_and_write(task_key, matrix_rows, meta_rows, output_root)


def main() -> None:
    run_task("task1")
    run_task("task3")


if __name__ == "__main__":
    main()
