#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd


WORKSPACE = Path(__file__).resolve().parents[1]
MANIFEST_FP = WORKSPACE / "product" / "test_inputs" / "task2_multichem_bundle_manifest.json"
OFFICIAL_OUTPUT_ROOT = WORKSPACE / "product" / "output"
OUTPUT_ROOT = OFFICIAL_OUTPUT_ROOT / "task2_loss_component_ablation_t96"
RUNS_ROOT = OUTPUT_ROOT / "runs"
DATA_ROOTS = OUTPUT_ROOT / "isolated_training_data"
CURVE_COMPARE_ROOT = OUTPUT_ROOT / "curve_comparisons"
FIXED_THRESHOLD = 0.96

LOSS_VARIANTS: Dict[str, str] = {
    "wo_slope": str(WORKSPACE / "models" / "gru_ablation_wo_slope" / "battery_model.py"),
    "wo_seam": str(WORKSPACE / "models" / "gru_ablation_wo_seam" / "battery_model.py"),
    "wo_tail": str(WORKSPACE / "models" / "gru_ablation_wo_tail" / "battery_model.py"),
    "wo_monotonic": str(WORKSPACE / "models" / "gru_ablation_wo_monotonic" / "battery_model.py"),
    "wo_smoothness": str(WORKSPACE / "models" / "gru_ablation_wo_smoothness" / "battery_model.py"),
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
    module_name = "task2_loss_component_ablation_agent"
    spec = importlib.util.spec_from_file_location(module_name, agent_fp)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import agent module from {agent_fp}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def build_isolated_training_root(base_paths, loss_version: str) -> Path:
    root = DATA_ROOTS / loss_version
    ensure_dir(root / "Results_selection")
    ensure_dir(root / "json_files")
    soh_link = root / "json_files" / "soh_files"
    if not (soh_link.exists() or soh_link.is_symlink()):
        soh_link.symlink_to(Path(base_paths.soh_dir), target_is_directory=True)
    return root


def build_scenario_objects(agent_mod, manifest: Dict[str, Any], data_root: Path) -> Tuple[List[Any], List[Dict[str, Any]]]:
    Scenario = agent_mod.Scenario
    scenarios: List[Any] = []
    meta_rows: List[Dict[str, Any]] = []
    for bundle_name, entry in sorted(manifest.items()):
        scenario = entry["scenario"]
        scenario_obj = Scenario(
            name=scenario["name"],
            target_chemistry=scenario["target_chemistry"],
            target_temperature=scenario["target_temperature"],
            target_soc=scenario["target_soc"],
            task_hint="task2",
            explicit_train_ids=scenario["explicit_train_ids"],
            explicit_val_ids=scenario["explicit_val_ids"],
            explicit_test_ids=scenario["explicit_test_ids"],
            explicit_final_train_ids=scenario["explicit_final_train_ids"],
            explicit_final_test_ids=scenario["explicit_final_test_ids"],
            model_data_root=str(data_root),
            model_df_path=scenario.get("model_df_path"),
        )
        scenarios.append(scenario_obj)
        meta_rows.append(
            {
                "bundle_name": bundle_name,
                "scenario_name": scenario["name"],
                "target_chemistry": scenario["target_chemistry"],
                "target_temperature": scenario["target_temperature"],
                "target_soc": scenario["target_soc"],
                "train_count": len(scenario["explicit_train_ids"]),
                "val_count": len(scenario["explicit_val_ids"]),
                "test_count": len(scenario["explicit_test_ids"]),
            }
        )
    return scenarios, meta_rows


def custom_paths_for_loss(base_paths, output_root: Path, data_root: Path, model_py: str):
    model_fp = Path(model_py)
    return replace(
        base_paths,
        gru_dir=str(model_fp.parent),
        gru_model_py=str(model_fp),
        agent_out_dir=str(output_root),
        task2_training_data_root=str(data_root),
        train_set_json=str(data_root / "Results_selection" / "train_set.json"),
        test_set_json=str(data_root / "Results_selection" / "test_set.json"),
        soh_dir=str(data_root / "json_files" / "soh_files"),
    )


def run_gru_pipeline_fixed_threshold(agent_mod, agent, scenario, task_type: str, scenario_out_dir: str, fixed_threshold: float) -> Dict[str, Any]:
    ensure_dir(Path(scenario_out_dir))
    bundle = agent._get_gru_split_bundle(scenario, task_type)

    validation = agent._run_gru_pass(
        train_ids=bundle["train_ids"],
        test_ids=bundle["val_ids"],
        save_prefix="agent_val_predicted",
        data_root=scenario.model_data_root,
        early_pred_threshold=fixed_threshold,
        curve_out_dir=os.path.join(scenario_out_dir, "val_curves"),
        trace_out_dir=os.path.join(scenario_out_dir, "val_trace"),
        known_threshold=fixed_threshold,
        task_type=task_type,
    )
    final_eval = agent._run_gru_pass(
        train_ids=bundle["final_train_ids"],
        test_ids=bundle["final_test_ids"],
        save_prefix="agent_test_predicted",
        data_root=scenario.model_data_root,
        early_pred_threshold=fixed_threshold,
        curve_out_dir=os.path.join(scenario_out_dir, "test_curves"),
        trace_out_dir=os.path.join(scenario_out_dir, "test_trace"),
        known_threshold=fixed_threshold,
        task_type=task_type,
        model_artifact_dir=os.path.join(scenario_out_dir, "model_artifacts"),
    )

    val_json_copy = os.path.join(scenario_out_dir, Path(validation["prediction_json"]).name)
    test_json_copy = os.path.join(scenario_out_dir, Path(final_eval["prediction_json"]).name)
    shutil.copy2(validation["prediction_json"], val_json_copy)
    shutil.copy2(final_eval["prediction_json"], test_json_copy)
    val_q_metrics = agent_mod.compute_q_metrics_from_prediction_json(val_json_copy)
    test_q_metrics = agent_mod.compute_q_metrics_from_prediction_json(test_json_copy)
    val_eol_metrics = agent_mod.summarize_eol_metrics(
        agent_mod.build_eol_metrics_from_prediction_json(val_json_copy, threshold=0.90)
    )
    test_eol_metrics = agent_mod.summarize_eol_metrics(
        agent_mod.build_eol_metrics_from_prediction_json(test_json_copy, threshold=0.90)
    )

    out = {
        "model_name": "GRU",
        "task_type": task_type,
        "chosen_output_dir": scenario_out_dir,
        "split_mode": bundle.get("metadata", {}).get("mode"),
        "source_chemistries": bundle.get("metadata", {}).get("source_chemistries"),
        "train_ids": bundle["train_ids"],
        "val_ids": bundle["val_ids"],
        "test_ids": bundle["val_ids"],
        "final_train_ids": bundle["final_train_ids"],
        "final_test_ids": bundle["final_test_ids"],
        "val_rmse": validation["rmse_q"],
        "test_rmse": final_eval["rmse_q"],
        "val_mae": val_q_metrics["mae_q"],
        "test_mae": test_q_metrics["mae_q"],
        "val_eol90_mae_days": val_eol_metrics["eol90_mae_days"],
        "test_eol90_mae_days": test_eol_metrics["eol90_mae_days"],
        "val_rmse_days": validation["rmse_days"],
        "test_rmse_days": final_eval["rmse_days"],
        "val_q_coverage": validation["q_coverage"],
        "test_q_coverage": final_eval["q_coverage"],
        "val_prediction_json": val_json_copy,
        "test_prediction_json": test_json_copy,
        "val_curve_plots": validation["curve_plots"],
        "test_curve_plots": final_eval["curve_plots"],
        "val_trace_json": validation["trace_json"],
        "test_trace_json": final_eval["trace_json"],
        "val_history_length": validation["history_length"],
        "test_history_length": final_eval["history_length"],
        "val_final_train_loss": validation["final_train_loss"],
        "val_final_val_loss": validation["final_val_loss"],
        "test_final_train_loss": final_eval["final_train_loss"],
        "test_final_val_loss": final_eval["final_val_loss"],
        "val_augmentation_count": validation["augmentation_count"],
        "test_augmentation_count": final_eval["augmentation_count"],
        "model_artifacts": final_eval["model_artifacts"],
    }
    panel_paths = agent.build_scenario_visualizations(
        scenario_label=scenario.name,
        result=out,
        scenario_out_dir=str(scenario_out_dir),
    )
    out["scenario_visualizations"] = panel_paths
    return out


def run_gru_only_set(agent_mod, paths, config, scenarios: List[Any], summary_fp: Path | None = None) -> Dict[str, Any]:
    BatteryAgingPredictionAgent = agent_mod.BatteryAgingPredictionAgent
    agent = BatteryAgingPredictionAgent(paths=paths, config=config)
    results: List[Dict[str, Any]] = []
    existing_by_label: Dict[str, Dict[str, Any]] = {}
    if summary_fp is not None and summary_fp.exists():
        with open(summary_fp, "r", encoding="utf-8") as fh:
            existing_payload = json.load(fh)
        for item in existing_payload.get("results", []):
            existing_by_label[item["scenario_label"]] = item
        results = list(existing_payload.get("results", []))
    for scenario in scenarios:
        scenario_label = scenario.name
        if scenario_label in existing_by_label:
            continue
        scenario_out_dir = Path(paths.agent_out_dir) / scenario_label
        if scenario_out_dir.exists():
            shutil.rmtree(scenario_out_dir)
        ensure_dir(scenario_out_dir)
        result = run_gru_pipeline_fixed_threshold(
            agent_mod,
            agent,
            scenario,
            "task2_sparse_temperature",
            str(scenario_out_dir),
            fixed_threshold=FIXED_THRESHOLD,
        )
        result["selected_model"] = "GRU"
        result["routing_reason"] = {
            "task": "task2_sparse_temperature",
            "selection_metric": "gru_only_loss_component_ablation",
            "decision_reason": "forced_gru_only_component_ablation",
            "target_temperature": scenario.target_temperature,
            "target_chemistry": scenario.target_chemistry,
            "target_soc": scenario.target_soc,
            "loss_version": Path(paths.gru_model_py).parent.name,
        }
        results.append(
            {
                "scenario_label": scenario_label,
                "task_type": "task2_sparse_temperature",
                "selected_model": "GRU",
                "result": result,
            }
        )
        if summary_fp is not None:
            with open(summary_fp, "w", encoding="utf-8") as fh:
                json.dump({"results": results}, fh, ensure_ascii=False, indent=2)
    return {"results": results}


def load_official_structured_results() -> Dict[str, Dict[str, Any]]:
    results_by_name: Dict[str, Dict[str, Any]] = {}
    with open(MANIFEST_FP, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    for _, entry in sorted(manifest.items()):
        scenario_name = entry["scenario"]["name"]
        fp = OFFICIAL_OUTPUT_ROOT / scenario_name / "battery_aging_agent_summary.json"
        payload = json.load(open(fp))
        results_by_name[scenario_name] = payload["results"][0]
    return results_by_name


def main() -> None:
    ensure_dir(OUTPUT_ROOT)
    ensure_dir(RUNS_ROOT)
    ensure_dir(CURVE_COMPARE_ROOT)

    agent_mod = load_agent_module()
    AgentPaths = agent_mod.AgentPaths
    AgentConfig = agent_mod.AgentConfig
    base_paths = AgentPaths.defaults(WORKSPACE)
    manifest = json.load(open(MANIFEST_FP))
    config = AgentConfig()

    all_meta_rows: List[Dict[str, Any]] = []
    results_by_loss: Dict[str, Dict[str, Any]] = {}
    for loss_version, model_py in LOSS_VARIANTS.items():
        data_root = build_isolated_training_root(base_paths, loss_version)
        scenarios, meta_rows = build_scenario_objects(agent_mod, manifest, data_root)
        for row in meta_rows:
            row["loss_version"] = loss_version
        all_meta_rows.extend(meta_rows)
        paths = custom_paths_for_loss(
            base_paths=base_paths,
            output_root=RUNS_ROOT / loss_version,
            data_root=data_root,
            model_py=model_py,
        )
        summary_fp = OUTPUT_ROOT / f"{loss_version}_run_summary.json"
        results_by_loss[loss_version] = run_gru_only_set(agent_mod, paths, config, scenarios, summary_fp)

    (OUTPUT_ROOT / "scenario_manifest.json").write_text(json.dumps(all_meta_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    official_by_name = load_official_structured_results()
    matrix_rows: List[Dict[str, Any]] = []
    compare_rows: List[Dict[str, Any]] = []
    run_maps = {loss: {x["scenario_label"]: x for x in payload["results"]} for loss, payload in results_by_loss.items()}

    for _, entry in sorted(manifest.items()):
        scenario = entry["scenario"]
        scenario_name = scenario["name"]
        official_item = official_by_name[scenario_name]
        official_result = official_item["result"]
        compare_row = {
            "scenario_name": scenario_name,
            "target_chemistry": scenario["target_chemistry"],
            "target_temperature": scenario["target_temperature"],
            "target_soc": scenario["target_soc"],
            "full_structured_test_rmse": official_result["test_rmse"],
            "full_structured_test_mae": official_result["test_mae"],
            "full_structured_test_eol90_mae_days": official_result.get("test_eol90_mae_days"),
        }
        matrix_rows.append(
            {
                "loss_version": "full_structured",
                "scenario_name": scenario_name,
                "target_chemistry": scenario["target_chemistry"],
                "target_temperature": scenario["target_temperature"],
                "target_soc": scenario["target_soc"],
                "test_rmse": official_result["test_rmse"],
                "test_mae": official_result["test_mae"],
                "test_eol90_mae_days": official_result.get("test_eol90_mae_days"),
                "val_rmse": official_result["val_rmse"],
                "val_mae": official_result["val_mae"],
                "val_eol90_mae_days": official_result.get("val_eol90_mae_days"),
                "run_dir": official_result["chosen_output_dir"],
            }
        )
        for fp in official_result.get("test_curve_plots") or []:
            safe_copy(Path(fp), CURVE_COMPARE_ROOT / scenario_name / "full_structured" / Path(fp).name)

        for loss_version in LOSS_VARIANTS:
            item = run_maps[loss_version][scenario_name]
            result = item["result"]
            compare_row[f"{loss_version}_test_rmse"] = result["test_rmse"]
            compare_row[f"{loss_version}_test_mae"] = result["test_mae"]
            compare_row[f"{loss_version}_test_eol90_mae_days"] = result.get("test_eol90_mae_days")
            matrix_rows.append(
                {
                    "loss_version": loss_version,
                    "scenario_name": scenario_name,
                    "target_chemistry": scenario["target_chemistry"],
                    "target_temperature": scenario["target_temperature"],
                    "target_soc": scenario["target_soc"],
                    "test_rmse": result["test_rmse"],
                    "test_mae": result["test_mae"],
                    "test_eol90_mae_days": result.get("test_eol90_mae_days"),
                    "val_rmse": result["val_rmse"],
                    "val_mae": result["val_mae"],
                    "val_eol90_mae_days": result.get("val_eol90_mae_days"),
                    "run_dir": result["chosen_output_dir"],
                }
            )
            for fp in result.get("test_curve_plots") or []:
                safe_copy(Path(fp), CURVE_COMPARE_ROOT / scenario_name / loss_version / Path(fp).name)
        compare_rows.append(compare_row)

    matrix_df = pd.DataFrame(matrix_rows).sort_values(
        ["target_temperature", "target_chemistry", "target_soc", "loss_version"]
    ).reset_index(drop=True)
    matrix_df.to_csv(OUTPUT_ROOT / "task2_loss_component_ablation_matrix.csv", index=False)

    aggregate_rows: List[Dict[str, Any]] = []
    for temp, temp_df in matrix_df.groupby("target_temperature"):
        for loss_version, loss_df in temp_df.groupby("loss_version"):
            aggregate_rows.append(
                {
                    "group": f"{int(temp)}C_sparse",
                    "loss_version": loss_version,
                    "n_scenarios": int(len(loss_df)),
                    "test_rmse": float(loss_df["test_rmse"].mean()),
                    "test_mae": float(loss_df["test_mae"].mean()),
                    "test_eol90_mae_days": float(loss_df["test_eol90_mae_days"].mean()),
                }
            )
    for loss_version, loss_df in matrix_df.groupby("loss_version"):
        aggregate_rows.append(
            {
                "group": "overall",
                "loss_version": loss_version,
                "n_scenarios": int(len(loss_df)),
                "test_rmse": float(loss_df["test_rmse"].mean()),
                "test_mae": float(loss_df["test_mae"].mean()),
                "test_eol90_mae_days": float(loss_df["test_eol90_mae_days"].mean()),
            }
        )
    aggregate_df = pd.DataFrame(aggregate_rows)
    aggregate_df.to_csv(OUTPUT_ROOT / "task2_loss_component_ablation_aggregate.csv", index=False)

    comparison_df = pd.DataFrame(compare_rows).sort_values(
        ["target_temperature", "target_chemistry", "target_soc"]
    ).reset_index(drop=True)
    comparison_df.to_csv(OUTPUT_ROOT / "task2_loss_component_ablation_comparison.csv", index=False)

    latex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Task2 final-dataset loss-component ablation at the 0.96 prediction threshold. Results are averaged over the 18 sparse-temperature scenarios.}",
        r"\label{tab:task2_loss_component_ablation}",
        r"\begin{tabular}{lccc}",
        r"\hline",
        r"\textbf{Loss} & \textbf{RMSE} & \textbf{MAE} & \textbf{EOL90} \\",
        r"\hline",
    ]
    overall_df = aggregate_df[aggregate_df["group"] == "overall"]
    order = ["full_structured", "wo_slope", "wo_seam", "wo_tail", "wo_monotonic", "wo_smoothness"]
    overall_df = overall_df.set_index("loss_version").loc[order].reset_index()
    for _, row in overall_df.iterrows():
        latex_lines.append(
            f"{row['loss_version']} & {row['test_rmse']:.6f} & {row['test_mae']:.6f} & {row['test_eol90_mae_days']:.2f} \\\\"
        )
    latex_lines.extend([r"\hline", r"\end{tabular}", r"\end{table}"])
    (OUTPUT_ROOT / "task2_loss_component_ablation_table.tex").write_text("\n".join(latex_lines) + "\n", encoding="utf-8")

    readme = "\n".join(
        [
            "# Task2 Loss-Component Ablation (final dataset, t96)",
            "",
            "This ablation keeps the Task2 final training dataset fixed and removes one loss component at a time from the full structured GRU objective.",
            "",
            f"- Fixed early prediction threshold: `{FIXED_THRESHOLD}`",
            "- Dataset setting: official Task2 final training data",
            "- Losses compared: `full_structured`, `wo_slope`, `wo_seam`, `wo_tail`, `wo_monotonic`, `wo_smoothness`",
            "",
            "## Outputs",
            f"- Matrix CSV: `{OUTPUT_ROOT / 'task2_loss_component_ablation_matrix.csv'}`",
            f"- Aggregate CSV: `{OUTPUT_ROOT / 'task2_loss_component_ablation_aggregate.csv'}`",
            f"- Comparison CSV: `{OUTPUT_ROOT / 'task2_loss_component_ablation_comparison.csv'}`",
            f"- LaTeX table: `{OUTPUT_ROOT / 'task2_loss_component_ablation_table.tex'}`",
            f"- Curve comparisons: `{CURVE_COMPARE_ROOT}`",
            "",
            "## Aggregate",
            "",
            dataframe_to_markdown(aggregate_df),
        ]
    )
    (OUTPUT_ROOT / "README.md").write_text(readme + "\n", encoding="utf-8")

    print(f"Saved outputs to: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
