#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


WORKSPACE = Path(__file__).resolve().parents[1]
MANIFEST_FP = WORKSPACE / "product" / "test_inputs" / "task2_multichem_bundle_manifest.json"
OFFICIAL_OUTPUT_ROOT = WORKSPACE / "product" / "output"
OUTPUT_ROOT = WORKSPACE / "product" / "output" / "task2_other_temps_only_gru_ablation"
ISOLATED_DATA_ROOT = OUTPUT_ROOT / "isolated_training_data"
RUNS_ROOT = OUTPUT_ROOT / "runs"
CURVE_COMPARE_ROOT = OUTPUT_ROOT / "curve_comparisons"
FIXED_THRESHOLD = 0.96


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
    module_name = "task2_other_temps_only_ablation_agent"
    spec = importlib.util.spec_from_file_location(module_name, agent_fp)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import agent module from {agent_fp}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def build_isolated_training_root(base_paths) -> None:
    ensure_dir(ISOLATED_DATA_ROOT / "Results_selection")
    ensure_dir(ISOLATED_DATA_ROOT / "json_files")

    soh_link = ISOLATED_DATA_ROOT / "json_files" / "soh_files"
    if soh_link.exists() or soh_link.is_symlink():
        return
    soh_link.symlink_to(Path(base_paths.soh_dir), target_is_directory=True)


def filter_other_temps_train_ids(df: pd.DataFrame, scenario: Dict[str, Any]) -> List[Any]:
    train_ids = scenario["explicit_train_ids"]
    train_id_str = {str(x) for x in train_ids}
    sub = df[df["Cell_id"].astype(str).isin(train_id_str)].copy()
    keep_rows = sub[sub["Temperature"].astype(float) != float(scenario["target_temperature"])]
    keep = {str(x) for x in keep_rows["Cell_id"].drop_duplicates().tolist()}
    return [x for x in train_ids if str(x) in keep]


def scenario_to_official_summary_fp(scenario_name: str) -> Path:
    return OFFICIAL_OUTPUT_ROOT / scenario_name / "battery_aging_agent_summary.json"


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


def main() -> None:
    ensure_dir(OUTPUT_ROOT)
    ensure_dir(RUNS_ROOT)
    ensure_dir(CURVE_COMPARE_ROOT)

    agent_mod = load_agent_module()
    AgentPaths = agent_mod.AgentPaths
    AgentConfig = agent_mod.AgentConfig
    Scenario = agent_mod.Scenario
    BatteryAgingPredictionAgent = agent_mod.BatteryAgingPredictionAgent

    base_paths = AgentPaths.defaults(WORKSPACE)
    build_isolated_training_root(base_paths)

    config = AgentConfig()
    custom_paths = replace(
        base_paths,
        task2_training_data_root=str(ISOLATED_DATA_ROOT),
        train_set_json=str(ISOLATED_DATA_ROOT / "Results_selection" / "train_set.json"),
        test_set_json=str(ISOLATED_DATA_ROOT / "Results_selection" / "test_set.json"),
        soh_dir=str(ISOLATED_DATA_ROOT / "json_files" / "soh_files"),
        agent_out_dir=str(RUNS_ROOT),
        gru_dir=str(WORKSPACE / "models" / "gru_task1_original_like"),
        gru_model_py=str(WORKSPACE / "models" / "gru_task1_original_like" / "battery_model.py"),
    )

    with open(MANIFEST_FP, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    df = pd.read_json(base_paths.task2_df_cal_enhanced, lines=True)

    scenarios: List[Any] = []
    scenario_meta_rows: List[Dict[str, Any]] = []
    for bundle_name, entry in sorted(manifest.items()):
        scenario = entry["scenario"]
        other_temp_ids = filter_other_temps_train_ids(df, scenario)
        scenario_obj = Scenario(
            name=scenario["name"],
            target_chemistry=scenario["target_chemistry"],
            target_temperature=scenario["target_temperature"],
            target_soc=scenario["target_soc"],
            task_hint="task2",
            explicit_train_ids=other_temp_ids,
            explicit_val_ids=scenario["explicit_val_ids"],
            explicit_test_ids=scenario["explicit_test_ids"],
            explicit_final_train_ids=other_temp_ids,
            explicit_final_test_ids=scenario["explicit_test_ids"],
            model_data_root=str(ISOLATED_DATA_ROOT),
            model_df_path=scenario.get("model_df_path") or base_paths.task2_df_cal_enhanced,
        )
        scenarios.append(scenario_obj)
        scenario_meta_rows.append(
            {
                "bundle_name": bundle_name,
                "scenario_name": scenario["name"],
                "target_chemistry": scenario["target_chemistry"],
                "target_temperature": scenario["target_temperature"],
                "target_soc": scenario["target_soc"],
                "other_temps_train_ids": other_temp_ids,
                "other_temps_train_count": len(other_temp_ids),
                "val_count": len(scenario["explicit_val_ids"]),
                "test_count": len(scenario["explicit_test_ids"]),
            }
        )

    with open(OUTPUT_ROOT / "scenario_other_temps_only_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(scenario_meta_rows, fh, ensure_ascii=False, indent=2)

    agent = BatteryAgingPredictionAgent(paths=custom_paths, config=config)

    run_results: List[Dict[str, Any]] = []
    selection_rows: List[Dict[str, Any]] = []
    for scenario in scenarios:
        scenario_label = scenario.name
        scenario_out_dir = RUNS_ROOT / scenario_label
        if scenario_out_dir.exists():
            shutil.rmtree(scenario_out_dir)
        ensure_dir(scenario_out_dir)

        result = run_gru_pipeline_fixed_threshold(
            agent_mod=agent_mod,
            agent=agent,
            scenario=scenario,
            task_type="task2_sparse_temperature",
            scenario_out_dir=str(scenario_out_dir),
            fixed_threshold=FIXED_THRESHOLD,
        )
        result["selected_model"] = "GRU"
        result["routing_reason"] = {
            "task": "task2_sparse_temperature",
            "selection_metric": "gru_only_other_temps_only_ablation",
            "decision_reason": "forced_gru_only_ablation",
            "target_temperature": scenario.target_temperature,
            "target_chemistry": scenario.target_chemistry,
            "target_soc": scenario.target_soc,
            "early_pred_threshold": FIXED_THRESHOLD,
        }
        result["scenario_visualizations"] = agent.build_scenario_visualizations(
            scenario_label=scenario_label,
            result=result,
            scenario_out_dir=str(scenario_out_dir),
        )
        payload = {
            "scenario_label": scenario_label,
            "task_type": "task2_sparse_temperature",
            "selected_model": "GRU",
            "resolved_scenario": {
                "name": scenario.name,
                "target_chemistry": scenario.target_chemistry,
                "target_temperature": scenario.target_temperature,
                "target_soc": scenario.target_soc,
                "task_hint": scenario.task_hint,
                "explicit_train_ids": scenario.explicit_train_ids,
                "explicit_val_ids": scenario.explicit_val_ids,
                "explicit_test_ids": scenario.explicit_test_ids,
                "explicit_final_train_ids": scenario.explicit_final_train_ids,
                "explicit_final_test_ids": scenario.explicit_final_test_ids,
                "model_data_root": scenario.model_data_root,
                "model_df_path": scenario.model_df_path,
            },
            "profile": {
                "target_temperature": scenario.target_temperature,
                "target_chemistry": scenario.target_chemistry,
                "target_soc": scenario.target_soc,
            },
            "result": result,
        }
        run_results.append(payload)
        selection_rows.append(
            {
                "scenario_label": scenario_label,
                "task_type": "task2_sparse_temperature",
                "selected_model": "GRU",
                "selected_test_rmse": result["test_rmse"],
                "target_chemistry": scenario.target_chemistry,
                "target_temperature": scenario.target_temperature,
                "target_soc": scenario.target_soc,
            }
        )

    output = {
        "paths": custom_paths.__dict__,
        "config": config.__dict__,
        "fixed_threshold": FIXED_THRESHOLD,
        "results": run_results,
        "selection_rows": selection_rows,
    }
    with open(OUTPUT_ROOT / "other_temps_only_agent_run_summary.json", "w", encoding="utf-8") as fh:
        json.dump(output, fh, ensure_ascii=False, indent=2)

    new_results_by_name = {item["scenario_label"]: item for item in run_results}
    comparison_rows: List[Dict[str, Any]] = []

    for meta in scenario_meta_rows:
        scenario_name = meta["scenario_name"]
        official_fp = scenario_to_official_summary_fp(scenario_name)
        with open(official_fp, "r", encoding="utf-8") as fh:
            official_summary = json.load(fh)
        official_result = official_summary["results"][0]["result"]
        new_result = new_results_by_name[scenario_name]["result"]

        comparison_rows.append(
            {
                "scenario_name": scenario_name,
                "target_chemistry": meta["target_chemistry"],
                "target_temperature": meta["target_temperature"],
                "target_soc": meta["target_soc"],
                "other_temps_train_count": meta["other_temps_train_count"],
                "official_test_rmse": float(official_result["test_rmse"]),
                "other_temps_only_test_rmse": float(new_result["test_rmse"]),
                "delta_test_rmse": float(new_result["test_rmse"]) - float(official_result["test_rmse"]),
                "official_test_mae": float(official_result["test_mae"]),
                "other_temps_only_test_mae": float(new_result["test_mae"]),
                "delta_test_mae": float(new_result["test_mae"]) - float(official_result["test_mae"]),
                "official_test_eol90_mae_days": float(official_result["test_eol90_mae_days"]) if official_result.get("test_eol90_mae_days") is not None else None,
                "other_temps_only_test_eol90_mae_days": float(new_result["test_eol90_mae_days"]) if new_result.get("test_eol90_mae_days") is not None else None,
                "delta_test_eol90_mae_days": (
                    float(new_result["test_eol90_mae_days"]) - float(official_result["test_eol90_mae_days"])
                    if official_result.get("test_eol90_mae_days") is not None and new_result.get("test_eol90_mae_days") is not None
                    else None
                ),
                "official_test_curve_count": len(official_result.get("test_curve_plots") or []),
                "other_temps_only_test_curve_count": len(new_result.get("test_curve_plots") or []),
            }
        )

        compare_dir = CURVE_COMPARE_ROOT / scenario_name
        official_dir = compare_dir / "official"
        ablation_dir = compare_dir / "other_temps_only"
        ensure_dir(official_dir)
        ensure_dir(ablation_dir)
        for fp in official_result.get("test_curve_plots") or []:
            safe_copy(Path(fp), official_dir / Path(fp).name)
        for fp in new_result.get("test_curve_plots") or []:
            safe_copy(Path(fp), ablation_dir / Path(fp).name)

    comparison_df = pd.DataFrame(comparison_rows).sort_values("scenario_name").reset_index(drop=True)
    comparison_df.to_csv(OUTPUT_ROOT / "task2_other_temps_only_vs_official_comparison.csv", index=False)

    aggregate_rows: List[Dict[str, Any]] = []
    for temp, temp_df in comparison_df.groupby("target_temperature"):
        aggregate_rows.append(
            {
                "group": f"{int(temp)}C_sparse",
                "n_scenarios": int(len(temp_df)),
                "official_test_rmse": float(temp_df["official_test_rmse"].mean()),
                "other_temps_only_test_rmse": float(temp_df["other_temps_only_test_rmse"].mean()),
                "official_test_mae": float(temp_df["official_test_mae"].mean()),
                "other_temps_only_test_mae": float(temp_df["other_temps_only_test_mae"].mean()),
                "official_test_eol90_mae_days": float(temp_df["official_test_eol90_mae_days"].mean()),
                "other_temps_only_test_eol90_mae_days": float(temp_df["other_temps_only_test_eol90_mae_days"].mean()),
            }
        )
    aggregate_rows.append(
        {
            "group": "overall",
            "n_scenarios": int(len(comparison_df)),
            "official_test_rmse": float(comparison_df["official_test_rmse"].mean()),
            "other_temps_only_test_rmse": float(comparison_df["other_temps_only_test_rmse"].mean()),
            "official_test_mae": float(comparison_df["official_test_mae"].mean()),
            "other_temps_only_test_mae": float(comparison_df["other_temps_only_test_mae"].mean()),
            "official_test_eol90_mae_days": float(comparison_df["official_test_eol90_mae_days"].mean()),
            "other_temps_only_test_eol90_mae_days": float(comparison_df["other_temps_only_test_eol90_mae_days"].mean()),
        }
    )
    aggregate_df = pd.DataFrame(aggregate_rows)
    aggregate_df.to_csv(OUTPUT_ROOT / "task2_other_temps_only_vs_official_aggregate.csv", index=False)

    readme = "\n".join(
        [
            "# Task2 Other-Temperatures-Only GRU Ablation",
            "",
            "This ablation reuses the official Task2 multichem splits, but removes the target-temperature few-shot training cells.",
            "Each scenario is trained only on the other two temperatures and evaluated on the original validation/test splits.",
            "",
            f"- Fixed early prediction threshold: `{FIXED_THRESHOLD}`",
            "",
            "## Outputs",
            "",
            f"- Run summary: `{OUTPUT_ROOT / 'other_temps_only_agent_run_summary.json'}`",
            f"- Scenario manifest: `{OUTPUT_ROOT / 'scenario_other_temps_only_manifest.json'}`",
            f"- Scenario comparison CSV: `{OUTPUT_ROOT / 'task2_other_temps_only_vs_official_comparison.csv'}`",
            f"- Aggregate CSV: `{OUTPUT_ROOT / 'task2_other_temps_only_vs_official_aggregate.csv'}`",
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
