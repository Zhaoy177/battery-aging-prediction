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
MANIFEST_FP = WORKSPACE / "product" / "test_inputs" / "requested_soc_bundle_manifest.json"
OFFICIAL_OUTPUT_ROOT = WORKSPACE / "product" / "output"
OUTPUT_ROOT = OFFICIAL_OUTPUT_ROOT / "task3_dataset_ablation_t96"
RUNS_ROOT = OUTPUT_ROOT / "runs"
DATA_ROOTS = OUTPUT_ROOT / "isolated_training_data"
CURVE_COMPARE_ROOT = OUTPUT_ROOT / "curve_comparisons"
FIXED_THRESHOLD = 0.96
DATASET_VERSIONS = ["full_data", "fewshot_only", "other_chemistries_only"]
FULL_MODEL_PY = WORKSPACE / "models" / "gru_task1_original_like" / "battery_model.py"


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
    module_name = "task3_dataset_ablation_agent"
    spec = importlib.util.spec_from_file_location(module_name, agent_fp)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import agent module from {agent_fp}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def build_isolated_training_root(base_paths, dataset_version: str) -> Path:
    root = DATA_ROOTS / dataset_version
    ensure_dir(root / "Results_selection")
    ensure_dir(root / "json_files")
    soh_link = root / "json_files" / "soh_files"
    if not (soh_link.exists() or soh_link.is_symlink()):
        soh_link.symlink_to(Path(base_paths.soh_dir), target_is_directory=True)
    return root


def load_manifest() -> Dict[str, Any]:
    with open(MANIFEST_FP, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    out: Dict[str, Any] = {}
    for key, value in raw.items():
        if not key.startswith("task3_sparse_"):
            continue
        out[key] = value
    return out


def load_df(base_paths) -> pd.DataFrame:
    return pd.read_json(base_paths.task2_df_cal_enhanced, lines=True)


def filter_ids_by_chemistry(df: pd.DataFrame, ids: List[Any], target_chem: str, keep_target: bool) -> List[Any]:
    id_str = {str(x) for x in ids}
    sub = df[df["Cell_id"].astype(str).isin(id_str)].copy()
    mask = sub["Cell_chemistry"].astype(str) == str(target_chem)
    kept = sub[mask] if keep_target else sub[~mask]
    keep_ids = {str(x) for x in kept["Cell_id"].drop_duplicates().tolist()}
    return [x for x in ids if str(x) in keep_ids]


def build_scenario_objects(agent_mod, manifest: Dict[str, Any], df: pd.DataFrame, dataset_version: str, data_root: Path) -> Tuple[List[Any], List[Dict[str, Any]]]:
    Scenario = agent_mod.Scenario
    scenarios: List[Any] = []
    meta_rows: List[Dict[str, Any]] = []
    for bundle_name, entry in sorted(manifest.items()):
        if entry.get("status") != "ready":
            meta_rows.append(
                {
                    "bundle_name": bundle_name,
                    "scenario_name": bundle_name.replace("_product_bundle", ""),
                    "dataset_version": dataset_version,
                    "status": entry.get("status"),
                    "reason": entry.get("reason"),
                }
            )
            continue
        scenario = entry["scenario"]
        target_chem = str(scenario["target_cell_chemistry"])
        train_ids = list(scenario["explicit_train_ids"])
        if dataset_version == "fewshot_only":
            train_ids = filter_ids_by_chemistry(df, train_ids, target_chem, keep_target=True)
        elif dataset_version == "other_chemistries_only":
            train_ids = filter_ids_by_chemistry(df, train_ids, target_chem, keep_target=False)

        scenario_obj = Scenario(
            name=scenario["name"],
            target_chemistry=None,
            target_temperature=None,
            target_soc=scenario["target_soc"],
            target_cell_chemistry=target_chem,
            task_hint="task3",
            explicit_train_ids=train_ids,
            explicit_val_ids=scenario["explicit_val_ids"],
            explicit_test_ids=scenario["explicit_test_ids"],
            explicit_final_train_ids=train_ids,
            explicit_final_test_ids=scenario["explicit_test_ids"],
            explicit_source_chemistries=scenario.get("explicit_source_chemistries"),
            model_data_root=str(data_root),
            model_df_path=scenario.get("model_df_path"),
        )
        scenarios.append(scenario_obj)
        meta_rows.append(
            {
                "bundle_name": bundle_name,
                "scenario_name": scenario["name"],
                "dataset_version": dataset_version,
                "status": "ready",
                "target_cell_chemistry": target_chem,
                "target_soc": scenario["target_soc"],
                "train_count": len(train_ids),
                "val_count": len(scenario["explicit_val_ids"]),
                "test_count": len(scenario["explicit_test_ids"]),
            }
        )
    return scenarios, meta_rows


def custom_paths(base_paths, output_root: Path, data_root: Path):
    return replace(
        base_paths,
        gru_dir=str(FULL_MODEL_PY.parent),
        gru_model_py=str(FULL_MODEL_PY),
        agent_out_dir=str(output_root),
        task2_training_data_root=str(data_root),
        train_set_json=str(data_root / "Results_selection" / "train_set.json"),
        test_set_json=str(data_root / "Results_selection" / "test_set.json"),
        soh_dir=str(data_root / "json_files" / "soh_files"),
    )


def run_gru_pipeline_fixed_threshold(agent_mod, agent, scenario, scenario_out_dir: str) -> Dict[str, Any]:
    ensure_dir(Path(scenario_out_dir))
    bundle = agent._get_gru_split_bundle(scenario, "task3_holdout_chemistry")

    validation = agent._run_gru_pass(
        train_ids=bundle["train_ids"],
        test_ids=bundle["val_ids"],
        save_prefix="agent_val_predicted",
        data_root=scenario.model_data_root,
        early_pred_threshold=FIXED_THRESHOLD,
        curve_out_dir=str(Path(scenario_out_dir) / "val_curves"),
        trace_out_dir=str(Path(scenario_out_dir) / "val_trace"),
        known_threshold=FIXED_THRESHOLD,
        task_type="task3_holdout_chemistry",
    )
    final_eval = agent._run_gru_pass(
        train_ids=bundle["final_train_ids"],
        test_ids=bundle["final_test_ids"],
        save_prefix="agent_test_predicted",
        data_root=scenario.model_data_root,
        early_pred_threshold=FIXED_THRESHOLD,
        curve_out_dir=str(Path(scenario_out_dir) / "test_curves"),
        trace_out_dir=str(Path(scenario_out_dir) / "test_trace"),
        known_threshold=FIXED_THRESHOLD,
        task_type="task3_holdout_chemistry",
        model_artifact_dir=str(Path(scenario_out_dir) / "model_artifacts"),
    )

    val_json_copy = str(Path(scenario_out_dir) / Path(validation["prediction_json"]).name)
    test_json_copy = str(Path(scenario_out_dir) / Path(final_eval["prediction_json"]).name)
    shutil.copy2(validation["prediction_json"], val_json_copy)
    shutil.copy2(final_eval["prediction_json"], test_json_copy)

    calib = agent_mod.fit_q_linear_calibrator(val_json_copy, known_threshold=FIXED_THRESHOLD)
    val_json_copy = agent_mod.apply_q_linear_calibrator(
        val_json_copy,
        str(Path(scenario_out_dir) / ("calibrated_" + Path(val_json_copy).name)),
        calib["a"],
        calib["b"],
        known_threshold=FIXED_THRESHOLD,
    )
    test_json_copy = agent_mod.apply_q_linear_calibrator(
        test_json_copy,
        str(Path(scenario_out_dir) / ("calibrated_" + Path(test_json_copy).name)),
        calib["a"],
        calib["b"],
        known_threshold=FIXED_THRESHOLD,
    )

    val_q_metrics = agent_mod.compute_q_metrics_from_prediction_json(val_json_copy)
    test_q_metrics = agent_mod.compute_q_metrics_from_prediction_json(test_json_copy)
    val_eol_metrics = agent_mod.summarize_eol_metrics(
        agent_mod.build_eol_metrics_from_prediction_json(val_json_copy, threshold=0.90)
    )
    test_eol_metrics = agent_mod.summarize_eol_metrics(
        agent_mod.build_eol_metrics_from_prediction_json(test_json_copy, threshold=0.90)
    )

    curve_val = agent_mod.plot_gru_prediction_curves(val_json_copy, str(Path(scenario_out_dir) / "val_curves"), known_threshold=FIXED_THRESHOLD)
    curve_test = agent_mod.plot_gru_prediction_curves(test_json_copy, str(Path(scenario_out_dir) / "test_curves"), known_threshold=FIXED_THRESHOLD)
    trace_val = agent_mod.save_gru_trace_json(val_json_copy, str(Path(scenario_out_dir) / "val_trace"), known_threshold=FIXED_THRESHOLD)
    trace_test = agent_mod.save_gru_trace_json(test_json_copy, str(Path(scenario_out_dir) / "test_trace"), known_threshold=FIXED_THRESHOLD)

    out = {
        "model_name": "GRU",
        "task_type": "task3_holdout_chemistry",
        "chosen_output_dir": scenario_out_dir,
        "split_mode": bundle.get("mode"),
        "source_chemistries": bundle.get("source_chemistries"),
        "train_ids": bundle["train_ids"],
        "val_ids": bundle["val_ids"],
        "test_ids": bundle["val_ids"],
        "final_train_ids": bundle["final_train_ids"],
        "final_test_ids": bundle["final_test_ids"],
        "val_rmse": val_q_metrics["rmse_q"],
        "test_rmse": test_q_metrics["rmse_q"],
        "val_mae": val_q_metrics["mae_q"],
        "test_mae": test_q_metrics["mae_q"],
        "val_eol90_mae_days": val_eol_metrics["eol90_mae_days"],
        "test_eol90_mae_days": test_eol_metrics["eol90_mae_days"],
        "val_rmse_days": validation["rmse_days"],
        "test_rmse_days": final_eval["rmse_days"],
        "val_q_coverage": val_q_metrics["coverage"],
        "test_q_coverage": test_q_metrics["coverage"],
        "val_prediction_json": val_json_copy,
        "test_prediction_json": test_json_copy,
        "val_curve_plots": curve_val,
        "test_curve_plots": curve_test,
        "val_trace_json": trace_val,
        "test_trace_json": trace_test,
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
    panels = agent.build_scenario_visualizations(
        scenario_label=scenario.name,
        result=out,
        scenario_out_dir=scenario_out_dir,
    )
    out["scenario_visualizations"] = panels
    return out


def copy_curve_comparisons(scenario_name: str, dataset_version: str, run_result: Dict[str, Any]) -> None:
    compare_root = CURVE_COMPARE_ROOT / scenario_name / dataset_version
    ensure_dir(compare_root)
    for src in run_result.get("test_curve_plots", []):
        safe_copy(Path(src), compare_root / "test_curves" / Path(src).name)
    for src in run_result.get("val_curve_plots", []):
        safe_copy(Path(src), compare_root / "val_curves" / Path(src).name)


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


def main() -> None:
    ensure_dir(OUTPUT_ROOT)
    ensure_dir(RUNS_ROOT)
    ensure_dir(CURVE_COMPARE_ROOT)

    agent_mod = load_agent_module()
    AgentPaths = agent_mod.AgentPaths
    AgentConfig = agent_mod.AgentConfig
    BatteryAgingPredictionAgent = agent_mod.BatteryAgingPredictionAgent

    base_paths = AgentPaths.defaults(WORKSPACE)
    df = load_df(base_paths)
    manifest = load_manifest()

    all_meta_rows: List[Dict[str, Any]] = []
    matrix_rows: List[Dict[str, Any]] = []

    for dataset_version in DATASET_VERSIONS:
        data_root = build_isolated_training_root(base_paths, dataset_version)
        out_root = RUNS_ROOT / dataset_version
        custom = custom_paths(base_paths, out_root, data_root)
        config = AgentConfig()
        config.task3_early_pred_threshold = FIXED_THRESHOLD
        scenarios, meta_rows = build_scenario_objects(agent_mod, manifest, df, dataset_version, data_root)
        all_meta_rows.extend(meta_rows)
        agent = BatteryAgingPredictionAgent(paths=custom, config=config)

        run_results: List[Dict[str, Any]] = []
        for meta_row, scenario in zip([r for r in meta_rows if r.get("status") == "ready"], scenarios):
            scenario_out = out_root / scenario.name
            if scenario_out.exists():
                shutil.rmtree(scenario_out)
            ensure_dir(scenario_out)
            result = run_gru_pipeline_fixed_threshold(agent_mod, agent, scenario, str(scenario_out))
            run_results.append({"scenario_label": scenario.name, "result": result})
            copy_curve_comparisons(scenario.name, dataset_version, result)
            matrix_rows.append(
                {
                    "dataset_version": dataset_version,
                    "scenario_name": scenario.name,
                    "target_cell_chemistry": scenario.target_cell_chemistry,
                    "target_soc": scenario.target_soc,
                    "train_count": len(scenario.explicit_train_ids or []),
                    "test_rmse": result["test_rmse"],
                    "test_mae": result["test_mae"],
                    "test_eol90_mae_days": result["test_eol90_mae_days"],
                    "val_rmse": result["val_rmse"],
                    "val_mae": result["val_mae"],
                    "val_eol90_mae_days": result["val_eol90_mae_days"],
                    "test_curve_count": len(result.get("test_curve_plots", [])),
                    "run_dir": str(scenario_out),
                }
            )

        with open(OUTPUT_ROOT / f"{dataset_version}_run_summary.json", "w", encoding="utf-8") as fh:
            json.dump({"dataset_version": dataset_version, "results": run_results}, fh, ensure_ascii=False, indent=2)

    meta_df = pd.DataFrame(all_meta_rows)
    meta_df.to_csv(OUTPUT_ROOT / "scenario_manifest.csv", index=False)

    matrix_df = pd.DataFrame(matrix_rows).sort_values(["dataset_version", "scenario_name"]).reset_index(drop=True)
    matrix_df.to_csv(OUTPUT_ROOT / "task3_dataset_ablation_matrix.csv", index=False)

    agg_overall = aggregate_group(matrix_df, ["dataset_version"])
    agg_by_chem = aggregate_group(matrix_df, ["target_cell_chemistry", "dataset_version"])
    agg_by_soc = aggregate_group(matrix_df, ["target_soc", "dataset_version"])
    agg = pd.concat(
        [
            agg_overall.assign(group="overall"),
            agg_by_chem.rename(columns={"target_cell_chemistry": "group"}).drop(columns=[], errors="ignore"),
            agg_by_soc.assign(group=lambda x: x["target_soc"].map(lambda v: f"SOC{int(v)}")).drop(columns=["target_soc"]),
        ],
        ignore_index=True,
        sort=False,
    )
    cols = ["group", "dataset_version", "n_scenarios", "test_rmse", "test_mae", "test_eol90_mae_days"]
    agg = agg[cols]
    agg.to_csv(OUTPUT_ROOT / "task3_dataset_ablation_aggregate.csv", index=False)

    comparison = agg.pivot(index="group", columns="dataset_version", values=["test_rmse", "test_mae", "test_eol90_mae_days"])
    comparison.columns = [f"{metric}_{dataset}" for metric, dataset in comparison.columns]
    comparison = comparison.reset_index()
    comparison.to_csv(OUTPUT_ROOT / "task3_dataset_ablation_comparison.csv", index=False)

    readme = [
        "# Task3 Dataset Ablation (t96)",
        "",
        "This directory contains a Task3 dataset ablation under a fixed seen-SOH threshold of 0.96.",
        "",
        "Dataset versions:",
        "- `full_data`: official Task3 train ids only, without re-adding validation ids into final training.",
        "- `fewshot_only`: only the target-chemistry few-shot cells from the official training split.",
        "- `other_chemistries_only`: official training split with target-chemistry cells removed.",
        "",
        "Validation and test ids are kept identical to the official Task3 split for each scenario.",
        "",
        "## Aggregate",
        "",
        dataframe_to_markdown(agg.fillna("NaN")),
    ]
    (OUTPUT_ROOT / "README.md").write_text("\n".join(readme), encoding="utf-8")


if __name__ == "__main__":
    main()
