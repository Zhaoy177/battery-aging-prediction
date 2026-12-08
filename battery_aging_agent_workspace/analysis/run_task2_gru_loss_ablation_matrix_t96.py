#!/usr/bin/env python3
from __future__ import annotations

import argparse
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
FEWSHOT_SUMMARY_FP = OFFICIAL_OUTPUT_ROOT / "task2_fewshot_only_gru_ablation" / "fewshot_only_agent_run_summary.json"
PREV_OUTPUT_ROOT = OFFICIAL_OUTPUT_ROOT / "task2_gru_loss_ablation_matrix_v2"
OUTPUT_ROOT = OFFICIAL_OUTPUT_ROOT / "task2_gru_loss_ablation_matrix_t96"
RUNS_ROOT = OUTPUT_ROOT / "runs"
DATA_ROOTS = OUTPUT_ROOT / "isolated_training_data"
CURVE_COMPARE_ROOT = OUTPUT_ROOT / "curve_comparisons"
FIXED_THRESHOLD = 0.96


LOSS_VARIANTS: Dict[str, str] = {
    "plain_mse_direct": str(WORKSPACE / "models" / "gru_plain_mse_direct" / "battery_model.py"),
    "monotonic_smoothness": str(WORKSPACE / "models" / "gru_tuned" / "battery_model.py"),
    "full_structured": str(WORKSPACE / "models" / "gru_task1_original_like" / "battery_model.py"),
}

DATASET_VERSIONS = ["final_dataset", "fewshot_only_dataset"]

TARGET_COMBOS = {
    ("final_dataset", "plain_mse_direct"),
    ("final_dataset", "monotonic_smoothness"),
    ("fewshot_only_dataset", "plain_mse_direct"),
    ("fewshot_only_dataset", "monotonic_smoothness"),
    ("fewshot_only_dataset", "full_structured"),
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
    module_name = "task2_gru_loss_ablation_agent"
    spec = importlib.util.spec_from_file_location(module_name, agent_fp)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import agent module from {agent_fp}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def normalize_soc_series(series: pd.Series) -> pd.Series:
    return series.astype(float).round().astype(int)


def build_isolated_training_root(base_paths, dataset_version: str, loss_version: str) -> Path:
    root = DATA_ROOTS / dataset_version / loss_version
    ensure_dir(root / "Results_selection")
    ensure_dir(root / "json_files")
    soh_link = root / "json_files" / "soh_files"
    if not (soh_link.exists() or soh_link.is_symlink()):
        soh_link.symlink_to(Path(base_paths.soh_dir), target_is_directory=True)
    return root


def filter_target_temp_fewshot_ids(df: pd.DataFrame, scenario: Dict[str, Any]) -> List[Any]:
    train_ids = scenario["explicit_train_ids"]
    train_id_str = {str(x) for x in train_ids}
    sub = df[df["Cell_id"].astype(str).isin(train_id_str)].copy()
    sub["SOC_int"] = normalize_soc_series(sub["SOC"])
    target_rows = sub[
        (sub["Cell_type"].astype(str) == str(scenario["target_chemistry"]))
        & (sub["SOC_int"] == int(scenario["target_soc"]))
        & (sub["Temperature"].astype(float) == float(scenario["target_temperature"]))
    ][["Cell_id"]].drop_duplicates()
    keep = {str(x) for x in target_rows["Cell_id"].tolist()}
    return [x for x in train_ids if str(x) in keep]


def build_scenario_objects(agent_mod, manifest: Dict[str, Any], df: pd.DataFrame, dataset_version: str, data_root: Path) -> Tuple[List[Any], List[Dict[str, Any]]]:
    Scenario = agent_mod.Scenario
    scenarios: List[Any] = []
    meta_rows: List[Dict[str, Any]] = []
    for bundle_name, entry in sorted(manifest.items()):
        scenario = entry["scenario"]
        if dataset_version == "final_dataset":
            train_ids = scenario["explicit_train_ids"]
            final_train_ids = scenario["explicit_final_train_ids"]
        else:
            train_ids = filter_target_temp_fewshot_ids(df, scenario)
            final_train_ids = train_ids
        scenario_obj = Scenario(
            name=scenario["name"],
            target_chemistry=scenario["target_chemistry"],
            target_temperature=scenario["target_temperature"],
            target_soc=scenario["target_soc"],
            task_hint="task2",
            explicit_train_ids=train_ids,
            explicit_val_ids=scenario["explicit_val_ids"],
            explicit_test_ids=scenario["explicit_test_ids"],
            explicit_final_train_ids=final_train_ids,
            explicit_final_test_ids=scenario["explicit_test_ids"],
            model_data_root=str(data_root),
            model_df_path=scenario.get("model_df_path"),
        )
        scenarios.append(scenario_obj)
        meta_rows.append(
            {
                "bundle_name": bundle_name,
                "scenario_name": scenario["name"],
                "dataset_version": dataset_version,
                "target_chemistry": scenario["target_chemistry"],
                "target_temperature": scenario["target_temperature"],
                "target_soc": scenario["target_soc"],
                "train_count": len(train_ids),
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
            "selection_metric": "gru_only_loss_ablation",
            "decision_reason": "forced_gru_only_loss_ablation",
            "target_temperature": scenario.target_temperature,
            "target_chemistry": scenario.target_chemistry,
            "target_soc": scenario.target_soc,
        }
        result["scenario_visualizations"] = agent.build_scenario_visualizations(
            scenario_label=scenario_label,
            result=result,
            scenario_out_dir=str(scenario_out_dir),
        )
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


def load_full_structured_sources() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    official: Dict[str, Any] = {}
    for fp in sorted((OFFICIAL_OUTPUT_ROOT).glob("task2_sparse*/battery_aging_agent_summary.json")):
        with open(fp, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        official[payload["results"][0]["scenario_label"]] = payload["results"][0]["result"]

    with open(FEWSHOT_SUMMARY_FP, "r", encoding="utf-8") as fh:
        fewshot_payload = json.load(fh)
    fewshot = {item["scenario_label"]: item["result"] for item in fewshot_payload["results"]}
    return official, fewshot


def run_summary_path(dataset_version: str, loss_version: str) -> Path:
    return OUTPUT_ROOT / f"{dataset_version}_{loss_version}_run_summary.json"


def load_saved_run_summary(dataset_version: str, loss_version: str) -> Dict[str, Any]:
    fp = run_summary_path(dataset_version, loss_version)
    with open(fp, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_previous_nonstructured_summary(dataset_version: str, loss_version: str) -> Dict[str, Any]:
    fp = PREV_OUTPUT_ROOT / f"{dataset_version}_{loss_version}_run_summary.json"
    with open(fp, "r", encoding="utf-8") as fh:
        return json.load(fh)


def required_combo_summaries_ready() -> bool:
    for dataset_version in DATASET_VERSIONS:
        for loss_version in LOSS_VARIANTS:
            combo = (dataset_version, loss_version)
            if combo not in TARGET_COMBOS and combo != ("final_dataset", "full_structured"):
                continue
            if combo == ("final_dataset", "full_structured"):
                continue
            if not run_summary_path(dataset_version, loss_version).exists():
                return False
    return True


def copy_curve_set(src_result: Dict[str, Any], dst_dir: Path) -> None:
    ensure_dir(dst_dir)
    for fp in src_result.get("test_curve_plots") or []:
        safe_copy(Path(fp), dst_dir / Path(fp).name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Task2 GRU loss ablation matrix.")
    parser.add_argument(
        "--dataset-version",
        choices=DATASET_VERSIONS,
        action="append",
        help="Optional dataset version filter. Can be passed multiple times.",
    )
    parser.add_argument(
        "--loss-version",
        choices=list(LOSS_VARIANTS.keys()),
        action="append",
        help="Optional loss version filter. Can be passed multiple times.",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Rerun selected non-structured combos even if their summary JSON already exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(OUTPUT_ROOT)
    ensure_dir(RUNS_ROOT)
    ensure_dir(DATA_ROOTS)
    ensure_dir(CURVE_COMPARE_ROOT)

    agent_mod = load_agent_module()
    AgentPaths = agent_mod.AgentPaths
    AgentConfig = agent_mod.AgentConfig
    base_paths = AgentPaths.defaults(WORKSPACE)
    config = AgentConfig()

    with open(MANIFEST_FP, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    df = pd.read_json(base_paths.task2_df_cal_enhanced, lines=True)

    official_structured, fewshot_structured = load_full_structured_sources()

    selected_dataset_versions = args.dataset_version or DATASET_VERSIONS
    selected_loss_versions = args.loss_version or list(LOSS_VARIANTS.keys())

    for dataset_version in selected_dataset_versions:
        for loss_version, model_py in LOSS_VARIANTS.items():
            if loss_version not in selected_loss_versions:
                continue
            combo = (dataset_version, loss_version)
            if combo not in TARGET_COMBOS:
                continue
            data_root = build_isolated_training_root(base_paths, dataset_version, loss_version)
            scenarios, meta_rows = build_scenario_objects(agent_mod, manifest, df, dataset_version, data_root)
            summary_fp = run_summary_path(dataset_version, loss_version)
            if summary_fp.exists() and not args.force_rerun:
                print(f"Reusing existing summary: {summary_fp}")
                continue
            run_root = RUNS_ROOT / dataset_version / loss_version
            paths = custom_paths_for_loss(base_paths, run_root, data_root, model_py)
            run_output = run_gru_only_set(agent_mod, paths, config, scenarios, summary_fp=summary_fp)
            with open(summary_fp, "w", encoding="utf-8") as fh:
                json.dump(run_output, fh, ensure_ascii=False, indent=2)

    if not required_combo_summaries_ready():
        print("Selected combo(s) completed, but the full 2 x 3 matrix is not ready yet.")
        return

    manifest_rows: List[Dict[str, Any]] = []
    all_rows: List[Dict[str, Any]] = []

    saved_nonstructured: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for dataset_version in DATASET_VERSIONS:
        for loss_version in LOSS_VARIANTS:
            combo = (dataset_version, loss_version)
            if combo not in TARGET_COMBOS:
                continue
            payload = load_saved_run_summary(dataset_version, loss_version)
            saved_nonstructured[(dataset_version, loss_version)] = {
                item["scenario_label"]: item["result"] for item in payload["results"]
            }

    for dataset_version in DATASET_VERSIONS:
        for loss_version in LOSS_VARIANTS:
            combo = (dataset_version, loss_version)
            if combo not in TARGET_COMBOS and combo != ("final_dataset", "full_structured"):
                continue
            data_root = build_isolated_training_root(base_paths, dataset_version, loss_version)
            scenarios, meta_rows = build_scenario_objects(agent_mod, manifest, df, dataset_version, data_root)
            manifest_rows.extend([dict(row, loss_version=loss_version) for row in meta_rows])

            if combo == ("final_dataset", "full_structured"):
                result_map = official_structured if dataset_version == "final_dataset" else fewshot_structured
            else:
                result_map = saved_nonstructured[(dataset_version, loss_version)]

            for meta in meta_rows:
                scenario_name = meta["scenario_name"]
                result = result_map[scenario_name]
                all_rows.append(
                    {
                        "scenario_name": scenario_name,
                        "dataset_version": dataset_version,
                        "loss_version": loss_version,
                        "target_chemistry": meta["target_chemistry"],
                        "target_temperature": meta["target_temperature"],
                        "target_soc": meta["target_soc"],
                        "train_count": meta["train_count"],
                        "test_rmse": float(result["test_rmse"]),
                        "test_mae": float(result["test_mae"]),
                        "test_eol90_mae_days": float(result["test_eol90_mae_days"]) if result.get("test_eol90_mae_days") is not None else None,
                        "test_prediction_json": result.get("test_prediction_json"),
                        "curve_count": len(result.get("test_curve_plots") or []),
                    }
                )

                curve_dst = CURVE_COMPARE_ROOT / scenario_name / dataset_version / loss_version
                copy_curve_set(result, curve_dst)

    manifest_df = pd.DataFrame(manifest_rows).sort_values(["dataset_version", "loss_version", "scenario_name"]).reset_index(drop=True)
    manifest_df.to_csv(OUTPUT_ROOT / "scenario_manifest.csv", index=False)

    all_df = pd.DataFrame(all_rows).sort_values(["dataset_version", "loss_version", "scenario_name"]).reset_index(drop=True)
    all_df.to_csv(OUTPUT_ROOT / "task2_gru_loss_ablation_matrix.csv", index=False)

    aggregate_df = (
        all_df.groupby(["dataset_version", "loss_version"], as_index=False)[["test_rmse", "test_mae", "test_eol90_mae_days"]]
        .mean()
        .sort_values(["dataset_version", "loss_version"])
        .reset_index(drop=True)
    )
    aggregate_df.to_csv(OUTPUT_ROOT / "task2_gru_loss_ablation_aggregate.csv", index=False)

    readme = "\n".join(
        [
            "# Task2 GRU Loss Ablation Matrix",
            "",
            "This study covers `18 scenarios x 3 loss variants x 2 dataset versions`.",
            "",
            "## Loss variants",
            "",
            f"- Fixed threshold for newly run ablations: `{FIXED_THRESHOLD}`",
            "- Included combos:",
            "  - `final_dataset + plain_mse_direct`",
            "  - `final_dataset + monotonic_smoothness`",
            "  - `fewshot_only_dataset + plain_mse_direct`",
            "  - `fewshot_only_dataset + monotonic_smoothness`",
            "  - `fewshot_only_dataset + full_structured`",
            "  - `final_dataset + full_structured` (reused official 0.96 result)",
            "",
            "## Dataset versions",
            "",
            "- `final_dataset`: official final task2 training split",
            "- `fewshot_only_dataset`: only the target-temperature few-shot training cells",
            "",
            "## Files",
            "",
            f"- Scenario manifest: `{OUTPUT_ROOT / 'scenario_manifest.csv'}`",
            f"- Full matrix CSV: `{OUTPUT_ROOT / 'task2_gru_loss_ablation_matrix.csv'}`",
            f"- Aggregate CSV: `{OUTPUT_ROOT / 'task2_gru_loss_ablation_aggregate.csv'}`",
            f"- Curve comparisons: `{CURVE_COMPARE_ROOT}`",
            "",
            "## Aggregate",
            "",
            dataframe_to_markdown(aggregate_df),
        ]
    )
    (OUTPUT_ROOT / "README.md").write_text(readme + "\n", encoding="utf-8")

    latex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Task2 GRU loss ablation over 18 sparse-temperature scenarios under two dataset settings.}",
        "\\label{tab:task2_gru_loss_ablation}",
        "\\begin{tabular}{llccc}",
        "\\hline",
        "\\textbf{Dataset} & \\textbf{Loss} & \\textbf{RMSE} & \\textbf{MAE} & \\textbf{EOL90} \\\\",
        "\\hline",
    ]
    for _, row in aggregate_df.iterrows():
        latex_lines.append(
            f"{row['dataset_version']} & {row['loss_version']} & {float(row['test_rmse']):.6f} & {float(row['test_mae']):.6f} & {float(row['test_eol90_mae_days']):.2f} \\\\"
        )
    latex_lines.extend(["\\hline", "\\end{tabular}", "\\end{table}", ""])
    (OUTPUT_ROOT / "task2_gru_loss_ablation_table.tex").write_text("\n".join(latex_lines), encoding="utf-8")

    bundle_fp = OFFICIAL_OUTPUT_ROOT / "task2_ablation_results_bundle.zip"
    import zipfile

    with zipfile.ZipFile(bundle_fp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for dirname in [
            "task2_time_llm_ablation",
            "task2_fewshot_only_gru_ablation",
            "task2_gru_loss_ablation_matrix",
            "task2_gru_loss_ablation_matrix_v2",
            "task2_gru_loss_ablation_matrix_t96",
        ]:
            base = OFFICIAL_OUTPUT_ROOT / dirname
            if not base.exists():
                continue
            for fp in base.rglob("*"):
                if fp.is_file():
                    zf.write(fp, fp.relative_to(OFFICIAL_OUTPUT_ROOT))

    print(f"Saved outputs to: {OUTPUT_ROOT}")
    print(f"Saved bundle to: {bundle_fp}")


if __name__ == "__main__":
    main()
