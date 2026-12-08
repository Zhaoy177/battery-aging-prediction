#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from agent import (  # noqa: E402
    AgentConfig,
    AgentPaths,
    BatteryAgingPredictionAgent,
    NotebookExecutor,
    Scenario,
    build_agent_paths_for_dataset,
    load_scenarios_from_json,
)


PRODUCT_ROOT = Path(__file__).resolve().parent
INPUT_ROOT = PRODUCT_ROOT / "input" / "current"
JOBS_ROOT = PRODUCT_ROOT / "jobs"
OUTPUT_ROOT = PRODUCT_ROOT / "output"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)


def sanitize_notebook_for_headless(notebook_path: Path) -> None:
    payload = json.loads(notebook_path.read_text(encoding="utf-8"))
    drop_prefixes = [
        "import tkinter",
        "from tkinter import",
        "from matplotlib.backends.backend_tkagg import",
        "from mpl_toolkits.mplot3d import Axes3D",
        "import seaborn",
    ]
    for cell in payload.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", [])
        if isinstance(source, str):
            lines = source.splitlines(keepends=True)
        else:
            lines = list(source)
        joined = "".join(lines)
        if "sns." in joined:
            cell["source"] = ["pass\n"]
            continue
        filtered = []
        for line in lines:
            stripped = line.strip()
            if any(stripped.startswith(prefix) for prefix in drop_prefixes):
                continue
            filtered.append(line)
        cell["source"] = filtered
    notebook_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def validate_input_layout(input_root: Path) -> Dict[str, Any]:
    raw_csv = input_root / "raw" / "ICWERX_cells.csv"
    raw_xlsx = input_root / "raw" / "ICWERX_cells.xlsx"
    raw_json = input_root / "raw" / "json_files" / "Data Processing" / "df_cal.json"
    processed_df = (
        input_root
        / "processed"
        / "Training_Data"
        / "json_files"
        / "df_files"
        / "df_cal_enhanced.json"
    )
    if not raw_csv.exists():
        raise FileNotFoundError(f"Missing input file: {raw_csv}")
    if not raw_xlsx.exists():
        raise FileNotFoundError(f"Missing input file: {raw_xlsx}")
    if not raw_json.exists():
        raise FileNotFoundError(f"Missing input file: {raw_json}")
    processed_ready = processed_df.exists()
    missing_soh: List[str] = []
    if processed_ready:
        required_tags = [94, 98]
        soh_root = input_root / "processed" / "Training_Data" / "json_files" / "soh_files"
        for tag in required_tags:
            for prefix in ["df_cal_total_soh", "df_cal_early_soh", "df_cal_rest_soh"]:
                fp = soh_root / f"{prefix}_{tag}.json"
                if not fp.exists():
                    missing_soh.append(str(fp))
        if missing_soh:
            processed_ready = False
    return {
        "raw_csv": str(raw_csv),
        "raw_xlsx": str(raw_xlsx),
        "raw_json": str(raw_json),
        "processed_df": str(processed_df),
        "processed_ready": processed_ready,
        "missing_processed_files": missing_soh,
    }


def build_job_snapshot(input_root: Path, job_name: str) -> Path:
    job_root = ensure_dir(JOBS_ROOT / job_name)
    raw_dst = job_root / "raw"
    processed_dst = job_root / "processed"
    if job_root.exists():
        shutil.rmtree(job_root)
        job_root.mkdir(parents=True, exist_ok=True)
    copy_tree(input_root / "raw", raw_dst)
    if (input_root / "processed").exists():
        copy_tree(input_root / "processed", processed_dst)
    return job_root


def run_preprocessing_into_job(job_root: Path, base_paths: AgentPaths) -> Dict[str, str]:
    raw_root = job_root / "raw"
    stage_root = job_root / "_preprocessing_stage"
    stage_preproc = stage_root / "1.Data_Preprocessing"
    stage_training = stage_root / "Training_Data"
    source_preproc = Path(base_paths.original_preprocessing_dir)

    if stage_root.exists():
        shutil.rmtree(stage_root)
    shutil.copytree(source_preproc, stage_preproc)
    stage_training.mkdir(parents=True, exist_ok=True)

    shutil.copy2(raw_root / "ICWERX_cells.csv", stage_preproc / "ICWERX_cells.csv")
    shutil.copy2(raw_root / "ICWERX_cells.xlsx", stage_preproc / "ICWERX_cells.xlsx")
    ensure_dir(stage_preproc / "json_files" / "Data Processing")
    shutil.copy2(raw_root / "json_files" / "Data Processing" / "df_cal.json", stage_preproc / "json_files" / "Data Processing" / "df_cal.json")

    data_processing_nb = stage_preproc / "Data Processing.ipynb"
    soh_nb = stage_preproc / "Soh.ipynb"
    sanitize_notebook_for_headless(data_processing_nb)
    sanitize_notebook_for_headless(soh_nb)
    NotebookExecutor.execute_notebook(
        notebook_path=str(data_processing_nb),
        working_dir=str(stage_preproc),
        output_path=str(stage_preproc / "Data_Processing_executed.ipynb"),
        timeout=3600,
    )
    NotebookExecutor.execute_notebook(
        notebook_path=str(soh_nb),
        working_dir=str(stage_preproc),
        output_path=str(stage_preproc / "Soh_executed.ipynb"),
        timeout=3600,
    )

    processed_root = job_root / "processed" / "Training_Data"
    if processed_root.exists():
        shutil.rmtree(processed_root)
    shutil.copytree(stage_training, processed_root)

    enhanced_in_stage = stage_preproc / "json_files" / "Data Processing" / "df_cal_enhanced.json"
    enhanced_in_job = processed_root / "json_files" / "df_files" / "df_cal_enhanced.json"
    ensure_dir(enhanced_in_job.parent)
    if enhanced_in_stage.exists():
        shutil.copy2(enhanced_in_stage, enhanced_in_job)
    elif not enhanced_in_job.exists():
        raise FileNotFoundError(f"Preprocessing did not generate df_cal_enhanced: {enhanced_in_job}")

    return {
        "stage_root": str(stage_root),
        "stage_preprocessing_dir": str(stage_preproc),
        "stage_training_dir": str(stage_training),
        "processed_root": str(processed_root),
        "df_cal_enhanced": str(enhanced_in_job),
    }


def build_output_bundle(job_name: str, summary: Dict[str, Any], job_root: Path) -> Path:
    output_root = OUTPUT_ROOT / job_name
    if output_root.exists():
        shutil.rmtree(output_root)
    output_root = ensure_dir(output_root)
    summary_fp = Path(summary["summary_fp"])
    shutil.copy2(summary_fp, output_root / "battery_aging_agent_summary.json")

    viz_src = Path(summary["visualizations"]["task_distribution"]).parent
    if viz_src.exists():
        copy_tree(viz_src, output_root / "visualizations")

    selected_rows = summary.get("selection_rows", [])
    results = summary.get("results", [])
    result_index = {row["scenario_label"]: row for row in results}
    selected_manifest: List[Dict[str, Any]] = []
    selected_root = ensure_dir(output_root / "selected_results")
    for row in selected_rows:
        scenario_label = row["scenario_label"]
        scenario_result = result_index.get(scenario_label, {})
        result_payload = scenario_result.get("result", {})
        scenario_dst = selected_root / scenario_label
        if scenario_dst.exists():
            shutil.rmtree(scenario_dst)
        scenario_dst = ensure_dir(scenario_dst)
        chosen_output_dir = result_payload.get("chosen_output_dir")
        if chosen_output_dir and Path(chosen_output_dir).exists():
            copy_tree(Path(chosen_output_dir), scenario_dst)
            full_run_dir = Path(chosen_output_dir).parent
            if full_run_dir.exists():
                copy_tree(full_run_dir, scenario_dst / "all_model_runs")
        for field in ["test_curve_plots", "val_curve_plots", "metric_plots", "scenario_visualizations"]:
            value = result_payload.get(field)
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, (str, Path)):
                        paths = [item]
                    elif isinstance(item, dict):
                        paths = [v for v in item.values() if isinstance(v, str)]
                    else:
                        paths = []
                    for fp in paths:
                        src = Path(fp)
                        if src.exists():
                            ensure_dir(scenario_dst / src.parent.name)
                            shutil.copy2(src, scenario_dst / src.parent.name / src.name)
        comparison = result_payload.get("comparison")
        if isinstance(comparison, dict):
            comparison_root = ensure_dir(scenario_dst / "model_comparison")
            for model_key, model_payload in comparison.items():
                if not isinstance(model_payload, dict):
                    continue
                model_dir = ensure_dir(comparison_root / model_key)
                for field in [
                    "test_curve_plots",
                    "val_curve_plots",
                    "metric_plots",
                    "test_trace_json",
                    "val_trace_json",
                    "test_prediction_json",
                    "val_prediction_json",
                    "forecast_json",
                    "overall_json",
                    "detail_csv",
                    "benchmark_fp",
                    "repeated_summary_json",
                ]:
                    value = model_payload.get(field)
                    if isinstance(value, list):
                        items = value
                    elif value is None:
                        items = []
                    else:
                        items = [value]
                    for item in items:
                        if isinstance(item, dict):
                            paths = [v for v in item.values() if isinstance(v, str)]
                        elif isinstance(item, (str, Path)):
                            paths = [item]
                        else:
                            paths = []
                        for fp in paths:
                            src = Path(fp)
                            if src.exists():
                                target_dir = ensure_dir(model_dir / src.parent.name)
                                shutil.copy2(src, target_dir / src.name)
        selected_manifest.append(
            {
                "scenario_label": scenario_label,
                "task_type": scenario_result.get("task_type"),
                "selected_model": row.get("selected_model"),
                "selected_val_rmse": row.get("selected_val_rmse"),
                "selected_test_rmse": row.get("selected_test_rmse"),
                "result_dir": str(scenario_dst),
            }
        )

    run_manifest = {
        "job_name": job_name,
        "job_root": str(job_root),
        "input_root": str(INPUT_ROOT),
        "output_root": str(output_root),
        "summary_json": str(output_root / "battery_aging_agent_summary.json"),
        "selected_results": selected_manifest,
    }
    manifest_fp = output_root / "run_manifest.json"
    manifest_fp.write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Product-style runner for the battery aging agent.")
    parser.add_argument("--job-name", type=str, default=None, help="Optional job name. Defaults to a UTC timestamp.")
    parser.add_argument("--scenario-json", type=str, default=None, help="Optional scenario JSON. If omitted, auto-infer from processed data.")
    parser.add_argument("--known-soh-start", type=float, default=None, help="Unified SOH threshold that defines the known prefix for GRU and Time-LLM pipelines.")
    parser.add_argument("--gru-epochs", type=int, default=None)
    parser.add_argument("--tinybert-epochs", type=int, default=None)
    parser.add_argument("--tinybert-baseline-epochs", type=int, default=None)
    parser.add_argument("--task3-repeat-runs", type=int, default=None)
    parser.add_argument("--task3-timellm-epochs", type=int, default=None)
    parser.add_argument(
        "--task2-model-selection-mode",
        type=str,
        choices=["auto", "rmse", "mae", "eol90"],
        default=None,
        help="Metric used to select between GRU and Time-LLM for task2.",
    )
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> AgentConfig:
    config = AgentConfig()
    if args.known_soh_start is not None:
        config.early_pred_threshold = float(args.known_soh_start)
        config.task1_early_pred_threshold = float(args.known_soh_start)
        config.task3_early_pred_threshold = float(args.known_soh_start)
    if args.smoke_test:
        config.gru_epochs = 5
        config.tinybert_epochs = 1
        config.tinybert_global_baseline_epochs = 10
        config.tinybert_run_benchmark = False
    if args.gru_epochs is not None:
        config.gru_epochs = args.gru_epochs
    if args.tinybert_epochs is not None:
        config.tinybert_epochs = args.tinybert_epochs
    if args.tinybert_baseline_epochs is not None:
        config.tinybert_global_baseline_epochs = args.tinybert_baseline_epochs
    if args.task3_repeat_runs is not None:
        config.task3_repeat_runs = args.task3_repeat_runs
    if args.task3_timellm_epochs is not None:
        config.task3_timellm_epochs = args.task3_timellm_epochs
    if args.task2_model_selection_mode is not None:
        config.task2_model_selection_mode = args.task2_model_selection_mode
    return config


def main() -> int:
    args = parse_args()
    input_status = validate_input_layout(INPUT_ROOT)
    job_name = args.job_name or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    job_root = build_job_snapshot(INPUT_ROOT, job_name)

    base_paths = AgentPaths.defaults(WORKSPACE_ROOT)
    preprocessing_info: Dict[str, Any] | None = None
    if not input_status["processed_ready"]:
        preprocessing_info = run_preprocessing_into_job(job_root, base_paths)
    job_paths = build_agent_paths_for_dataset(base_paths, job_root, job_name)
    agent = BatteryAgingPredictionAgent(paths=job_paths, config=build_config(args))

    if args.scenario_json:
        scenarios = load_scenarios_from_json(args.scenario_json)
    else:
        scenarios = [Scenario(name=job_name, infer_from_dataset=True)]

    summary = agent.run_batch(scenarios=scenarios, execute_preprocessing_notebook=False)
    output_root = build_output_bundle(job_name, summary, job_root)

    payload = {
        "job_name": job_name,
        "input_root": str(INPUT_ROOT),
        "job_root": str(job_root),
        "used_input_processed": bool(input_status["processed_ready"]),
        "auto_preprocessing": preprocessing_info is not None,
        "preprocessing_info": preprocessing_info,
        "output_root": str(output_root),
        "summary_json": str(output_root / "battery_aging_agent_summary.json"),
        "run_manifest": str(output_root / "run_manifest.json"),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
