# -*- coding: utf-8 -*-
"""
Battery aging prediction orchestration agent.

Workflow
--------
1. Data preprocessing
   - Reuse the existing preprocessing notebook and/or validate its outputs.
   - The canonical processed table is `df_cal_enhanced.json`.
2. Task routing
   - Task 1: standard prediction -> GRU
   - Task 2: sparse 24C target -> TinyBERT + Baseline + QuantTurbo
   - Task 3: target chemistry is one of four holdout chemistries -> GRU
3. Visualization
   - Save task routing and model selection plots plus a summary table.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pandas as pd


@dataclass
class Scenario:
    target_chemistry: Optional[str] = None
    target_cell_chemistry: Optional[str] = None
    target_temperature: Optional[float] = None
    target_soc: Optional[int] = None
    name: Optional[str] = None
    task_hint: Optional[str] = None
    infer_from_dataset: bool = False
    explicit_train_ids: Optional[List[Any]] = None
    explicit_val_ids: Optional[List[Any]] = None
    explicit_test_ids: Optional[List[Any]] = None
    explicit_final_train_ids: Optional[List[Any]] = None
    explicit_final_test_ids: Optional[List[Any]] = None
    explicit_source_chemistries: Optional[List[str]] = None
    model_data_root: Optional[str] = None
    model_df_path: Optional[str] = None


@dataclass
class AgentPaths:
    repo_root: str
    workspace_root: str
    preprocessing_notebook: str
    preprocessing_dir: str
    original_preprocessing_dir: str
    raw_meta_csv: str
    raw_meta_xlsx: str
    raw_df_cal_json: str
    task2_training_root: str
    task2_training_data_root: str
    task2_df_cal_enhanced: str
    gru_dir: str
    gru_model_py: str
    task1_gru_dir: str
    task1_gru_model_py: str
    tinybert_notebook: str
    train_set_json: str
    test_set_json: str
    pred_and_fit_dir: str
    soh_dir: str
    agent_out_dir: str
    validation_root: str

    @classmethod
    def defaults(cls, workspace_root: Path) -> "AgentPaths":
        repo_root = workspace_root.parent
        task2_root = repo_root / "Data_Comparison (Task 2)"
        task2_training_root = task2_root / "2.Training_UnseenCell_ML"
        task2_training_data_root = task2_root / "Training_Data"
        original_preprocessing_dir = task2_root / "1.Data_Preprocessing"
        return cls(
            repo_root=str(repo_root),
            workspace_root=str(workspace_root),
            preprocessing_notebook=str(workspace_root / "preprocessing" / "Data Processing.ipynb"),
            preprocessing_dir=str(workspace_root / "preprocessing"),
            original_preprocessing_dir=str(original_preprocessing_dir),
            raw_meta_csv=str(original_preprocessing_dir / "ICWERX_cells.csv"),
            raw_meta_xlsx=str(original_preprocessing_dir / "ICWERX_cells.xlsx"),
            raw_df_cal_json=str(original_preprocessing_dir / "json_files" / "Data Processing" / "df_cal.json"),
            task2_training_root=str(task2_training_root),
            task2_training_data_root=str(task2_training_data_root),
            task2_df_cal_enhanced=str(task2_training_data_root / "json_files" / "df_files" / "df_cal_enhanced.json"),
            gru_dir=str(workspace_root / "models" / "gru_task1_original_like"),
            gru_model_py=str(workspace_root / "models" / "gru_task1_original_like" / "battery_model.py"),
            task1_gru_dir=str(workspace_root / "models" / "gru_task1_original_like"),
            task1_gru_model_py=str(workspace_root / "models" / "gru_task1_original_like" / "battery_model.py"),
            tinybert_notebook=str(workspace_root / "models" / "tinybert" / "Time_LLM_v3.ipynb"),
            train_set_json=str(task2_training_data_root / "Results_selection" / "train_set.json"),
            test_set_json=str(task2_training_data_root / "Results_selection" / "test_set.json"),
            pred_and_fit_dir=str(task2_training_data_root / "pred_and_fit"),
            soh_dir=str(task2_training_data_root / "json_files" / "soh_files"),
            agent_out_dir=str(workspace_root / "outputs"),
            validation_root=str(workspace_root / "validation_datasets"),
        )


@dataclass
class AgentConfig:
    random_seed: int = 42
    val_frac: float = 0.20
    early_pred_threshold: float = 0.94
    task1_early_pred_threshold: float = 0.98
    task3_early_pred_threshold: float = 0.98

    task2_sparse_temperature: float = 24.0
    task2_sparse_group_threshold: int = 45
    task2_sparse_ratio_threshold: float = 0.65
    task2_model_selection_mode: str = "auto"
    task3_holdout_chemistries: Tuple[str, ...] = (
        "LCO",
        "LFP",
        "NCA",
        "NMC",
    )

    gru_layers: Tuple[int, ...] = (3, 3)
    gru_learning_rate: float = 0.01
    gru_batch_divisor: int = 20
    gru_epochs: int = 300
    gru_overlength: int = 2
    gru_aug_multiplier: int = 2
    gru_aug_min_train: int = 14
    gru_aug_noise: float = 0.0015

    tinybert_batch_size: int = 16
    tinybert_target_temp_train_frac: float = 0.08
    tinybert_min_target_temp_train_cells: int = 1
    tinybert_val_frac: float = 0.10
    tinybert_enable_fewshot_target_temp: bool = True
    tinybert_epochs: int = 80
    tinybert_global_baseline_epochs: int = 3000
    tinybert_run_benchmark: bool = False

    task3_repeat_runs: int = 3
    task3_timellm_epochs: int = 80
    task3_timellm_context_len: int = 12
    task3_gru_only: bool = True


@contextlib.contextmanager
def pushd(path: str):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def ensure_dir(path: str) -> str:
    Path(path).mkdir(parents=True, exist_ok=True)
    return path


def reset_output_dir(path: str, patterns: Sequence[str]) -> str:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    for pattern in patterns:
        for item in directory.glob(pattern):
            if item.is_file():
                item.unlink()
    return str(directory)


def safe_name(text: str) -> str:
    chars = []
    for ch in str(text):
        if ch.isalnum() or ch in ("-", "_", "."):
            chars.append(ch)
        else:
            chars.append("_")
    return "".join(chars)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def load_module_from_path(module_name: str, path: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NotebookExecutor:
    @staticmethod
    def execute_notebook(
        notebook_path: str,
        working_dir: str,
        output_path: str,
        timeout: int = 3600,
    ) -> str:
        from nbconvert.preprocessors import ExecutePreprocessor

        nb = nbformat.read(notebook_path, as_version=4)
        executor = ExecutePreprocessor(timeout=timeout, kernel_name="python3")
        executor.preprocess(nb, {"metadata": {"path": working_dir}})

        with open(output_path, "w", encoding="utf-8") as fh:
            nbformat.write(nb, fh)
        return output_path

    @staticmethod
    def extract_last_code_cell(notebook_path: str) -> str:
        nb = nbformat.read(notebook_path, as_version=4)
        code_cells = [cell.source for cell in nb.cells if cell.cell_type == "code" and cell.source.strip()]
        if not code_cells:
            raise ValueError(f"No code cell found in {notebook_path}")
        return code_cells[-1]


class AgentVisualizer:
    @staticmethod
    def plot_task_distribution(task_rows: List[Dict[str, Any]], out_dir: str) -> str:
        ensure_dir(out_dir)
        df = pd.DataFrame(task_rows)
        counts = df["task_type"].value_counts().sort_index()
        plt.figure(figsize=(7, 4))
        plt.bar(counts.index.astype(str), counts.values)
        plt.ylabel("Scenario count")
        plt.title("Battery Aging Agent Task Routing")
        plt.tight_layout()
        out_fp = os.path.join(out_dir, "task_distribution.png")
        plt.savefig(out_fp, dpi=180, bbox_inches="tight")
        plt.close()
        return out_fp

    @staticmethod
    def plot_model_selection(selection_rows: List[Dict[str, Any]], out_dir: str) -> str:
        ensure_dir(out_dir)
        df = pd.DataFrame(selection_rows)
        labels = df["scenario_label"].tolist()
        models = df["selected_model"].tolist()
        mapping = {name: idx for idx, name in enumerate(sorted(set(models)))}
        yy = [mapping[m] for m in models]
        plt.figure(figsize=(10, 4.5))
        plt.scatter(range(len(labels)), yy, s=90)
        plt.yticks(list(mapping.values()), list(mapping.keys()))
        plt.xticks(range(len(labels)), labels, rotation=20, ha="right")
        plt.title("Battery Aging Agent Model Selection")
        plt.tight_layout()
        out_fp = os.path.join(out_dir, "model_selection.png")
        plt.savefig(out_fp, dpi=180, bbox_inches="tight")
        plt.close()
        return out_fp

    @staticmethod
    def save_summary_csv(selection_rows: List[Dict[str, Any]], out_dir: str) -> str:
        ensure_dir(out_dir)
        out_fp = os.path.join(out_dir, "summary.csv")
        pd.DataFrame(selection_rows).to_csv(out_fp, index=False)
        return out_fp


def compute_q_rmse_from_prediction_json(prediction_json: str) -> Dict[str, Any]:
    df = pd.read_json(prediction_json, lines=True)
    valid = df["q_dis_rel_pred"].notna()
    if not valid.any():
        return {"rmse_q": math.inf, "coverage": 0.0, "n_cells": int(df["Cell_id"].nunique())}
    rmse = float(np.sqrt(np.mean((df.loc[valid, "q_dis_rel"] - df.loc[valid, "q_dis_rel_pred"]) ** 2)))
    return {
        "rmse_q": rmse,
        "coverage": float(valid.mean()),
        "n_cells": int(df["Cell_id"].nunique()),
    }


def compute_q_metrics_from_prediction_json(prediction_json: str) -> Dict[str, Any]:
    df = pd.read_json(prediction_json, lines=True)
    valid = df["q_dis_rel_pred"].notna()
    if not valid.any():
        return {
            "rmse_q": math.inf,
            "mae_q": math.inf,
            "coverage": 0.0,
            "n_cells": int(df["Cell_id"].nunique()),
        }
    err = df.loc[valid, "q_dis_rel"].astype(float) - df.loc[valid, "q_dis_rel_pred"].astype(float)
    return {
        "rmse_q": float(np.sqrt(np.mean(err ** 2))),
        "mae_q": float(np.mean(np.abs(err))),
        "coverage": float(valid.mean()),
        "n_cells": int(df["Cell_id"].nunique()),
    }


def infer_prediction_start_idx(group: pd.DataFrame, known_threshold: Optional[float] = None) -> int:
    g = group.sort_values("Calendar_DateTime(days)")
    if known_threshold is not None:
        true_vals = g["q_dis_rel"].astype(float).to_numpy()
        threshold_idx = np.where(true_vals <= float(known_threshold))[0]
        if len(threshold_idx):
            return min(int(threshold_idx[0]) + 1, max(len(g) - 1, 0))

    pred_vals = g["q_dis_rel_pred"].astype(float).to_numpy()
    true_vals = g["q_dis_rel"].astype(float).to_numpy()
    diff_idx = np.where(np.abs(pred_vals - true_vals) > 1e-9)[0]
    return int(diff_idx[0]) if len(diff_idx) else 0


def infer_prediction_anchor_idx(group: pd.DataFrame, known_threshold: Optional[float] = None) -> int:
    start_idx = infer_prediction_start_idx(group, known_threshold=known_threshold)
    return max(0, int(start_idx) - 1)


def fit_q_linear_calibrator(prediction_json: str, known_threshold: Optional[float] = None) -> Dict[str, float]:
    df = pd.read_json(prediction_json, lines=True)
    x_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    for _, group in df.groupby("Cell_id"):
        g = group.sort_values("Calendar_DateTime(days)")
        start_idx = infer_prediction_start_idx(g, known_threshold=known_threshold)
        valid = g["q_dis_rel_pred"].notna().to_numpy()
        valid[:start_idx] = False
        if valid.sum() == 0:
            continue
        x_parts.append(g.loc[valid, "q_dis_rel_pred"].astype(float).to_numpy())
        y_parts.append(g.loc[valid, "q_dis_rel"].astype(float).to_numpy())
    if not x_parts:
        return {"a": 1.0, "b": 0.0}
    x = np.concatenate(x_parts)
    y = np.concatenate(y_parts)
    if len(x) < 2:
        return {"a": 1.0, "b": 0.0}
    a, b = np.polyfit(x, y, deg=1)
    return {"a": float(a), "b": float(b)}


def apply_q_linear_calibrator(
    prediction_json: str,
    out_json: str,
    a: float,
    b: float,
    known_threshold: Optional[float] = None,
) -> str:
    df = pd.read_json(prediction_json, lines=True)
    groups: List[pd.DataFrame] = []
    for _, group in df.groupby("Cell_id", sort=False):
        g = group.sort_values("Calendar_DateTime(days)").copy()
        start_idx = infer_prediction_start_idx(g, known_threshold=known_threshold)
        valid = g["q_dis_rel_pred"].notna().to_numpy()
        valid[:start_idx] = False
        if valid.any():
            adjusted = a * g.loc[valid, "q_dis_rel_pred"].astype(float) + b
            g.loc[valid, "q_dis_rel_pred"] = np.clip(adjusted, 0.0, 1.05)
        if start_idx > 0:
            g.loc[g.index[:start_idx], "q_dis_rel_pred"] = g.loc[g.index[:start_idx], "q_dis_rel"]
        groups.append(g)
    if groups:
        df = pd.concat(groups, ignore_index=True)
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    df.to_json(out_json, orient="records", lines=True)
    return out_json


def aggregate_repeated_metrics(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not results:
        raise ValueError("No repeated results to aggregate.")
    val_rmses = [float(item["val_rmse"]) for item in results]
    test_rmses = [float(item["test_rmse"]) for item in results]
    return {
        "repeat_count": len(results),
        "val_rmse_mean": float(np.mean(val_rmses)),
        "val_rmse_std": float(np.std(val_rmses)),
        "test_rmse_mean": float(np.mean(test_rmses)),
        "test_rmse_std": float(np.std(test_rmses)),
        "runs": results,
    }


def build_timellm_task3_plot_pack(
    forecast_json: str,
    df_path: str,
    allowed_cell_ids: Optional[Sequence[Any]] = None,
) -> pd.DataFrame:
    with open(forecast_json, "r", encoding="utf-8") as fh:
        pred_dict = json.load(fh)
    df = pd.read_json(df_path, lines=True)
    rows: List[Dict[str, Any]] = []
    allowed_ids: Optional[set[str]] = None
    if allowed_cell_ids is not None:
        allowed_ids = {str(int(cid)) if isinstance(cid, (int, np.integer)) or str(cid).isdigit() else str(cid) for cid in allowed_cell_ids}

    for cid, rec in pred_dict.items():
        if allowed_ids is not None and str(cid) not in allowed_ids:
            continue
        try:
            cid_num = int(cid)
            g = df[df["Cell_id"] == cid_num].sort_values("Calendar_DateTime(days)")
        except Exception:
            g = df[df["Cell_id"].astype(str) == str(cid)].sort_values("Calendar_DateTime(days)")
        if len(g) == 0:
            continue

        t_all = g["Calendar_DateTime(days)"].astype(float).to_numpy()
        y_all = g["q_dis_rel"].astype(float).to_numpy()
        start_idx = rec.get("start_idx")
        context_y = np.asarray(rec.get("context_y", []), float)
        pred_y = np.asarray(rec.get("pred_y", []), float)
        true_y = np.asarray(rec.get("true_y_until_stop", []), float)
        if start_idx is None or len(context_y) == 0:
            continue

        left = int(start_idx) - len(context_y) + 1
        if left < 0 or int(start_idx) >= len(t_all):
            continue

        fut_start = int(start_idx) + 1
        t_ctx = t_all[left:int(start_idx) + 1]
        y_ctx = y_all[left:int(start_idx) + 1]
        t_true = t_all[fut_start:fut_start + len(true_y)]
        if len(t_true) < len(pred_y):
            dt = float(np.median(np.diff(t_all))) if len(t_all) >= 2 else 1.0
            extra = [t_ctx[-1] + dt * (i + 1) for i in range(len(pred_y))]
            t_pred = np.array(extra[:len(pred_y)], dtype=float)
        else:
            t_pred = t_true[:len(pred_y)]

        meta = g.iloc[0]
        for t, y in zip(t_ctx, y_ctx):
            rows.append(
                {
                    "Cell_id": meta["Cell_id"],
                    "Cell_type": meta.get("Cell_type", ""),
                    "Temperature": meta.get("Temperature", math.nan),
                    "SOC": meta.get("SOC", math.nan),
                    "Calendar_DateTime(days)": float(t),
                    "q_dis_rel": float(y),
                    "q_dis_rel_pred": float(y),
                    "Calendar_DateTime(days)_pred": float(t),
                }
            )
        for t, y_true_i, y_pred_i in zip(t_true[:len(pred_y)], true_y[:len(pred_y)], pred_y):
            rows.append(
                {
                    "Cell_id": meta["Cell_id"],
                    "Cell_type": meta.get("Cell_type", ""),
                    "Temperature": meta.get("Temperature", math.nan),
                    "SOC": meta.get("SOC", math.nan),
                    "Calendar_DateTime(days)": float(t),
                    "q_dis_rel": float(y_true_i),
                    "q_dis_rel_pred": float(y_pred_i),
                    "Calendar_DateTime(days)_pred": float(t),
                }
            )
    return pd.DataFrame(rows)


def plot_gru_prediction_curves(
    prediction_json: str,
    out_dir: str,
    max_cells: Optional[int] = None,
    known_threshold: Optional[float] = None,
) -> List[str]:
    reset_output_dir(out_dir, ["*.png"])
    df = pd.read_json(prediction_json, lines=True)
    curve_paths: List[str] = []
    grouped = []
    for cell_id, group in df.groupby("Cell_id"):
        g = group.sort_values("Calendar_DateTime(days)").copy()
        if g["q_dis_rel_pred"].notna().sum() == 0:
            continue
        rmse = float(np.sqrt(np.mean((g["q_dis_rel"] - g["q_dis_rel_pred"]) ** 2)))
        grouped.append((cell_id, rmse, g))

    if not grouped:
        return curve_paths

    grouped.sort(key=lambda item: item[1])
    selected = grouped if max_cells is None else grouped[:max_cells]

    for cell_id, rmse, g in selected:
        first = g.iloc[0]
        pred_start_idx = infer_prediction_start_idx(g, known_threshold=known_threshold)
        anchor_idx = infer_prediction_anchor_idx(g, known_threshold=known_threshold)
        pred_curve = g["q_dis_rel_pred"].copy()
        if anchor_idx > 0:
            pred_curve.iloc[:anchor_idx] = np.nan
        pred_curve.iloc[anchor_idx] = float(g["q_dis_rel"].iloc[anchor_idx])
        plt.figure(figsize=(7.5, 4.5))
        plt.plot(g["Calendar_DateTime(days)"], g["q_dis_rel"], label="True SOH", linewidth=2)
        plt.plot(g["Calendar_DateTime(days)"], pred_curve, label="Predicted SOH", linewidth=2)
        if pred_start_idx < len(g):
            plt.axvline(
                float(g["Calendar_DateTime(days)"].iloc[pred_start_idx]),
                color="gray",
                linestyle="--",
                linewidth=1.2,
                alpha=0.7,
                label="Prediction Start",
            )
        plt.xlabel("Calendar_DateTime(days)")
        plt.ylabel("q_dis_rel")
        plt.ylim(max(0.85, float(g["q_dis_rel"].min()) - 0.02), 1.02)
        plt.title(f"Cell {cell_id} | {first['Cell_type']} | {first['Temperature']}C | SOC{int(first['SOC'])} | RMSE={rmse:.4f}")
        plt.legend(frameon=False)
        plt.tight_layout()
        out_fp = os.path.join(out_dir, f"curve_cell_{safe_name(cell_id)}.png")
        plt.savefig(out_fp, dpi=180, bbox_inches="tight")
        plt.close()
        curve_paths.append(out_fp)

    return curve_paths


def save_gru_trace_json(
    prediction_json: str,
    out_dir: str,
    max_cells: Optional[int] = None,
    known_threshold: Optional[float] = None,
) -> str:
    reset_output_dir(out_dir, ["*.json"])
    df = pd.read_json(prediction_json, lines=True)
    payload: List[Dict[str, Any]] = []
    for idx, (cell_id, group) in enumerate(df.groupby("Cell_id")):
        if max_cells is not None and idx >= max_cells:
            break
        g = group.sort_values("Calendar_DateTime(days)")
        pred_start_idx = infer_prediction_start_idx(g, known_threshold=known_threshold)
        payload.append(
            {
                "cell_id": str(cell_id),
                "cell_type": str(g["Cell_type"].iloc[0]),
                "temperature": float(g["Temperature"].iloc[0]),
                "soc": int(float(g["SOC"].iloc[0])),
                "prediction_start_idx": pred_start_idx,
                "prediction_anchor_idx": max(0, pred_start_idx - 1),
                "prediction_anchor_time_days": float(g["Calendar_DateTime(days)"].iloc[max(0, pred_start_idx - 1)]),
                "prediction_anchor_soh": float(g["q_dis_rel"].iloc[max(0, pred_start_idx - 1)]),
                "prediction_start_time_days": float(g["Calendar_DateTime(days)"].iloc[pred_start_idx]),
                "prediction_start_soh": float(g["q_dis_rel"].iloc[pred_start_idx]),
                "time_days": g["Calendar_DateTime(days)"].astype(float).tolist(),
                "true_soh": g["q_dis_rel"].astype(float).tolist(),
                "pred_soh": g["q_dis_rel_pred"].astype(float).tolist(),
                "pred_time_days": g["Calendar_DateTime(days)_pred"].astype(float).tolist(),
            }
        )
    out_fp = os.path.join(out_dir, "gru_trace_preview.json")
    with open(out_fp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return out_fp


def first_crossing_time(t: Sequence[float], y: Sequence[float], threshold: float = 0.90) -> Optional[float]:
    tt = np.asarray(t, dtype=float)
    yy = np.asarray(y, dtype=float)
    if len(tt) == 0 or len(yy) == 0:
        return None
    idx = np.where(yy <= threshold)[0]
    if len(idx) == 0:
        if len(tt) < 2:
            return None
        y1, y2 = yy[-2], yy[-1]
        t1, t2 = tt[-2], tt[-1]
        slope = (y2 - y1) / max(t2 - t1, 1e-9)
        if slope >= -1e-9:
            return None
        return float(t2 + (threshold - y2) / slope)
    i = int(idx[0])
    if i == 0:
        return float(tt[0])
    y1, y2 = yy[i - 1], yy[i]
    t1, t2 = tt[i - 1], tt[i]
    if y2 == y1:
        return float(t2)
    alpha = (threshold - y1) / (y2 - y1)
    return float(t1 + alpha * (t2 - t1))


def build_eol_metrics_from_prediction_json(prediction_json: str, threshold: float = 0.90) -> pd.DataFrame:
    df = pd.read_json(prediction_json, lines=True)
    rows: List[Dict[str, Any]] = []
    for cell_id, group in df.groupby("Cell_id"):
        g = group.sort_values("Calendar_DateTime(days)")
        t = g["Calendar_DateTime(days)"].astype(float).to_numpy()
        y_true = g["q_dis_rel"].astype(float).to_numpy()
        y_pred = g["q_dis_rel_pred"].astype(float).to_numpy()
        true_t = first_crossing_time(t, y_true, threshold=threshold)
        pred_t = first_crossing_time(t, y_pred, threshold=threshold)
        if true_t is None or pred_t is None:
            continue
        rows.append(
            {
                "cell_id": str(cell_id),
                "true_eol_days": float(true_t),
                "pred_eol_days": float(pred_t),
                "abs_err_days": float(abs(pred_t - true_t)),
            }
        )
    return pd.DataFrame(rows)


def build_eol_metrics_from_forecast_json(forecast_json: str, threshold: float = 0.90) -> pd.DataFrame:
    with open(forecast_json, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    rows: List[Dict[str, Any]] = []
    for cell_id, rec in payload.items():
        hist_t = [float(x) for x in rec.get("hist_t", [])]
        fut_t = [float(x) for x in rec.get("fut_t", [])]
        hist_true = [float(x) for x in rec.get("hist_true", [])]
        true_y = [float(x) for x in rec.get("true_y", [])]
        pred_y = [float(x) for x in rec.get("pred_y", [])]
        if not hist_t or not fut_t or not hist_true or not true_y or not pred_y:
            continue
        t_all = hist_t + fut_t
        true_all = hist_true + true_y
        pred_all = hist_true + pred_y
        true_t = first_crossing_time(t_all, true_all, threshold=threshold)
        pred_t = first_crossing_time(t_all, pred_all, threshold=threshold)
        if true_t is None or pred_t is None:
            continue
        rows.append(
            {
                "cell_id": str(cell_id),
                "true_eol_days": float(true_t),
                "pred_eol_days": float(pred_t),
                "abs_err_days": float(abs(pred_t - true_t)),
            }
        )
    return pd.DataFrame(rows)


def summarize_eol_metrics(metrics_df: pd.DataFrame) -> Dict[str, Any]:
    if metrics_df is None or len(metrics_df) == 0:
        return {"eol90_mae_days": None, "n_cells": 0}
    return {
        "eol90_mae_days": float(metrics_df["abs_err_days"].astype(float).mean()),
        "n_cells": int(len(metrics_df)),
    }


def choose_task2_model(
    gru_metrics: Dict[str, Any],
    tinybert_metrics: Dict[str, Any],
    selection_mode: str = "auto",
) -> Tuple[bool, Dict[str, Any]]:
    gru_rmse = float(gru_metrics.get("val_rmse", math.inf))
    gru_mae = float(gru_metrics.get("val_mae", math.inf))
    gru_eol = gru_metrics.get("val_eol90_mae_days")
    tiny_rmse = float(tinybert_metrics.get("val_rmse", math.inf))
    tiny_mae = float(tinybert_metrics.get("val_mae", math.inf))
    tiny_eol = tinybert_metrics.get("val_eol90_mae_days")

    selection_mode = str(selection_mode or "auto").lower()

    if selection_mode == "rmse":
        choose_tiny = tiny_rmse < gru_rmse
        return choose_tiny, {
            "selection_mode": selection_mode,
            "selection_metric": "validation_rmse",
            "decision_reason": "lower_val_rmse_wins",
        }

    if selection_mode == "mae":
        choose_tiny = tiny_mae < gru_mae
        return choose_tiny, {
            "selection_mode": selection_mode,
            "selection_metric": "validation_mae",
            "decision_reason": "lower_val_mae_wins",
        }

    if selection_mode == "eol90":
        if gru_eol is not None and tiny_eol is not None and not math.isclose(float(gru_eol), float(tiny_eol)):
            choose_tiny = float(tiny_eol) < float(gru_eol)
            return choose_tiny, {
                "selection_mode": selection_mode,
                "selection_metric": "validation_eol90_mae",
                "decision_reason": "lower_val_eol90_mae_wins",
            }
        gru_avg = float(np.mean([gru_rmse, gru_mae]))
        tiny_avg = float(np.mean([tiny_rmse, tiny_mae]))
        choose_tiny = tiny_avg < gru_avg
        return choose_tiny, {
            "selection_mode": selection_mode,
            "selection_metric": "validation_rmse_mae_average",
            "decision_reason": "missing_eol90_fallback_to_rmse_mae_average",
        }

    gru_better_rmse = gru_rmse < tiny_rmse
    gru_better_mae = gru_mae < tiny_mae
    tiny_better_rmse = tiny_rmse < gru_rmse
    tiny_better_mae = tiny_mae < gru_mae

    if gru_better_rmse and gru_better_mae:
        return False, {
            "selection_mode": selection_mode,
            "selection_metric": "validation_rmse_mae",
            "decision_reason": "gru_better_on_both_rmse_and_mae",
        }
    if tiny_better_rmse and tiny_better_mae:
        return True, {
            "selection_mode": selection_mode,
            "selection_metric": "validation_rmse_mae",
            "decision_reason": "time_llm_better_on_both_rmse_and_mae",
        }

    if gru_eol is not None and tiny_eol is not None and not math.isclose(float(gru_eol), float(tiny_eol)):
        choose_tiny = float(tiny_eol) < float(gru_eol)
        return choose_tiny, {
            "selection_mode": selection_mode,
            "selection_metric": "validation_eol90_mae",
            "decision_reason": "rmse_mae_split_then_compare_eol90",
        }

    gru_avg = float(np.mean([gru_rmse, gru_mae]))
    tiny_avg = float(np.mean([tiny_rmse, tiny_mae]))
    choose_tiny = tiny_avg < gru_avg
    return choose_tiny, {
        "selection_mode": selection_mode,
        "selection_metric": "validation_rmse_mae_average",
        "decision_reason": "rmse_mae_split_and_missing_or_tied_eol90",
    }


def plot_family_trajectories(df: pd.DataFrame, out_fp: str, title: str) -> str:
    if len(df) == 0:
        return out_fp
    Path(out_fp).parent.mkdir(parents=True, exist_ok=True)
    hue_col = "Cell_chemistry" if df["Cell_chemistry"].nunique() > 1 else "Temperature"
    labels = [str(x) for x in sorted(df[hue_col].dropna().unique(), key=lambda v: str(v))]
    cmap = plt.get_cmap("tab10")
    color_map = {lab: cmap(i % 10) for i, lab in enumerate(labels)}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [2.2, 1.1]})
    max_time = float(df["Calendar_DateTime(days)"].max())
    zoom_max = min(max_time, max(120.0, max_time * 0.12))
    for cell_id, group in df.groupby("Cell_id"):
        g = group.sort_values("Calendar_DateTime(days)")
        label = str(g[hue_col].iloc[0])
        color = color_map.get(label, "gray")
        axes[0].plot(g["Calendar_DateTime(days)"], g["q_dis_rel"] * 100.0, color=color, alpha=0.5, linewidth=1.4)
        axes[1].plot(g["Calendar_DateTime(days)"], g["q_dis_rel"] * 100.0, color=color, alpha=0.5, linewidth=1.4)
    axes[0].set_title("Full Range")
    axes[1].set_title("Early-Life Zoom")
    axes[1].set_xlim(0, zoom_max)
    for ax in axes:
        ax.set_xlabel("Calendar day")
        ax.set_ylabel("Capacity retention (%)")
        ax.grid(alpha=0.25)
    handles = [plt.Line2D([0], [0], color=color_map[lab], lw=2, label=lab) for lab in labels]
    axes[0].legend(handles=handles, frameon=False, ncol=min(4, max(1, len(handles))), loc="best")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_fp, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_fp


def plot_split_trajectories(
    df: pd.DataFrame,
    train_ids: Sequence[Any],
    val_ids: Sequence[Any],
    test_ids: Sequence[Any],
    out_fp: str,
    title: str,
) -> str:
    if len(df) == 0:
        return out_fp
    Path(out_fp).parent.mkdir(parents=True, exist_ok=True)
    train_set = {str(x) for x in train_ids}
    val_set = {str(x) for x in val_ids}
    test_set = {str(x) for x in test_ids}
    split_colors = {"train": "#4C78A8", "val": "#F58518", "test": "#E45756", "other": "#BAB0AC"}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [2.2, 1.1]})
    max_time = float(df["Calendar_DateTime(days)"].max())
    zoom_max = min(max_time, max(120.0, max_time * 0.12))
    for cell_id, group in df.groupby("Cell_id"):
        g = group.sort_values("Calendar_DateTime(days)")
        sid = str(cell_id)
        split = "other"
        if sid in train_set:
            split = "train"
        elif sid in val_set:
            split = "val"
        elif sid in test_set:
            split = "test"
        for ax in axes:
            ax.plot(
                g["Calendar_DateTime(days)"],
                g["q_dis_rel"] * 100.0,
                color=split_colors[split],
                alpha=0.70 if split != "other" else 0.25,
                linewidth=1.7 if split != "other" else 1.0,
            )
    axes[0].set_title("Split Overview")
    axes[1].set_title("Split Early-Life Zoom")
    axes[1].set_xlim(0, zoom_max)
    for ax in axes:
        ax.set_xlabel("Calendar day")
        ax.set_ylabel("Capacity retention (%)")
        ax.grid(alpha=0.25)
    handles = [plt.Line2D([0], [0], color=color, lw=2, label=label.title()) for label, color in split_colors.items() if label != "other"]
    axes[0].legend(handles=handles, frameon=False, loc="best")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_fp, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_fp


def plot_eol_parity(metrics_df: pd.DataFrame, out_fp: str, title: str) -> Optional[str]:
    if len(metrics_df) == 0:
        return None
    metrics_df = metrics_df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["true_eol_days", "pred_eol_days"]
    )
    if len(metrics_df) == 0:
        return None
    Path(out_fp).parent.mkdir(parents=True, exist_ok=True)
    lim_min = float(min(metrics_df["true_eol_days"].min(), metrics_df["pred_eol_days"].min()))
    lim_max = float(max(metrics_df["true_eol_days"].max(), metrics_df["pred_eol_days"].max()))
    mae = float(np.mean(np.abs(metrics_df["pred_eol_days"] - metrics_df["true_eol_days"])))
    mape = float(
        np.mean(np.abs(metrics_df["pred_eol_days"] - metrics_df["true_eol_days"]) / np.maximum(metrics_df["true_eol_days"], 1e-6))
        * 100.0
    )
    corr = float(np.corrcoef(metrics_df["true_eol_days"], metrics_df["pred_eol_days"])[0, 1]) if len(metrics_df) > 1 else 1.0
    plt.figure(figsize=(6.2, 5.5))
    plt.scatter(metrics_df["pred_eol_days"], metrics_df["true_eol_days"], color="#B54768", s=42, alpha=0.85)
    plt.plot([lim_min, lim_max], [lim_min, lim_max], "--", color="black", linewidth=1.0, alpha=0.7)
    plt.xlabel("Predicted cycle life (days)")
    plt.ylabel("Observed cycle life (days)")
    plt.title(title)
    plt.text(
        0.97,
        0.08,
        f"MAPE = {mape:.1f}%\nMAE = {mae:.1f} d\nr = {corr:.2f}",
        transform=plt.gca().transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
    )
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_fp, dpi=180, bbox_inches="tight")
    plt.close()
    return out_fp


def plot_eol_error_hist(metrics_df: pd.DataFrame, out_fp: str, title: str) -> Optional[str]:
    if len(metrics_df) == 0:
        return None
    metrics_df = metrics_df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["true_eol_days", "pred_eol_days"]
    )
    if len(metrics_df) == 0:
        return None
    errs = (metrics_df["pred_eol_days"] - metrics_df["true_eol_days"]).replace([np.inf, -np.inf], np.nan).dropna()
    if len(errs) == 0:
        return None
    Path(out_fp).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6.2, 4.8))
    plt.hist(errs, bins=min(12, max(5, len(errs))), color="#4C78A8", alpha=0.8, edgecolor="black", linewidth=0.4)
    plt.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    plt.xlabel("Prediction error in EOL day")
    plt.ylabel("Cell count")
    plt.title(title)
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_fp, dpi=180, bbox_inches="tight")
    plt.close()
    return out_fp


def plot_model_rmse_comparison(rows: List[Tuple[str, float, float]], out_fp: str, title: str) -> Optional[str]:
    if not rows:
        return None
    labels = [r[0] for r in rows]
    val_scores = [float(r[1]) for r in rows]
    test_scores = [float(r[2]) for r in rows]
    x = np.arange(len(labels))
    width = 0.34
    Path(out_fp).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6.8, 4.6))
    plt.bar(x - width / 2, val_scores, width=width, label="Validation RMSE", color="#72B7B2")
    plt.bar(x + width / 2, test_scores, width=width, label="Test RMSE", color="#F58518")
    plt.xticks(x, labels, rotation=10)
    plt.ylabel("RMSE")
    plt.title(title)
    plt.legend(frameon=False)
    plt.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_fp, dpi=180, bbox_inches="tight")
    plt.close()
    return out_fp


def plot_analysis_panel(
    image_paths: Sequence[Tuple[str, str]],
    out_fp: str,
    title: str,
) -> Optional[str]:
    valid_items: List[Tuple[str, str]] = []
    for label, fp in image_paths:
        if fp and Path(fp).exists():
            valid_items.append((label, fp))
    if len(valid_items) == 0:
        return None

    Path(out_fp).parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10))
    axes_flat = axes.flatten()
    for ax, (label, fp) in zip(axes_flat, valid_items):
        img = plt.imread(fp)
        ax.imshow(img)
        ax.set_title(label)
        ax.axis("off")
    for ax in axes_flat[len(valid_items):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_fp, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_fp


def copy_tree_contents(src_dir: str, dst_dir: str) -> None:
    src = Path(src_dir)
    if not src.exists():
        return
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_file():
            shutil.copy2(item, target)


def build_agent_paths_for_dataset(base_paths: AgentPaths, dataset_root: Path, dataset_name: str) -> AgentPaths:
    raw_root = dataset_root / "raw"
    processed_root = dataset_root / "processed" / "Training_Data"
    outputs_root = dataset_root / "runs"
    return AgentPaths(
        repo_root=base_paths.repo_root,
        workspace_root=base_paths.workspace_root,
        preprocessing_notebook=base_paths.preprocessing_notebook,
        preprocessing_dir=base_paths.preprocessing_dir,
        original_preprocessing_dir=str(raw_root),
        raw_meta_csv=str(raw_root / "ICWERX_cells.csv"),
        raw_meta_xlsx=str(raw_root / "ICWERX_cells.xlsx"),
        raw_df_cal_json=str(raw_root / "json_files" / "Data Processing" / "df_cal.json"),
        task2_training_root=base_paths.task2_training_root,
        task2_training_data_root=str(processed_root),
        task2_df_cal_enhanced=str(processed_root / "json_files" / "df_files" / "df_cal_enhanced.json"),
        gru_dir=base_paths.gru_dir,
        gru_model_py=base_paths.gru_model_py,
        task1_gru_dir=base_paths.task1_gru_dir,
        task1_gru_model_py=base_paths.task1_gru_model_py,
        tinybert_notebook=base_paths.tinybert_notebook,
        train_set_json=str(processed_root / "Results_selection" / "train_set.json"),
        test_set_json=str(processed_root / "Results_selection" / "test_set.json"),
        pred_and_fit_dir=str(processed_root / "pred_and_fit"),
        soh_dir=str(processed_root / "json_files" / "soh_files"),
        agent_out_dir=str(outputs_root),
        validation_root=base_paths.validation_root,
    )


def build_validation_datasets(base_paths: AgentPaths, early_pred_threshold: float) -> Dict[str, Any]:
    validation_root = Path(base_paths.validation_root)
    ensure_dir(str(validation_root))

    raw_meta = pd.read_csv(base_paths.raw_meta_csv)
    raw_df_cal = pd.read_json(base_paths.raw_df_cal_json, lines=True)
    processed_df = pd.read_json(base_paths.task2_df_cal_enhanced, lines=True)
    available_soh_tags = sorted(
        {
            int(path.stem.split("_")[-1])
            for path in Path(base_paths.soh_dir).glob("df_cal_total_soh_*.json")
            if path.stem.split("_")[-1].isdigit()
        }
    )
    processed_by_tag: Dict[int, Dict[str, pd.DataFrame]] = {}
    for soh_tag in available_soh_tags:
        processed_by_tag[soh_tag] = {
            "total": pd.read_json(Path(base_paths.soh_dir) / f"df_cal_total_soh_{soh_tag}.json", lines=True),
            "early": pd.read_json(Path(base_paths.soh_dir) / f"df_cal_early_soh_{soh_tag}.json", lines=True),
            "rest": pd.read_json(Path(base_paths.soh_dir) / f"df_cal_rest_soh_{soh_tag}.json", lines=True),
        }

    def pick_ids(df: pd.DataFrame, chemistry: str, temps: Sequence[int], soc: int, counts: Dict[int, int]) -> List[int]:
        picked: List[int] = []
        for temp in temps:
            sub = df[
                (df["Cell_type"].astype(str) == chemistry)
                & (df["Temperature"].astype(float) == float(temp))
                & (df["SOC"].astype(float).round().astype(int) == int(soc))
            ]
            ids = sorted(sub["Cell_id"].dropna().astype(int).unique().tolist())
            picked.extend(ids[: counts[temp]])
        return picked

    task1_ids = pick_ids(raw_meta, "K2 Energy LFP18650E", [45], 50, {45: 18})
    task2_ids = pick_ids(raw_meta, "K2 Energy LFP18650E", [24, 45, 60], 100, {24: 8, 45: 12, 60: 12})
    task3_ids = []
    task3_plan = {
        "K2 Energy LFP18650E": 8,
        "K2 Energy LFP18650P": 8,
        "Panasonic NCR18650GA": 8,
        "Panasonic NCR18650B": 8,
    }
    for chemistry, count in task3_plan.items():
        task3_ids.extend(pick_ids(raw_meta, chemistry, [60], 100, {60: count}))

    bundles = {
        "task1": {
            "dataset_name": "task1_validation_bundle",
            "cell_ids": sorted(set(task1_ids)),
            "scenario": Scenario(
                name="task1_validation_bundle",
                infer_from_dataset=True,
            ),
        },
        "task2": {
            "dataset_name": "task2_validation_bundle",
            "cell_ids": sorted(set(task2_ids)),
            "scenario": Scenario(
                name="task2_validation_bundle",
                infer_from_dataset=True,
            ),
        },
        "task3": {
            "dataset_name": "task3_validation_bundle",
            "cell_ids": sorted(set(task3_ids)),
            "scenario": Scenario(
                name="task3_validation_bundle",
                infer_from_dataset=True,
            ),
        },
    }

    manifest: Dict[str, Any] = {}
    for key, bundle in bundles.items():
        dataset_root = validation_root / bundle["dataset_name"]
        raw_root = dataset_root / "raw"
        processed_root = dataset_root / "processed" / "Training_Data"
        ensure_dir(str(raw_root / "json_files" / "Data Processing"))
        ensure_dir(str(processed_root / "json_files" / "df_files"))
        ensure_dir(str(processed_root / "json_files" / "soh_files"))
        ensure_dir(str(processed_root / "Results_selection"))
        ensure_dir(str(processed_root / "pred_and_fit"))

        cell_ids = set(bundle["cell_ids"])
        meta_subset = raw_meta[raw_meta["Cell_id"].astype(int).isin(cell_ids)].copy()
        raw_subset = raw_df_cal[raw_df_cal["Cell_id"].astype(int).isin(cell_ids)].copy()
        processed_subset = processed_df[processed_df["Cell_id"].astype(int).isin(cell_ids)].copy()
        meta_subset.to_csv(raw_root / "ICWERX_cells.csv", index=False)
        raw_subset.to_json(raw_root / "json_files" / "Data Processing" / "df_cal.json", orient="records", lines=True)
        shutil.copy2(base_paths.raw_meta_xlsx, raw_root / "ICWERX_cells.xlsx")

        processed_subset.to_json(processed_root / "json_files" / "df_files" / "df_cal_enhanced.json", orient="records", lines=True)
        for soh_tag, processed in processed_by_tag.items():
            total_subset = processed["total"][processed["total"]["Cell_id"].astype(int).isin(cell_ids)].copy()
            early_subset = processed["early"][processed["early"]["Cell_id"].astype(int).isin(cell_ids)].copy()
            rest_subset = processed["rest"][processed["rest"]["Cell_id"].astype(int).isin(cell_ids)].copy()
            total_subset.to_json(processed_root / "json_files" / "soh_files" / f"df_cal_total_soh_{soh_tag}.json", orient="records", lines=True)
            early_subset.to_json(processed_root / "json_files" / "soh_files" / f"df_cal_early_soh_{soh_tag}.json", orient="records", lines=True)
            rest_subset.to_json(processed_root / "json_files" / "soh_files" / f"df_cal_rest_soh_{soh_tag}.json", orient="records", lines=True)

        manifest[key] = {
            "dataset_root": str(dataset_root),
            "raw_meta_csv": str(raw_root / "ICWERX_cells.csv"),
            "raw_meta_xlsx": str(raw_root / "ICWERX_cells.xlsx"),
            "raw_df_cal_json": str(raw_root / "json_files" / "Data Processing" / "df_cal.json"),
            "df_cal_enhanced": str(processed_root / "json_files" / "df_files" / "df_cal_enhanced.json"),
            "n_cells": len(cell_ids),
            "scenario": asdict(bundle["scenario"]),
        }

    manifest_fp = validation_root / "validation_manifest.json"
    with open(manifest_fp, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    manifest["manifest_fp"] = str(manifest_fp)
    return manifest


class BatteryAgingPredictionAgent:
    ORIGINAL_CELL_TYPES = [
        "K2 Energy LFP18650E",
        "Tenergy 302030",
        "Panasonic NCR18650GA",
        "Panasonic NCR18650B",
        "K2 Energy LFP18650P",
        "Ultralife UBP001",
        "Ultralife 502030",
        "Sony-Murata US18650VTC6",
    ]

    def __init__(self, paths: Optional[AgentPaths] = None, config: Optional[AgentConfig] = None):
        workspace_root = Path(__file__).resolve().parent
        self.paths = paths or AgentPaths.defaults(workspace_root)
        self.config = config or AgentConfig()
        self.task_rows: List[Dict[str, Any]] = []
        self.selection_rows: List[Dict[str, Any]] = []
        ensure_dir(self.paths.agent_out_dir)
        ensure_dir(self.paths.pred_and_fit_dir)
        set_seed(self.config.random_seed)

    def _scenario_label(self, scenario: Scenario) -> str:
        chemistry = scenario.target_chemistry or "ALLCHEM"
        temp = f"{scenario.target_temperature}C" if scenario.target_temperature is not None else "ALLT"
        soc = f"SOC{scenario.target_soc}" if scenario.target_soc is not None else "ALLSOC"
        return scenario.name or f"{chemistry}|{temp}|{soc}"

    def _load_df(self) -> pd.DataFrame:
        return pd.read_json(self.paths.task2_df_cal_enhanced, lines=True)

    def _prepare_preprocessing_inputs(self) -> Dict[str, str]:
        src_meta = Path(self.paths.raw_meta_csv)
        src_meta_xlsx = Path(self.paths.raw_meta_xlsx)
        src_df_cal = Path(self.paths.raw_df_cal_json)
        dst_meta = Path(self.paths.preprocessing_dir) / "ICWERX_cells.csv"
        dst_meta_xlsx = Path(self.paths.preprocessing_dir) / "ICWERX_cells.xlsx"
        dst_df_cal = Path(self.paths.preprocessing_dir) / "json_files" / "Data Processing" / "df_cal.json"

        if not src_meta.exists():
            raise FileNotFoundError(f"Missing raw meta CSV: {src_meta}")
        if not src_df_cal.exists():
            raise FileNotFoundError(f"Missing raw df_cal JSON: {src_df_cal}")

        dst_meta.parent.mkdir(parents=True, exist_ok=True)
        dst_df_cal.parent.mkdir(parents=True, exist_ok=True)

        if src_meta.resolve() != dst_meta.resolve():
            shutil.copy2(src_meta, dst_meta)
        if src_meta_xlsx.exists() and src_meta_xlsx.resolve() != dst_meta_xlsx.resolve():
            shutil.copy2(src_meta_xlsx, dst_meta_xlsx)
        if src_df_cal.resolve() != dst_df_cal.resolve():
            shutil.copy2(src_df_cal, dst_df_cal)

        return {
            "raw_meta_csv": str(src_meta),
            "raw_meta_xlsx": str(src_meta_xlsx),
            "raw_df_cal_json": str(src_df_cal),
            "workspace_meta_csv": str(dst_meta),
            "workspace_meta_xlsx": str(dst_meta_xlsx),
            "workspace_df_cal_json": str(dst_df_cal),
        }

    def run_preprocessing(self, execute_notebook: bool = False) -> Dict[str, Any]:
        binding = self._prepare_preprocessing_inputs()
        executed_nb = None
        if execute_notebook:
            executed_nb = os.path.join(self.paths.agent_out_dir, "Data_Processing_executed.ipynb")
            NotebookExecutor.execute_notebook(
                notebook_path=self.paths.preprocessing_notebook,
                working_dir=self.paths.preprocessing_dir,
                output_path=executed_nb,
            )

        required = {
            "df_cal_enhanced": self.paths.task2_df_cal_enhanced,
            "df_cal_total_soh": os.path.join(self.paths.soh_dir, f"df_cal_total_soh_{int(self.config.early_pred_threshold * 100)}.json"),
            "df_cal_early_soh": os.path.join(self.paths.soh_dir, f"df_cal_early_soh_{int(self.config.early_pred_threshold * 100)}.json"),
            "df_cal_rest_soh": os.path.join(self.paths.soh_dir, f"df_cal_rest_soh_{int(self.config.early_pred_threshold * 100)}.json"),
        }
        missing = [name for name, fp in required.items() if not Path(fp).exists()]
        if missing:
            raise FileNotFoundError("Missing preprocessing outputs: " + ", ".join(missing))

        return {
            "executed_notebook": executed_nb,
            "preprocessing_notebook": self.paths.preprocessing_notebook,
            **binding,
            **required,
        }

    def _filter_df(
        self,
        df: pd.DataFrame,
        scenario: Scenario,
        chemistry: Optional[str] = None,
        chemistry_pool: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        out = df.copy()
        selected_chemistry = chemistry if chemistry is not None else scenario.target_chemistry

        if chemistry_pool is not None:
            out = out[out["Cell_type"].astype(str).isin([str(x) for x in chemistry_pool])]
        elif selected_chemistry is not None:
            out = out[out["Cell_type"].astype(str) == str(selected_chemistry)]

        if scenario.target_cell_chemistry is not None and "Cell_chemistry" in out.columns:
            out = out[out["Cell_chemistry"].astype(str) == str(scenario.target_cell_chemistry)]

        if scenario.target_temperature is not None and "Temperature" in out.columns:
            out = out[np.isclose(out["Temperature"].astype(float), float(scenario.target_temperature))]
        if scenario.target_soc is not None and "SOC" in out.columns:
            out = out[out["SOC"].astype(float).round().astype(int) == int(scenario.target_soc)]
        return out

    def profile_scenario(self, scenario: Scenario) -> Dict[str, Any]:
        df = self._load_df()
        scenario_df = self._filter_df(df, scenario)
        temp_df = df
        if scenario.target_temperature is not None:
            temp_df = df[np.isclose(df["Temperature"].astype(float), float(scenario.target_temperature))]

        return {
            "n_rows_total": int(len(df)),
            "n_cells_total": int(df["Cell_id"].nunique()),
            "n_rows_scenario": int(len(scenario_df)),
            "n_cells_scenario": int(scenario_df["Cell_id"].nunique()) if len(scenario_df) else 0,
            "n_cells_target_temperature": int(temp_df["Cell_id"].nunique()) if scenario.target_temperature is not None else None,
            "target_temperature": scenario.target_temperature,
            "target_chemistry": scenario.target_chemistry,
            "target_cell_chemistry": scenario.target_cell_chemistry,
            "target_soc": scenario.target_soc,
        }

    def infer_scenario_from_dataset(self, name: Optional[str] = None) -> Scenario:
        df = self._load_df().copy()
        if len(df) == 0:
            return Scenario(name=name)

        df["Temperature"] = pd.to_numeric(df["Temperature"], errors="coerce")
        df["SOC"] = pd.to_numeric(df["SOC"], errors="coerce")
        df = df.dropna(subset=["Cell_id", "Cell_type", "Temperature", "SOC"]).copy()
        df["SOC_int"] = df["SOC"].round().astype(int)

        group_counts = (
            df.groupby(["Cell_type", "Temperature", "SOC_int"])["Cell_id"]
            .nunique()
            .reset_index(name="n_cells")
        )
        if len(group_counts) == 0:
            return Scenario(name=name)

        if "Cell_chemistry" in df.columns:
            chem_counts = (
                df.dropna(subset=["Cell_chemistry"])
                .groupby("Cell_chemistry")["Cell_id"]
                .nunique()
                .reset_index(name="n_cells")
                .sort_values(["n_cells", "Cell_chemistry"])
                .reset_index(drop=True)
            )
            chem_col = "Cell_chemistry"
        else:
            chem_counts = (
                df.groupby("Cell_type")["Cell_id"]
                .nunique()
                .reset_index(name="n_cells")
                .sort_values(["n_cells", "Cell_type"])
                .reset_index(drop=True)
            )
            chem_col = "Cell_type"
        if len(chem_counts) >= 2:
            smallest = chem_counts.iloc[0]
            others = chem_counts.iloc[1:]
            median_other = float(others["n_cells"].median()) if len(others) else 0.0
            if median_other > 0 and float(smallest["n_cells"]) < median_other:
                sparse_df = df[df[chem_col].astype(str) == str(smallest[chem_col])]
                temp_counts = (
                    sparse_df.groupby(["Temperature", "SOC_int"])["Cell_id"]
                    .nunique()
                    .reset_index(name="n_cells")
                    .sort_values(["n_cells", "Temperature", "SOC_int"], ascending=[False, True, True])
                )
                chosen = temp_counts.iloc[0]
                return Scenario(
                    name=name,
                    target_cell_chemistry=str(smallest[chem_col]) if chem_col == "Cell_chemistry" else None,
                    target_chemistry=str(smallest["Cell_type"]) if chem_col == "Cell_type" else None,
                    target_temperature=float(chosen["Temperature"]),
                    target_soc=int(chosen["SOC_int"]),
                    task_hint="task3",
                )

        best_sparse_temp: Optional[pd.Series] = None
        best_ratio = 1.0
        for _, row in group_counts.iterrows():
            peers = group_counts[
                (group_counts["Cell_type"].astype(str) == str(row["Cell_type"]))
                & (group_counts["SOC_int"] == int(row["SOC_int"]))
                & (~np.isclose(group_counts["Temperature"], float(row["Temperature"])))
            ]
            if len(peers) == 0:
                continue
            peer_max = float(peers["n_cells"].max())
            if peer_max <= 0:
                continue
            ratio = float(row["n_cells"]) / peer_max
            if (
                row["n_cells"] < peer_max
                and ratio <= float(self.config.task2_sparse_ratio_threshold)
                and ratio < best_ratio
            ):
                best_ratio = ratio
                best_sparse_temp = row
        if best_sparse_temp is not None:
            return Scenario(
                name=name,
                target_chemistry=str(best_sparse_temp["Cell_type"]),
                target_temperature=float(best_sparse_temp["Temperature"]),
                target_soc=int(best_sparse_temp["SOC_int"]),
                task_hint="task2",
            )

        top_group = group_counts.sort_values(["n_cells", "Cell_type", "Temperature", "SOC_int"], ascending=[False, True, True, True]).iloc[0]
        return Scenario(
            name=name,
            target_chemistry=str(top_group["Cell_type"]),
            target_temperature=float(top_group["Temperature"]),
            target_soc=int(top_group["SOC_int"]),
            task_hint="task1",
        )

    def identify_task(self, scenario: Scenario) -> Tuple[str, Dict[str, Any]]:
        profile = self.profile_scenario(scenario)
        if scenario.task_hint in {"task1", "task1_standard_gru"}:
            return "task1_standard_gru", profile
        if scenario.task_hint in {"task2", "task2_sparse_temperature"}:
            return "task2_sparse_temperature", profile
        if scenario.task_hint in {"task3", "task3_holdout_chemistry"}:
            return "task3_holdout_chemistry", profile

        is_sparse_temperature = (
            scenario.target_temperature is not None
            and profile["n_cells_scenario"] <= self.config.task2_sparse_group_threshold
            and profile["n_cells_scenario"] > 0
        )
        if is_sparse_temperature:
            return "task2_sparse_temperature", profile

        if (
            scenario.target_cell_chemistry is not None
            and str(scenario.target_cell_chemistry) in set(self.config.task3_holdout_chemistries)
        ):
            return "task3_holdout_chemistry", profile

        return "task1_standard_gru", profile

    def _import_original_split_handler(self):
        handler_path = os.path.join(
            self.paths.repo_root,
            "Data_Comparison (Task 3)",
            "2.Training_UnseenCell_ML",
            "Handler_dataprocess.py",
        )
        return load_module_from_path("battery_aging_original_split_handler", handler_path)

    def _split_ids_standard_original(self, scenario: Scenario) -> Optional[Dict[str, Any]]:
        if (
            scenario.target_chemistry is None
            or scenario.target_temperature is None
            or scenario.target_soc is None
            or str(scenario.target_chemistry) not in self.ORIGINAL_CELL_TYPES
        ):
            return None

        target_temp = int(round(float(scenario.target_temperature)))
        target_soc = int(round(float(scenario.target_soc)))
        if target_temp == 24:
            values = [[24, 50], [24, 100]]
        else:
            values = [[45, 50], [60, 50], [45, 100], [60, 100]]

        try:
            pair_index = values.index([target_temp, target_soc])
        except ValueError:
            return None

        conditions = {
            "Cell_type": {
                "values": list(self.ORIGINAL_CELL_TYPES),
                "withhold_flg": [-1] * len(self.ORIGINAL_CELL_TYPES),
            },
            "Temperature-SOC": {
                "values": values,
                "pos_flg": [-1] * len(values),
            },
        }
        conditions["Cell_type"]["withhold_flg"][self.ORIGINAL_CELL_TYPES.index(str(scenario.target_chemistry))] = 0.5
        conditions["Temperature-SOC"]["pos_flg"][pair_index] = 0.25

        handler = self._import_original_split_handler()
        df = self._load_df()
        train_ids, test_ids = handler.data_split_adv2(df, conditions, test_essence_flg=1)
        if not train_ids or not test_ids:
            return None

        heldout_ids = list(test_ids)
        if len(heldout_ids) >= 2:
            mid = max(1, len(heldout_ids) // 2)
            val_ids = heldout_ids[:mid]
            final_test_ids = heldout_ids[mid:]
            if not final_test_ids:
                final_test_ids = heldout_ids[-1:]
                val_ids = heldout_ids[:-1] or heldout_ids[:1]
        else:
            val_ids = heldout_ids
            final_test_ids = heldout_ids

        return {
            "mode": "original_task1_handler_split_partitioned",
            "train_ids": train_ids,
            "val_ids": val_ids,
            "test_ids": final_test_ids,
            "final_train_ids": train_ids + val_ids,
            "final_test_ids": final_test_ids,
            "source_chemistries": None,
        }

    def _split_ids_task2_temperature(self, scenario: Scenario) -> Dict[str, Any]:
        df = self._filter_df(self._load_df(), scenario)
        cell_ids = sorted(df["Cell_id"].dropna().unique().tolist(), key=lambda x: str(x))
        if len(cell_ids) < 3:
            raise ValueError(f"Task 2 GRU requires at least 3 target-temperature cells, got {len(cell_ids)} for {scenario}.")

        rng = np.random.RandomState(self.config.random_seed)
        rng.shuffle(cell_ids)
        if len(cell_ids) == 3:
            train_ids = [cell_ids[0]]
            val_ids = [cell_ids[1]]
            test_ids = [cell_ids[2]]
        else:
            n_val = max(1, int(round(len(cell_ids) * self.config.val_frac)))
            n_test = max(1, int(round(len(cell_ids) * self.config.val_frac)))
            if n_val + n_test >= len(cell_ids):
                n_val = 1
                n_test = 1
            val_ids = cell_ids[:n_val]
            test_ids = cell_ids[n_val:n_val + n_test]
            train_ids = cell_ids[n_val + n_test:]
            if not train_ids:
                train_ids = cell_ids[n_val + n_test - 1:]
                val_ids = cell_ids[:1]
                test_ids = cell_ids[1:2]

        return {
            "mode": "task2_sparse_temperature_split",
            "train_ids": train_ids,
            "val_ids": val_ids,
            "test_ids": test_ids,
            "final_train_ids": train_ids + val_ids,
            "final_test_ids": test_ids,
            "source_chemistries": None,
        }

    def _split_ids_standard(self, scenario: Scenario) -> Dict[str, Any]:
        original_bundle = self._split_ids_standard_original(scenario)
        if original_bundle is not None:
            return original_bundle

        df = self._filter_df(self._load_df(), scenario)
        cell_ids = sorted(df["Cell_id"].dropna().unique().tolist(), key=lambda x: str(x))
        if len(cell_ids) < 3:
            raise ValueError(f"Task 1 requires at least 3 cells, got {len(cell_ids)} for {scenario}.")

        rng = np.random.RandomState(self.config.random_seed)
        rng.shuffle(cell_ids)
        n_val = max(1, int(round(len(cell_ids) * self.config.val_frac)))
        n_test = max(1, int(round(len(cell_ids) * self.config.val_frac)))
        if n_val + n_test >= len(cell_ids):
            n_val = 1
            n_test = 1
        val_ids = cell_ids[:n_val]
        test_ids = cell_ids[n_val:n_val + n_test]
        train_ids = cell_ids[n_val + n_test:]
        if not train_ids:
            train_ids = cell_ids[n_val:]
            test_ids = cell_ids[:1]
            val_ids = cell_ids[1:2]

        return {
            "mode": "standard",
            "train_ids": train_ids,
            "val_ids": val_ids,
            "test_ids": test_ids,
            "final_train_ids": train_ids + val_ids,
            "final_test_ids": test_ids,
            "source_chemistries": None,
        }

    def _split_ids_holdout_chemistry(self, scenario: Scenario) -> Dict[str, Any]:
        if scenario.target_cell_chemistry is None:
            raise ValueError("Task 3 requires target_cell_chemistry.")

        chemistry_pool = list(self.config.task3_holdout_chemistries)
        source_chemistries = [chem for chem in chemistry_pool if chem != str(scenario.target_cell_chemistry)]
        df = self._load_df().copy()
        if "Cell_chemistry" not in df.columns:
            raise ValueError("Task 3 requires Cell_chemistry column.")
        base_scenario = Scenario(target_temperature=scenario.target_temperature, target_soc=scenario.target_soc)
        df = self._filter_df(df, base_scenario)
        df = df[df["Cell_chemistry"].astype(str).isin(chemistry_pool)].copy()

        source_df = df[df["Cell_chemistry"].astype(str).isin(source_chemistries)]
        target_df = df[df["Cell_chemistry"].astype(str) == str(scenario.target_cell_chemistry)]
        source_ids = sorted(source_df["Cell_id"].dropna().unique().tolist(), key=lambda x: str(x))
        target_ids = sorted(target_df["Cell_id"].dropna().unique().tolist(), key=lambda x: str(x))
        if len(source_ids) < 2 or len(target_ids) < 2:
            raise ValueError(
                f"Task 3 split failed for {scenario}. source_ids={len(source_ids)}, target_ids={len(target_ids)}"
            )

        rng = np.random.RandomState(self.config.random_seed)
        rng.shuffle(target_ids)
        n_val = max(1, int(round(len(target_ids) * self.config.val_frac)))
        if n_val >= len(target_ids):
            n_val = 1
        val_ids = target_ids[:n_val]
        test_ids = target_ids[n_val:]
        if not test_ids:
            val_ids = target_ids[:1]
            test_ids = target_ids[1:]
        if not test_ids:
            raise ValueError("Task 3 needs at least 2 target chemistry cells.")

        return {
            "mode": "holdout_chemistry",
            "train_ids": source_ids,
            "val_ids": val_ids,
            "test_ids": test_ids,
            "final_train_ids": source_ids,
            "final_test_ids": test_ids,
            "source_chemistries": source_chemistries,
        }

    def _get_gru_split_bundle(self, scenario: Scenario, task_type: str) -> Dict[str, Any]:
        if (
            scenario.explicit_train_ids is not None
            and scenario.explicit_val_ids is not None
            and scenario.explicit_test_ids is not None
        ):
            return {
                "mode": "explicit_bundle_split",
                "train_ids": list(scenario.explicit_train_ids),
                "val_ids": list(scenario.explicit_val_ids),
                "test_ids": list(scenario.explicit_test_ids),
                "final_train_ids": list(scenario.explicit_final_train_ids or (list(scenario.explicit_train_ids) + list(scenario.explicit_val_ids))),
                "final_test_ids": list(scenario.explicit_final_test_ids or list(scenario.explicit_test_ids)),
                "source_chemistries": scenario.explicit_source_chemistries,
            }
        if task_type == "task3_holdout_chemistry":
            return self._split_ids_holdout_chemistry(scenario)
        if task_type == "task2_sparse_temperature":
            return self._split_ids_task2_temperature(scenario)
        return self._split_ids_standard(scenario)

    def _write_split_files(self, train_ids: Sequence[str], test_ids: Sequence[str], data_root: Optional[str] = None) -> None:
        def normalize_ids(values: Sequence[Any]) -> List[Any]:
            normalized: List[Any] = []
            for value in values:
                if isinstance(value, str) and value.isdigit():
                    normalized.append(int(value))
                elif isinstance(value, np.integer):
                    normalized.append(int(value))
                else:
                    normalized.append(value)
            return normalized

        if data_root is None:
            train_fp = Path(self.paths.train_set_json)
            test_fp = Path(self.paths.test_set_json)
        else:
            root = Path(data_root)
            train_fp = root / "Results_selection" / "train_set.json"
            test_fp = root / "Results_selection" / "test_set.json"
        ensure_dir(str(train_fp.parent))

        with open(train_fp, "w", encoding="utf-8") as fh:
            json.dump(normalize_ids(train_ids), fh, indent=2)
        with open(test_fp, "w", encoding="utf-8") as fh:
            json.dump(normalize_ids(test_ids), fh, indent=2)

    def _import_battery_model(self):
        if self.paths.gru_dir not in sys.path:
            sys.path.insert(0, self.paths.gru_dir)
        return load_module_from_path("battery_model_agent_workspace", self.paths.gru_model_py)

    def _import_task1_battery_model(self):
        if self.paths.task1_gru_dir not in sys.path:
            sys.path.insert(0, self.paths.task1_gru_dir)
        return load_module_from_path("battery_model_agent_workspace_task1", self.paths.task1_gru_model_py)

    def _import_task3_timellm_module(self):
        module_path = os.path.join(
            self.paths.workspace_root,
            "models",
            "time_llm_rolling",
            "task3_time_llm.py",
        )
        return load_module_from_path("task3_time_llm_module", module_path)

    def _run_gru_pass(
        self,
        train_ids: Sequence[str],
        test_ids: Sequence[str],
        save_prefix: str,
        data_root: Optional[str] = None,
        early_pred_threshold: Optional[float] = None,
        curve_out_dir: Optional[str] = None,
        trace_out_dir: Optional[str] = None,
        known_threshold: Optional[float] = None,
        task_type: Optional[str] = None,
        model_artifact_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        target_data_root = data_root or self.paths.task2_training_data_root
        self._write_split_files(train_ids, test_ids, data_root=target_data_root)
        os.environ["BAP_DATA_ROOT"] = target_data_root
        os.environ["BAP_GRU_AUG_MULTIPLIER"] = str(int(self.config.gru_aug_multiplier))
        os.environ["BAP_GRU_AUG_MIN_TRAIN"] = str(int(self.config.gru_aug_min_train))
        os.environ["BAP_GRU_AUG_NOISE"] = str(float(self.config.gru_aug_noise))
        use_task1_original = task_type == "task1_standard_gru"
        module = self._import_task1_battery_model() if use_task1_original else self._import_battery_model()
        BatteryModel = module.BatteryModel
        effective_overlength = self.config.gru_overlength

        model_dir = self.paths.task1_gru_dir if use_task1_original else self.paths.gru_dir
        with pushd(model_dir):
            threshold = self.config.early_pred_threshold if early_pred_threshold is None else early_pred_threshold
            battery_model = BatteryModel(early_pred_threshold=threshold)
            batch_size_train = max(1, len(train_ids) // self.config.gru_batch_divisor + 1)
            (
                x_train,
                y_train,
                x_train_not,
                x_test,
                y_test,
                x_test_not,
                input_length,
                _output_length,
                steps_per_epoch,
            ) = battery_model.prepare_datasets(
                batch_size=batch_size_train,
                overlength=effective_overlength,
            )
            xx_train, xx_test = battery_model.prepare_xx(x_train, x_test, input_length)
            (
                model,
                encoder_inputs,
                encoder_states,
                decoder_inputs,
                decoder,
                decoder_dense,
            ) = battery_model.build_model(
                num_input_features=2,
                num_output_features=1,
                layers=list(self.config.gru_layers),
                learning_rate=self.config.gru_learning_rate,
            )
            history = battery_model.train_model(
                model,
                xx_train,
                y_train,
                x_train_not,
                xx_test,
                y_test,
                x_test_not,
                self.config.gru_epochs,
                max(1, steps_per_epoch),
            )
            model_artifacts: Dict[str, Any] = {}
            if model_artifact_dir is not None:
                ensure_dir(model_artifact_dir)
                weights_fp = os.path.join(model_artifact_dir, "gru_model.weights.h5")
                model.save_weights(weights_fp)
                model_artifacts["weights_path"] = weights_fp
                keras_fp = os.path.join(model_artifact_dir, "gru_model.keras")
                try:
                    model.save(keras_fp, include_optimizer=False)
                    model_artifacts["keras_model_path"] = keras_fp
                except Exception as exc:  # pragma: no cover - best effort export
                    model_artifacts["keras_model_error"] = str(exc)
                meta_fp = os.path.join(model_artifact_dir, "gru_model_meta.json")
                with open(meta_fp, "w", encoding="utf-8") as fh:
                    json.dump(
                        {
                            "task_type": task_type,
                            "save_prefix": save_prefix,
                            "train_ids": list(train_ids),
                            "test_ids": list(test_ids),
                            "early_pred_threshold": float(threshold),
                            "gru_layers": list(self.config.gru_layers),
                            "gru_learning_rate": float(self.config.gru_learning_rate),
                            "gru_epochs": int(self.config.gru_epochs),
                            "gru_overlength": int(effective_overlength),
                            "input_length": int(input_length),
                            "history_length": len(history.history["loss"]) if "loss" in history.history else None,
                            "final_train_loss": float(history.history["loss"][-1]) if "loss" in history.history else None,
                            "final_val_loss": float(history.history["val_loss"][-1]) if "val_loss" in history.history else None,
                            "weights_path": model_artifacts.get("weights_path"),
                            "keras_model_path": model_artifacts.get("keras_model_path"),
                        },
                        fh,
                        ensure_ascii=False,
                        indent=2,
                    )
                model_artifacts["meta_path"] = meta_fp
            enc_pred, dec_pred = battery_model.build_inference_models(
                encoder_inputs,
                encoder_states,
                decoder_inputs,
                decoder,
                decoder_dense,
                layers=list(self.config.gru_layers),
            )
            y_pred = battery_model.calculate_pred(
                x_test,
                y_test,
                enc_pred,
                dec_pred,
                batch_size=max(1, steps_per_epoch),
            )
            over = effective_overlength
            if use_task1_original:
                rmse_days = float(np.sqrt(np.mean((y_test[:, over:, :1] - y_pred[:, over:, :]) ** 2)))
            else:
                rmse_days = float(np.sqrt(np.mean((y_test[:, over:, :] - y_pred[:, over:, :]) ** 2)))
            pred_json = battery_model.process_results(
                x_test,
                y_test,
                y_pred,
                savefilename=save_prefix,
                overlength=over,
                test_or_train="test",
            )

        q_metrics = compute_q_rmse_from_prediction_json(pred_json)
        curve_paths = (
            plot_gru_prediction_curves(pred_json, curve_out_dir, known_threshold=known_threshold)
            if curve_out_dir is not None
            else []
        )
        trace_json = (
            save_gru_trace_json(pred_json, trace_out_dir, known_threshold=known_threshold)
            if trace_out_dir is not None
            else None
        )
        return {
            "rmse_days": rmse_days,
            "rmse_q": q_metrics["rmse_q"],
            "q_coverage": q_metrics["coverage"],
            "prediction_json": pred_json,
            "curve_plots": curve_paths,
            "trace_json": trace_json,
            "history_length": len(history.history["loss"]) if "loss" in history.history else None,
            "final_train_loss": float(history.history["loss"][-1]) if "loss" in history.history else None,
            "final_val_loss": float(history.history["val_loss"][-1]) if "val_loss" in history.history else None,
            "augmentation_count": int(getattr(battery_model, "last_augmentation_count", 0)),
            "model_artifacts": model_artifacts,
        }

    def run_gru_pipeline(self, scenario: Scenario, task_type: str, scenario_out_dir: str) -> Dict[str, Any]:
        ensure_dir(scenario_out_dir)
        bundle = self._get_gru_split_bundle(scenario, task_type)
        early_pred_threshold = self.config.task3_early_pred_threshold if task_type == "task3_holdout_chemistry" else self.config.task1_early_pred_threshold

        validation = self._run_gru_pass(
            train_ids=bundle["train_ids"],
            test_ids=bundle["val_ids"],
            save_prefix="agent_val_predicted",
            data_root=scenario.model_data_root,
            early_pred_threshold=early_pred_threshold,
            curve_out_dir=os.path.join(scenario_out_dir, "val_curves"),
            trace_out_dir=os.path.join(scenario_out_dir, "val_trace"),
            known_threshold=early_pred_threshold,
            task_type=task_type,
        )
        final_eval = self._run_gru_pass(
            train_ids=bundle["final_train_ids"],
            test_ids=bundle["final_test_ids"],
            save_prefix="agent_test_predicted",
            data_root=scenario.model_data_root,
            early_pred_threshold=early_pred_threshold,
            curve_out_dir=os.path.join(scenario_out_dir, "test_curves"),
            trace_out_dir=os.path.join(scenario_out_dir, "test_trace"),
            known_threshold=early_pred_threshold,
            task_type=task_type,
            model_artifact_dir=os.path.join(scenario_out_dir, "model_artifacts"),
        )

        val_json_copy = os.path.join(scenario_out_dir, Path(validation["prediction_json"]).name)
        test_json_copy = os.path.join(scenario_out_dir, Path(final_eval["prediction_json"]).name)
        shutil.copy2(validation["prediction_json"], val_json_copy)
        shutil.copy2(final_eval["prediction_json"], test_json_copy)

        if task_type == "task3_holdout_chemistry":
            calib = fit_q_linear_calibrator(val_json_copy, known_threshold=early_pred_threshold)
            val_json_copy = apply_q_linear_calibrator(
                val_json_copy,
                os.path.join(scenario_out_dir, "calibrated_" + Path(val_json_copy).name),
                calib["a"],
                calib["b"],
                known_threshold=early_pred_threshold,
            )
            test_json_copy = apply_q_linear_calibrator(
                test_json_copy,
                os.path.join(scenario_out_dir, "calibrated_" + Path(test_json_copy).name),
                calib["a"],
                calib["b"],
                known_threshold=early_pred_threshold,
            )
            validation["rmse_q"] = compute_q_rmse_from_prediction_json(val_json_copy)["rmse_q"]
            validation["q_coverage"] = compute_q_rmse_from_prediction_json(val_json_copy)["coverage"]
            final_eval["rmse_q"] = compute_q_rmse_from_prediction_json(test_json_copy)["rmse_q"]
            final_eval["q_coverage"] = compute_q_rmse_from_prediction_json(test_json_copy)["coverage"]
            validation["curve_plots"] = plot_gru_prediction_curves(
                val_json_copy,
                os.path.join(scenario_out_dir, "val_curves"),
                known_threshold=early_pred_threshold,
            )
            final_eval["curve_plots"] = plot_gru_prediction_curves(
                test_json_copy,
                os.path.join(scenario_out_dir, "test_curves"),
                known_threshold=early_pred_threshold,
            )
            validation["trace_json"] = save_gru_trace_json(
                val_json_copy,
                os.path.join(scenario_out_dir, "val_trace"),
                known_threshold=early_pred_threshold,
            )
            final_eval["trace_json"] = save_gru_trace_json(
                test_json_copy,
                os.path.join(scenario_out_dir, "test_trace"),
                known_threshold=early_pred_threshold,
            )

        val_q_metrics = compute_q_metrics_from_prediction_json(val_json_copy)
        test_q_metrics = compute_q_metrics_from_prediction_json(test_json_copy)
        val_eol_metrics = summarize_eol_metrics(build_eol_metrics_from_prediction_json(val_json_copy, threshold=0.90))
        test_eol_metrics = summarize_eol_metrics(build_eol_metrics_from_prediction_json(test_json_copy, threshold=0.90))

        return {
            "model_name": "GRU",
            "task_type": task_type,
            "chosen_output_dir": scenario_out_dir,
            "split_mode": bundle["mode"],
            "source_chemistries": bundle["source_chemistries"],
            "train_ids": bundle["train_ids"],
            "val_ids": bundle["val_ids"],
            "test_ids": bundle["test_ids"],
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
            "history_length": final_eval["history_length"],
            "final_train_loss": final_eval["final_train_loss"],
            "final_val_loss": final_eval["final_val_loss"],
            "augmentation_count": final_eval.get("augmentation_count", 0),
            "model_artifacts": final_eval.get("model_artifacts", {}),
        }

    def run_task3_timellm_pipeline(self, scenario: Scenario, scenario_out_dir: str) -> Dict[str, Any]:
        ensure_dir(scenario_out_dir)
        bundle = self._get_gru_split_bundle(scenario, "task3_holdout_chemistry")
        chem_label = str(scenario.target_cell_chemistry) if scenario.target_cell_chemistry is not None else None
        if not chem_label:
            raise ValueError("Task3 Time-LLM requires target_cell_chemistry.")

        module = self._import_task3_timellm_module()
        result = module.run_task3_timellm_rolling(
            df_path=scenario.model_df_path or self.paths.task2_df_cal_enhanced,
            train_ids=bundle["train_ids"],
            val_ids=bundle["val_ids"],
            test_ids=bundle["test_ids"],
            out_dir=scenario_out_dir,
            seed=self.config.random_seed,
            context_len=self.config.task3_timellm_context_len,
            epochs=self.config.task3_timellm_epochs,
            known_soh_start=self.config.task3_early_pred_threshold,
        )
        result.update(
            {
                "task_type": "task3_holdout_chemistry",
                "split_mode": "task3_timellm_v2_style_rolling",
                "source_chemistries": bundle["source_chemistries"],
                "train_ids": bundle["train_ids"],
                "val_ids": bundle["val_ids"],
                "test_ids": bundle["test_ids"],
                "chemistry_label": chem_label,
                "notebook_reference": str(
                    Path(self.paths.repo_root)
                    / "Data_Comparison (Task 3)"
                    / "2.Training_UnseenCell_ML"
                    / "Time_LLM_v2.ipynb"
                ),
            }
        )
        return result

    def run_task3_repeated_selection(self, scenario: Scenario, scenario_out_dir: str) -> Dict[str, Any]:
        ensure_dir(scenario_out_dir)
        if self.config.task3_gru_only:
            gru_result = self.run_gru_pipeline(
                scenario,
                "task3_holdout_chemistry",
                os.path.join(scenario_out_dir, "gru_run_1"),
            )
            out = dict(gru_result)
            out["selected_model"] = "GRU"
            out["repeat_runs"] = 1
            out["val_rmse_mean"] = float(gru_result["val_rmse"])
            out["val_rmse_std"] = 0.0
            out["test_rmse_mean"] = float(gru_result["test_rmse"])
            out["test_rmse_std"] = 0.0
            out["comparison"] = {
                "gru": aggregate_repeated_metrics([gru_result]),
            }
            out["chosen_output_dir"] = os.path.join(scenario_out_dir, "gru_run_1")
            out["routing_reason"] = {
                "task": "task3_holdout_chemistry",
                "target_temperature": scenario.target_temperature,
                "target_chemistry": scenario.target_chemistry,
                "target_cell_chemistry": scenario.target_cell_chemistry,
                "target_soc": scenario.target_soc,
                "selection_metric": "gru_only",
            }
            for key in ["val_prediction_json", "test_prediction_json", "val_trace_json", "test_trace_json"]:
                if out.get(key):
                    shutil.copy2(out[key], os.path.join(scenario_out_dir, Path(out[key]).name))
            copy_tree_contents(os.path.join(os.path.dirname(out["val_trace_json"]), "..", "val_curves"), os.path.join(scenario_out_dir, "val_curves"))
            copy_tree_contents(os.path.join(os.path.dirname(out["test_trace_json"]), "..", "test_curves"), os.path.join(scenario_out_dir, "test_curves"))
            copy_tree_contents(os.path.dirname(out["val_trace_json"]), os.path.join(scenario_out_dir, "val_trace"))
            copy_tree_contents(os.path.dirname(out["test_trace_json"]), os.path.join(scenario_out_dir, "test_trace"))
            return out

        gru_runs: List[Dict[str, Any]] = []
        timellm_runs: List[Dict[str, Any]] = []

        for run_idx in range(self.config.task3_repeat_runs):
            set_seed(self.config.random_seed)
            gru_runs.append(
                self.run_gru_pipeline(
                    scenario,
                    "task3_holdout_chemistry",
                    os.path.join(scenario_out_dir, f"gru_run_{run_idx + 1}"),
                )
            )
            set_seed(self.config.random_seed)
            timellm_runs.append(
                self.run_task3_timellm_pipeline(
                    scenario,
                    os.path.join(scenario_out_dir, f"time_llm_run_{run_idx + 1}"),
                )
            )

        gru_stats = aggregate_repeated_metrics(gru_runs)
        timellm_stats = aggregate_repeated_metrics(timellm_runs)
        choose_timellm = timellm_stats["val_rmse_mean"] < gru_stats["val_rmse_mean"]
        chosen_runs = timellm_runs if choose_timellm else gru_runs
        chosen_stats = timellm_stats if choose_timellm else gru_stats
        chosen_model = "Time-LLM-Rolling" if choose_timellm else "GRU"
        best_idx = int(np.argmin([float(item["val_rmse"]) for item in chosen_runs]))
        best_run = chosen_runs[best_idx]

        repeated_summary_fp = os.path.join(scenario_out_dir, "task3_repeated_metrics.json")
        with open(repeated_summary_fp, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "selected_model": chosen_model,
                    "gru": gru_stats,
                    "time_llm": timellm_stats,
                },
                fh,
                ensure_ascii=False,
                indent=2,
            )

        out = dict(best_run)
        out["selected_model"] = chosen_model
        out["repeat_runs"] = self.config.task3_repeat_runs
        out["val_rmse_mean"] = chosen_stats["val_rmse_mean"]
        out["val_rmse_std"] = chosen_stats["val_rmse_std"]
        out["test_rmse_mean"] = chosen_stats["test_rmse_mean"]
        out["test_rmse_std"] = chosen_stats["test_rmse_std"]
        out["comparison"] = {
            "gru": gru_stats,
            "time_llm": timellm_stats,
        }
        out["repeated_summary_json"] = repeated_summary_fp
        out["chosen_output_dir"] = os.path.join(
            scenario_out_dir,
            f"{'time_llm' if choose_timellm else 'gru'}_run_{best_idx + 1}",
        )
        out["routing_reason"] = {
            "task": "task3_holdout_chemistry",
            "target_temperature": scenario.target_temperature,
            "target_chemistry": scenario.target_chemistry,
            "target_cell_chemistry": scenario.target_cell_chemistry,
            "target_soc": scenario.target_soc,
            "selection_metric": "validation_rmse_mean",
        }
        for key in ["val_prediction_json", "test_prediction_json", "val_trace_json", "test_trace_json"]:
            if best_run.get(key):
                shutil.copy2(best_run[key], os.path.join(scenario_out_dir, Path(best_run[key]).name))
        copy_tree_contents(os.path.join(os.path.dirname(best_run["val_trace_json"]), "..", "val_curves"), os.path.join(scenario_out_dir, "val_curves"))
        copy_tree_contents(os.path.join(os.path.dirname(best_run["test_trace_json"]), "..", "test_curves"), os.path.join(scenario_out_dir, "test_curves"))
        copy_tree_contents(os.path.dirname(best_run["val_trace_json"]), os.path.join(scenario_out_dir, "val_trace"))
        copy_tree_contents(os.path.dirname(best_run["test_trace_json"]), os.path.join(scenario_out_dir, "test_trace"))
        return out

    def _load_tinybert_module(self) -> types.ModuleType:
        source = NotebookExecutor.extract_last_code_cell(self.paths.tinybert_notebook)
        module = types.ModuleType("battery_aging_tinybert_module")
        module.__dict__["__name__"] = "battery_aging_tinybert_module"
        exec(source, module.__dict__)
        return module

    def run_tinybert_pipeline(self, scenario: Scenario, scenario_out_dir: str) -> Dict[str, Any]:
        if scenario.target_chemistry is None or scenario.target_soc is None or scenario.target_temperature is None:
            raise ValueError("Task 2 TinyBERT pipeline requires chemistry, temperature, and SOC.")

        ensure_dir(scenario_out_dir)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        with pushd(str(Path(self.paths.tinybert_notebook).resolve().parent)):
            module = self._load_tinybert_module()
            module.DF_PATH = scenario.model_df_path or self.paths.task2_df_cal_enhanced
            module.OUT_DIR = scenario_out_dir
            module.SELECTED_BATTERY_GROUPS = [(str(scenario.target_chemistry), int(scenario.target_soc))]
            module.UNSEEN_TEMPS = [float(scenario.target_temperature)]
            if hasattr(module, "SOH_KNOWN_START"):
                module.SOH_KNOWN_START = float(self.config.early_pred_threshold)
            if hasattr(module, "BASELINE_ANCHOR_SOH"):
                module.BASELINE_ANCHOR_SOH = float(self.config.early_pred_threshold)
            module.TARGET_TEMP_TRAIN_FRAC = float(self.config.tinybert_target_temp_train_frac)
            module.MIN_TARGET_TEMP_TRAIN_CELLS = int(self.config.tinybert_min_target_temp_train_cells)
            module.VAL_FRAC = float(self.config.tinybert_val_frac)
            module.ENABLE_FEWSHOT_TARGET_TEMP = bool(self.config.tinybert_enable_fewshot_target_temp)
            module.BATCH_SIZE = int(self.config.tinybert_batch_size)
            module.EPOCHS = int(self.config.tinybert_epochs)
            if hasattr(module, "GLOBAL_BASELINE_EPOCHS"):
                module.GLOBAL_BASELINE_EPOCHS = int(self.config.tinybert_global_baseline_epochs)
            os.makedirs(module.OUT_DIR, exist_ok=True)

            df = pd.read_json(module.DF_PATH, lines=True)
            temp_col = module.find_col(df, module.TEMP_COL_CANDIDATES)
            type_col = module.find_col(df, module.TYPE_COL_CANDIDATES)
            soc_col = module.find_col(df, module.SOC_COL_CANDIDATES)
            if temp_col is None or type_col is None or soc_col is None:
                raise ValueError("TinyBERT pipeline could not locate temp/type/soc columns.")

            df = module.filter_to_selected_six_groups(df, type_col, soc_col)
            group_tag = module.make_group_name(str(scenario.target_chemistry), int(scenario.target_soc))

            df_group = df.copy()
            df_group["_soc_norm"] = module.normalize_soc_series(df_group[soc_col])
            df_group = df_group[
                (df_group[type_col].astype(str) == str(scenario.target_chemistry))
                & (df_group["_soc_norm"] == int(scenario.target_soc))
            ].copy()
            if len(df_group) == 0:
                raise ValueError(f"No rows for TinyBERT group {group_tag}.")

            cell_temp_map = module.build_cell_meta_map(df_group, temp_col)
            cell_soc_map = module.build_cell_meta_map(df_group, soc_col)
            if (
                scenario.explicit_train_ids is not None
                and scenario.explicit_val_ids is not None
                and scenario.explicit_test_ids is not None
            ):
                train_ids = [int(x) if str(x).isdigit() else x for x in scenario.explicit_train_ids]
                val_ids = [int(x) if str(x).isdigit() else x for x in scenario.explicit_val_ids]
                test_ids = [int(x) if str(x).isdigit() else x for x in scenario.explicit_test_ids]
                train_pool_ids = train_ids + val_ids
                target_train_ids = []
                source_ids = sorted(set(train_ids) - set([cid for cid in train_ids if cid in test_ids]))
                split_info = {
                    "mode": "explicit_bundle_split",
                    "train_visible_ids": train_ids,
                    "val_ids": val_ids,
                    "test_ids": test_ids,
                }
            else:
                train_pool_ids, test_ids, target_train_ids, source_ids, split_info = module.split_ids_by_unseen_temperature_fewshot(
                    df_group,
                    module.CELL_COL,
                    temp_col,
                    unseen_temps=module.UNSEEN_TEMPS,
                    target_train_frac=module.TARGET_TEMP_TRAIN_FRAC,
                    min_target_train_cells=module.MIN_TARGET_TEMP_TRAIN_CELLS,
                    seed=module.SEED,
                    enable_fewshot=module.ENABLE_FEWSHOT_TARGET_TEMP,
                )
                train_ids, val_ids = module.split_train_val(train_pool_ids, val_frac=module.VAL_FRAC, seed=module.SEED)
                if not train_ids:
                    raise ValueError(f"No TinyBERT train ids for {group_tag}.")

            baseline_model, baseline_artifact = module.fit_global_baseline_for_group(df_group, cell_temp_map, cell_soc_map)
            if baseline_model is None:
                raise ValueError(f"TinyBERT baseline fit failed for {group_tag}.")

            baseline_json = os.path.join(scenario_out_dir, f"global_baseline_params_{group_tag}.json")
            with open(baseline_json, "w", encoding="utf-8") as fh:
                json.dump(baseline_artifact, fh, ensure_ascii=False, indent=2)

            baseline_example_plots = module.save_lineplot_global_baseline_examples(
                df_group=df_group,
                baseline_model=baseline_model,
                cell_temp_map=cell_temp_map,
                cell_soc_map=cell_soc_map,
                group_tag=group_tag,
                out_dir=scenario_out_dir,
                n_examples=6,
            )

            train_out = module.train_param_head(
                df_group=df_group,
                train_ids=train_ids,
                val_ids=val_ids,
                test_ids=test_ids,
                cell_temp_map=cell_temp_map,
                cell_soc_map=cell_soc_map,
                baseline_model=baseline_model,
                run_tag=f"agent_{group_tag}",
            )

            val_overall = train_out.get("val_overall")
            test_overall = train_out.get("test_overall")
            val_packed = train_out.get("val_packed")
            test_packed = train_out.get("test_packed")

            val_detail_csv = None
            val_overall_json = None
            val_forecast_json = None
            detail_csv = None
            overall_json = None
            forecast_json = None
            metric_plots = None
            test_curve_plots = []
            if val_packed is not None:
                val_dfw, val_details = val_packed
                val_detail_csv = os.path.join(scenario_out_dir, f"val_details_{group_tag}.csv")
                val_overall_json = os.path.join(scenario_out_dir, f"val_overall_{group_tag}.json")
                val_forecast_json = os.path.join(scenario_out_dir, f"val_forecast_{group_tag}.json")
                val_dfw.to_csv(val_detail_csv, index=False)
                with open(val_overall_json, "w", encoding="utf-8") as fh:
                    json.dump(val_overall, fh, ensure_ascii=False, indent=2)
                with open(val_forecast_json, "w", encoding="utf-8") as fh:
                    json.dump(val_details, fh, ensure_ascii=False, indent=2)
            if test_packed is not None:
                dfw, details = test_packed
                detail_csv = os.path.join(scenario_out_dir, f"test_details_{group_tag}.csv")
                overall_json = os.path.join(scenario_out_dir, f"test_overall_{group_tag}.json")
                forecast_json = os.path.join(scenario_out_dir, f"forecast_{group_tag}.json")
                dfw.to_csv(detail_csv, index=False)
                with open(overall_json, "w", encoding="utf-8") as fh:
                    json.dump(test_overall, fh, ensure_ascii=False, indent=2)
                with open(forecast_json, "w", encoding="utf-8") as fh:
                    json.dump(details, fh, ensure_ascii=False, indent=2)
                metric_plots = module.save_metric_plots(dfw, group_tag, scenario_out_dir)
                if len(dfw) > 0:
                    ranked = dfw.sort_values("rmse").reset_index(drop=True)
                    indices = [0, len(ranked) // 2, len(ranked) - 1]
                    chosen_ids = []
                    for idx in indices:
                        cid = str(ranked.loc[idx, "cell_id"])
                        if cid not in chosen_ids:
                            chosen_ids.append(cid)
                    for cid in chosen_ids:
                        if cid in details:
                            test_curve_plots.append({"cell_id": cid, **module.save_example_forecast_plot(cid, details[cid], group_tag, scenario_out_dir)})

            benchmark = None
            benchmark_fp = None
            if self.config.tinybert_run_benchmark:
                benchmark, benchmark_fp = module.run_runtime_memory_bandwidth_benchmark(
                    out_dir=scenario_out_dir,
                    use_turboquant=True,
                    batch_size=module.BATCH_SIZE,
                    seq_len=module.PRE_CONTEXT_LEN,
                )

        return {
            "model_name": "TinyBERT+Baseline+QuantTurbo",
            "task_type": "task2_sparse_temperature",
            "group_tag": group_tag,
            "train_ids": train_ids,
            "val_ids": val_ids,
            "test_ids": test_ids,
            "split_info": split_info,
            "target_train_ids": target_train_ids,
            "source_ids": source_ids,
            "baseline_json": baseline_json,
            "baseline_example_plots": baseline_example_plots,
            "model_fp": train_out.get("model_fp"),
            "log_fp": train_out.get("log_fp"),
            "val_rmse": float(val_overall["rmse_mean"]) if val_overall is not None else math.inf,
            "test_rmse": float(test_overall["rmse_mean"]) if test_overall is not None else math.inf,
            "val_mae": float(val_overall["mae_mean"]) if val_overall is not None and "mae_mean" in val_overall else math.inf,
            "test_mae": float(test_overall["mae_mean"]) if test_overall is not None and "mae_mean" in test_overall else math.inf,
            "val_eol90_mae_days": summarize_eol_metrics(build_eol_metrics_from_forecast_json(val_forecast_json, threshold=0.90)).get("eol90_mae_days") if val_forecast_json else None,
            "test_eol90_mae_days": summarize_eol_metrics(build_eol_metrics_from_forecast_json(forecast_json, threshold=0.90)).get("eol90_mae_days") if forecast_json else None,
            "val_detail_csv": val_detail_csv,
            "val_overall_json": val_overall_json,
            "val_forecast_json": val_forecast_json,
            "detail_csv": detail_csv,
            "overall_json": overall_json,
            "forecast_json": forecast_json,
            "metric_plots": metric_plots,
            "test_curve_plots": test_curve_plots,
            "benchmark": benchmark,
            "benchmark_fp": benchmark_fp,
        }

    def run_task2_model_selection(self, scenario: Scenario, scenario_out_dir: str) -> Dict[str, Any]:
        ensure_dir(scenario_out_dir)
        tinybert_result = self.run_tinybert_pipeline(scenario, os.path.join(scenario_out_dir, "time_llm_baseline_run"))
        gru_result = self.run_gru_pipeline(scenario, "task2_sparse_temperature", os.path.join(scenario_out_dir, "gru_run"))

        choose_tinybert, selection_rule = choose_task2_model(
            gru_metrics=gru_result,
            tinybert_metrics=tinybert_result,
            selection_mode=self.config.task2_model_selection_mode,
        )
        chosen_model = tinybert_result["model_name"] if choose_tinybert else gru_result["model_name"]
        chosen_result = tinybert_result if choose_tinybert else gru_result

        comparison = {
            "time_llm_baseline": {
                "model_name": tinybert_result["model_name"],
                "val_rmse": tinybert_result["val_rmse"],
                "test_rmse": tinybert_result["test_rmse"],
                "val_mae": tinybert_result.get("val_mae"),
                "test_mae": tinybert_result.get("test_mae"),
                "val_eol90_mae_days": tinybert_result.get("val_eol90_mae_days"),
                "test_eol90_mae_days": tinybert_result.get("test_eol90_mae_days"),
                "test_curve_plots": tinybert_result.get("test_curve_plots"),
                "metric_plots": tinybert_result.get("metric_plots"),
                "val_overall_json": tinybert_result.get("val_overall_json"),
                "val_forecast_json": tinybert_result.get("val_forecast_json"),
                "forecast_json": tinybert_result.get("forecast_json"),
                "detail_csv": tinybert_result.get("detail_csv"),
                "model_fp": tinybert_result.get("model_fp"),
            },
            "gru": {
                "model_name": gru_result["model_name"],
                "val_rmse": gru_result["val_rmse"],
                "test_rmse": gru_result["test_rmse"],
                "val_mae": gru_result.get("val_mae"),
                "test_mae": gru_result.get("test_mae"),
                "val_eol90_mae_days": gru_result.get("val_eol90_mae_days"),
                "test_eol90_mae_days": gru_result.get("test_eol90_mae_days"),
                "test_curve_plots": gru_result.get("test_curve_plots"),
                "test_prediction_json": gru_result.get("test_prediction_json"),
                "val_prediction_json": gru_result.get("val_prediction_json"),
                "model_artifacts": gru_result.get("model_artifacts"),
            },
        }

        out = dict(chosen_result)
        out["task_type"] = "task2_sparse_temperature"
        out["selected_model"] = chosen_model
        out["comparison"] = comparison
        out["routing_reason"] = {
            "task": "task2_sparse_temperature",
            "target_temperature": scenario.target_temperature,
            "target_chemistry": scenario.target_chemistry,
            "target_soc": scenario.target_soc,
            **selection_rule,
        }
        for key in ["val_prediction_json", "test_prediction_json", "val_trace_json", "test_trace_json", "overall_json", "forecast_json", "val_overall_json", "val_forecast_json"]:
            if out.get(key) and Path(str(out[key])).exists():
                shutil.copy2(str(out[key]), os.path.join(scenario_out_dir, Path(str(out[key])).name))
        if out.get("test_trace_json"):
            copy_tree_contents(os.path.join(os.path.dirname(str(out["test_trace_json"]))), os.path.join(scenario_out_dir, "test_trace"))
        if out.get("val_trace_json"):
            copy_tree_contents(os.path.join(os.path.dirname(str(out["val_trace_json"]))), os.path.join(scenario_out_dir, "val_trace"))
        if choose_tinybert:
            out["chosen_output_dir"] = os.path.join(scenario_out_dir, "time_llm_baseline_run")
        else:
            out["chosen_output_dir"] = os.path.join(scenario_out_dir, "gru_run")
            copy_tree_contents(os.path.join(scenario_out_dir, "gru_run", "test_curves"), os.path.join(scenario_out_dir, "test_curves"))
            copy_tree_contents(os.path.join(scenario_out_dir, "gru_run", "val_curves"), os.path.join(scenario_out_dir, "val_curves"))
        return out

    def build_scenario_visualizations(
        self,
        scenario_label: str,
        result: Dict[str, Any],
        scenario_out_dir: str,
    ) -> List[str]:
        analysis_dir = ensure_dir(os.path.join(scenario_out_dir, "analysis"))
        df = self._load_df().copy()
        path_list: List[str] = []

        id_fields = ["train_ids", "val_ids", "test_ids", "final_train_ids", "final_test_ids"]
        id_values: List[Any] = []
        for field in id_fields:
            id_values.extend(result.get(field, []) or [])
        id_set = {str(x) for x in id_values}
        if id_set:
            df = df[df["Cell_id"].astype(str).isin(id_set)].copy()

        if len(df) > 0:
            family_plot = plot_family_trajectories(
                df,
                os.path.join(analysis_dir, "dataset_family_overview.png"),
                f"{scenario_label} | dataset overview",
            )
            split_plot = plot_split_trajectories(
                df,
                result.get("train_ids", []) or result.get("final_train_ids", []),
                result.get("val_ids", []),
                result.get("test_ids", []) or result.get("final_test_ids", []),
                os.path.join(analysis_dir, "dataset_split_overview.png"),
                f"{scenario_label} | split trajectories",
            )
            path_list.extend([family_plot, split_plot])
        else:
            family_plot = None
            split_plot = None

        metric_rows: List[Tuple[str, float, float]] = []
        if result.get("val_rmse") is not None and result.get("test_rmse") is not None:
            metric_rows.append((str(result.get("model_name", "selected")), float(result["val_rmse"]), float(result["test_rmse"])))
        comparison = result.get("comparison")
        if isinstance(comparison, dict):
            metric_rows = []
            for model_key, stats in comparison.items():
                if isinstance(stats, dict):
                    val_score = stats.get("val_rmse_mean", stats.get("val_rmse"))
                    test_score = stats.get("test_rmse_mean", stats.get("test_rmse"))
                    if val_score is not None and test_score is not None and np.isfinite(float(val_score)) and np.isfinite(float(test_score)):
                        metric_rows.append((str(stats.get("model_name", model_key)), float(val_score), float(test_score)))

        rmse_plot = plot_model_rmse_comparison(
            metric_rows,
            os.path.join(analysis_dir, "model_rmse_comparison.png"),
            f"{scenario_label} | model comparison",
        )
        if rmse_plot:
            path_list.append(rmse_plot)

        model_sources: List[Tuple[str, Optional[str], str]] = []
        if result.get("test_prediction_json"):
            model_sources.append((str(result.get("model_name", "selected")), str(result["test_prediction_json"]), "prediction_json"))
        if isinstance(comparison, dict):
            for model_key, stats in comparison.items():
                if not isinstance(stats, dict):
                    continue
                if stats.get("test_prediction_json"):
                    model_sources.append((str(stats.get("model_name", model_key)), str(stats["test_prediction_json"]), "prediction_json"))
                elif stats.get("forecast_json"):
                    model_sources.append((str(stats.get("model_name", model_key)), str(stats["forecast_json"]), "forecast_json"))

        seen_names = set()
        selected_parity_plot = None
        selected_hist_plot = None
        selected_model_name = str(result.get("selected_model") or result.get("model_name", "selected"))
        for model_name, source_fp, source_type in model_sources:
            if not source_fp or (model_name, source_fp) in seen_names:
                continue
            seen_names.add((model_name, source_fp))
            if not Path(source_fp).exists():
                continue
            if source_type == "prediction_json":
                metrics_df = build_eol_metrics_from_prediction_json(source_fp, threshold=0.90)
            else:
                metrics_df = build_eol_metrics_from_forecast_json(source_fp, threshold=0.90)
            safe_model = safe_name(model_name.lower())
            parity_fp = plot_eol_parity(
                metrics_df,
                os.path.join(analysis_dir, f"cycle_life_parity_{safe_model}.png"),
                f"{scenario_label} | {model_name} cycle life parity",
            )
            hist_fp = plot_eol_error_hist(
                metrics_df,
                os.path.join(analysis_dir, f"cycle_life_error_hist_{safe_model}.png"),
                f"{scenario_label} | {model_name} cycle life error",
            )
            if parity_fp:
                path_list.append(parity_fp)
            if hist_fp:
                path_list.append(hist_fp)
            if str(model_name) == selected_model_name:
                selected_parity_plot = parity_fp
                selected_hist_plot = hist_fp

        panel_fp = plot_analysis_panel(
            [
                ("Dataset Family Overview", family_plot or ""),
                ("Dataset Split Overview", split_plot or ""),
                ("Cycle-Life Parity", selected_parity_plot or ""),
                ("Cycle-Life Error Histogram", selected_hist_plot or rmse_plot or ""),
            ],
            os.path.join(analysis_dir, "analysis_panel_2x2.png"),
            f"{scenario_label} | analysis panel",
        )
        if panel_fp:
            path_list.append(panel_fp)

        return [path for path in path_list if path and Path(path).exists()]

    def run_scenario(self, scenario: Scenario) -> Dict[str, Any]:
        if getattr(scenario, "infer_from_dataset", False):
            inferred = self.infer_scenario_from_dataset(name=scenario.name)
            if scenario.task_hint is not None:
                inferred.task_hint = scenario.task_hint
            scenario = inferred
        scenario_label = self._scenario_label(scenario)
        task_type, profile = self.identify_task(scenario)
        scenario_out_dir = os.path.join(self.paths.agent_out_dir, safe_name(scenario_label))
        if os.path.exists(scenario_out_dir):
            shutil.rmtree(scenario_out_dir)
        ensure_dir(scenario_out_dir)

        self.task_rows.append(
            {
                "scenario_label": scenario_label,
                "task_type": task_type,
                **profile,
            }
        )

        if task_type == "task2_sparse_temperature":
            result = self.run_task2_model_selection(scenario, scenario_out_dir)
            selected_model = result["selected_model"]
        elif task_type == "task3_holdout_chemistry":
            result = self.run_task3_repeated_selection(scenario, scenario_out_dir)
            selected_model = result["selected_model"]
        else:
            result = self.run_gru_pipeline(scenario, task_type, scenario_out_dir)
            selected_model = "GRU"

        result["scenario_visualizations"] = self.build_scenario_visualizations(
            scenario_label=scenario_label,
            result=result,
            scenario_out_dir=scenario_out_dir,
        )

        self.selection_rows.append(
            {
                "scenario_label": scenario_label,
                "task_type": task_type,
                "selected_model": selected_model,
                "selected_val_rmse": result.get("val_rmse_mean", result.get("val_rmse")),
                "selected_test_rmse": result.get("test_rmse_mean", result.get("test_rmse")),
                "target_chemistry": scenario.target_chemistry,
                "target_temperature": scenario.target_temperature,
                "target_soc": scenario.target_soc,
                "model_comparison": result.get("comparison"),
            }
        )

        return {
            "scenario_label": scenario_label,
            "task_type": task_type,
            "selected_model": selected_model,
            "resolved_scenario": asdict(scenario),
            "profile": profile,
            "result": result,
        }

    def run_batch(self, scenarios: Sequence[Scenario], execute_preprocessing_notebook: bool = False) -> Dict[str, Any]:
        preprocessing = self.run_preprocessing(execute_notebook=execute_preprocessing_notebook)
        results = [self.run_scenario(scenario) for scenario in scenarios]

        viz_dir = ensure_dir(os.path.join(self.paths.agent_out_dir, "visualizations"))
        task_plot = AgentVisualizer.plot_task_distribution(self.task_rows, viz_dir)
        model_plot = AgentVisualizer.plot_model_selection(self.selection_rows, viz_dir)
        summary_csv = AgentVisualizer.save_summary_csv(self.selection_rows, viz_dir)

        summary = {
            "paths": asdict(self.paths),
            "config": asdict(self.config),
            "preprocessing": preprocessing,
            "task_rows": self.task_rows,
            "selection_rows": self.selection_rows,
            "results": results,
            "visualizations": {
                "task_distribution": task_plot,
                "model_selection": model_plot,
                "summary_csv": summary_csv,
            },
        }
        summary_fp = os.path.join(self.paths.agent_out_dir, "battery_aging_agent_summary.json")
        with open(summary_fp, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        summary["summary_fp"] = summary_fp
        return summary


def build_demo_scenarios() -> List[Scenario]:
    return [
        Scenario(
            name="task2_sparse_24c",
            target_chemistry="K2 Energy LFP18650E",
            target_temperature=24,
            target_soc=100,
            task_hint="task2",
        ),
        Scenario(
            name="task1_standard_45c",
            target_chemistry="K2 Energy LFP18650E",
            target_temperature=45,
            target_soc=50,
            task_hint="task1",
        ),
        Scenario(
            name="task3_holdout_chemistry",
            target_chemistry="Panasonic NCR18650B",
            target_temperature=60,
            target_soc=100,
            task_hint="task3",
        ),
    ]


def run_validation_suite(config: AgentConfig, execute_preprocessing_notebook: bool = False) -> Dict[str, Any]:
    base_agent = BatteryAgingPredictionAgent(config=config)
    manifest = build_validation_datasets(base_agent.paths, config.early_pred_threshold)

    suite_results: Dict[str, Any] = {"manifest_fp": manifest["manifest_fp"], "datasets": {}}
    aggregate_rows: List[Dict[str, Any]] = []
    for key in ["task1", "task2", "task3"]:
        dataset_info = manifest[key]
        dataset_root = Path(dataset_info["dataset_root"])
        paths = build_agent_paths_for_dataset(base_agent.paths, dataset_root, key)
        scenario = Scenario(**dataset_info["scenario"])
        dataset_agent = BatteryAgingPredictionAgent(paths=paths, config=config)
        output = dataset_agent.run_batch([scenario], execute_preprocessing_notebook=execute_preprocessing_notebook)
        result = output["results"][0]
        result_payload = result["result"]
        test_viz = result_payload.get("test_curve_plots")
        if not test_viz and result_payload.get("metric_plots"):
            test_viz = result_payload.get("metric_plots")
        aggregate_rows.append(
            {
                "dataset_key": key,
                "dataset_root": dataset_info["dataset_root"],
                "scenario_label": result["scenario_label"],
                "inferred_task_type": result["task_type"],
                "selected_model": result["selected_model"],
                "target_chemistry": result_payload.get("target_chemistry", result.get("profile", {}).get("target_chemistry")),
                "target_temperature": result_payload.get("target_temperature", result.get("profile", {}).get("target_temperature")),
                "target_soc": result_payload.get("target_soc", result.get("profile", {}).get("target_soc")),
                "val_rmse": result_payload.get("val_rmse_mean", result_payload.get("val_rmse")),
                "test_rmse": result_payload.get("test_rmse_mean", result_payload.get("test_rmse")),
                "summary_fp": output["summary_fp"],
                "test_prediction_json": result_payload.get("test_prediction_json") or result_payload.get("forecast_json"),
                "test_trace_json": result_payload.get("test_trace_json"),
                "test_visualization_dir": str(Path(paths.agent_out_dir) / safe_name(result["scenario_label"]) / "test_curves"),
            }
        )
        suite_results["datasets"][key] = {
            "dataset_root": dataset_info["dataset_root"],
            "summary_fp": output["summary_fp"],
            "selection_rows": output["selection_rows"],
            "visualizations": output["visualizations"],
            "scenario_result": result,
        }

    suite_root = Path(base_agent.paths.validation_root)
    aggregate_df = pd.DataFrame(aggregate_rows)
    aggregate_csv = suite_root / "validation_suite_summary.csv"
    aggregate_df.to_csv(aggregate_csv, index=False)
    suite_results["aggregate_summary_csv"] = str(aggregate_csv)
    suite_fp = Path(base_agent.paths.validation_root) / "validation_suite_results.json"
    with open(suite_fp, "w", encoding="utf-8") as fh:
        json.dump(suite_results, fh, ensure_ascii=False, indent=2)
    suite_results["suite_fp"] = str(suite_fp)
    return suite_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Battery aging prediction agent")
    parser.add_argument("--execute-preprocessing", action="store_true", help="Run the preprocessing notebook before routing.")
    parser.add_argument("--scenario-json", type=str, default=None, help="Path to a JSON file containing a list of scenarios.")
    parser.add_argument("--auto-infer-scenario", action="store_true", help="Infer a single scenario directly from the preprocessed dataset.")
    parser.add_argument("--smoke-test", action="store_true", help="Use shorter epochs for a quick validation run.")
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
    parser.add_argument("--skip-tinybert-benchmark", action="store_true")
    parser.add_argument("--run-validation-suite", action="store_true", help="Copy raw files and build task1/task2/task3 validation datasets before running.")
    return parser.parse_args()


def load_scenarios_from_json(path: str) -> List[Scenario]:
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return [Scenario(**item) for item in payload]


def build_config_from_args(args: argparse.Namespace) -> AgentConfig:
    config = AgentConfig()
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
    if args.skip_tinybert_benchmark:
        config.tinybert_run_benchmark = False
    return config


if __name__ == "__main__":
    arguments = parse_args()
    config = build_config_from_args(arguments)
    if arguments.run_validation_suite:
        suite_output = run_validation_suite(config=config, execute_preprocessing_notebook=arguments.execute_preprocessing)
        print(json.dumps(suite_output, indent=2, ensure_ascii=False))
    else:
        agent = BatteryAgingPredictionAgent(config=config)
        if arguments.scenario_json:
            scenarios = load_scenarios_from_json(arguments.scenario_json)
        elif arguments.auto_infer_scenario:
            scenarios = [Scenario(name="auto_inferred_dataset", infer_from_dataset=True)]
        else:
            scenarios = build_demo_scenarios()
        output = agent.run_batch(
            scenarios=scenarios,
            execute_preprocessing_notebook=arguments.execute_preprocessing,
        )
        print(
            json.dumps(
                {
                    "summary_fp": output["summary_fp"],
                    "task_distribution": output["visualizations"]["task_distribution"],
                    "model_selection": output["visualizations"]["model_selection"],
                    "summary_csv": output["visualizations"]["summary_csv"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
