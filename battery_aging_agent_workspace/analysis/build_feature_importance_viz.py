#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = WORKSPACE_ROOT / "product" / "output"

plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    }
)

FEATURE_LABELS = {
    "temperature_c": r"$T$",
    "soc_pct": r"$\mathrm{SOC}$",
    "is_k2e": r"$\mathbb{1}_{\mathrm{K2E}}$",
    "is_k2p": r"$\mathbb{1}_{\mathrm{K2P}}$",
    "is_panb": r"$\mathbb{1}_{\mathrm{PanB}}$",
    "is_lco": r"$\mathbb{1}_{\mathrm{LCO}}$",
    "is_lfp": r"$\mathbb{1}_{\mathrm{LFP}}$",
    "is_nca": r"$\mathbb{1}_{\mathrm{NCA}}$",
    "is_nmc": r"$\mathbb{1}_{\mathrm{NMC}}$",
    "known_duration_days": r"$t_{\mathrm{known}}$",
    "known_num_points": r"$N_{\mathrm{known}}$",
    "known_end_soh": r"$q_{\mathrm{end}}$",
    "known_drop_abs": r"$\Delta q_{\mathrm{known}}$",
    "known_drop_per_day": r"$\Delta q_{\mathrm{known}}/t_{\mathrm{known}}$",
    "mean_time_step_days": r"$\bar{\Delta t}$",
    "overall_slope": r"$s_{\mathrm{all}}$",
    "early_window_slope": r"$s_{\mathrm{early}}$",
    "middle_window_slope": r"$s_{\mathrm{mid}}$",
    "recent_window_slope": r"$s_{\mathrm{late}}$",
    "recent_minus_early_slope": r"$s_{\mathrm{late}}-s_{\mathrm{early}}$",
    "mean_local_slope": r"$\bar{s}$",
    "slope_std": r"$\sigma_s$",
    "curvature_mean_abs": r"$\overline{|\kappa|}$",
    "curvature_mean_signed": r"$\bar{\kappa}$",
    "max_single_step_drop": r"$\max(-\Delta q)$",
    "known_soh_std": r"$\sigma_q$",
}


@dataclass
class CellFeatureRow:
    task: str
    cell_id: str
    cell_type: str
    cell_chemistry: str
    temperature: float
    soc: float
    pred_start_day: float
    pred_start_soh: float
    pred_eol90_day: Optional[float]
    true_eol90_day: Optional[float]
    pred_eol90_remaining_days: Optional[float]
    true_eol90_remaining_days: Optional[float]
    rmse_pred_segment: Optional[float]
    values: Dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build standalone feature-importance visualizations from existing task outputs.")
    parser.add_argument(
        "--task-family",
        choices=["task1", "task2", "task2_multichem", "task3_holdout"],
        default="task2",
        help="Which stable result family to analyze.",
    )
    parser.add_argument(
        "--target",
        choices=[
            "pred_eol90_remaining_days",
            "pred_eol90_day",
            "true_eol90_remaining_days",
            "true_eol90_day",
            "rmse_pred_segment",
        ],
        default="pred_eol90_remaining_days",
        help="Target used by the surrogate explanation model.",
    )
    parser.add_argument(
        "--feature-set",
        choices=["full", "compact", "compact_v2", "compact_v2_notime"],
        default="compact_v2",
        help="Feature set used by the surrogate explainer.",
    )
    parser.add_argument("--top-k", type=int, default=15, help="Number of features to show in beeswarm and heatmap.")
    return parser.parse_args()


def task_names(task_family: str) -> List[str]:
    if task_family == "task1":
        return [
            "task1_24_soc50",
            "task1_24_soc100",
            "task1_45_soc50",
            "task1_45_soc100",
            "task1_60_soc50",
            "task1_60_soc100",
        ]
    if task_family in ("task2", "task2_multichem"):
        out = []
        for temp in [24, 45, 60]:
            for chem in ["k2e", "k2p", "panb"]:
                for soc in [50, 100]:
                    out.append(f"task2_sparse{temp}_{chem}_soc{soc}")
        return out
    if task_family == "task3_holdout":
        return [
            "task3_sparse_lco_soc50",
            "task3_sparse_lco_soc100",
            "task3_sparse_lfp_soc50",
            "task3_sparse_lfp_soc100",
            "task3_sparse_nca_soc50",
            "task3_sparse_nca_soc100",
            "task3_sparse_nmc_soc100",
        ]
    raise ValueError(f"Unsupported task family: {task_family}")


def load_ndjson(path: Path) -> pd.DataFrame:
    return pd.read_json(path, lines=True)


def display_feature_name(name: str) -> str:
    return FEATURE_LABELS.get(name, name)


def display_task_name(task: str) -> str:
    if task.startswith("task1_"):
        parts = task.split("_")
        temp = parts[1]
        soc = parts[2].replace("soc", "")
        return f"({temp}, {soc})"
    if task.startswith("task2_sparse"):
        parts = task.split("_")
        temp = parts[1].replace("sparse", "")
        chem = parts[2].upper()
        soc = parts[3].replace("soc", "")
        return f"({temp}, {chem}, {soc})"
    if task.startswith("task3_sparse"):
        parts = task.split("_")
        chem = parts[2].upper()
        soc = parts[3].replace("soc", "")
        return f"({chem}, {soc})"
    return task


def display_family_name(task_family: str) -> str:
    if task_family == "task1":
        return "task1"
    if task_family in ("task2", "task2_multichem"):
        return "task2"
    if task_family == "task3_holdout":
        return "task3_holdout"
    return task_family


def target_label(target: str) -> str:
    mapping = {
        "pred_eol90_remaining_days": "pred EOL90 remaining days",
        "pred_eol90_day": "pred EOL90 day",
        "true_eol90_remaining_days": "true EOL90 remaining days",
        "true_eol90_day": "true EOL90 day",
        "rmse_pred_segment": "prediction-segment RMSE",
    }
    return mapping.get(target, target)


def impact_xlabel(target: str) -> str:
    if target == "rmse_pred_segment":
        return "Impact on RMSE prediction"
    if "remaining_days" in target or target.endswith("_day"):
        return "Impact on EOL90 prediction (days)"
    return f"Impact on {target_label(target)}"


def find_test_prediction_json(task: str) -> Path:
    scenario_dir = OUTPUT_ROOT / task / "selected_results" / task
    candidates = sorted(scenario_dir.glob("df_cal_agent_test_predicted_lstm_*.json"))
    if not candidates:
        raise FileNotFoundError(f"No GRU test prediction json found for {task} in {scenario_dir}")
    return candidates[-1]


def first_crossing_day(time_arr: Sequence[float], value_arr: Sequence[float], threshold: float = 0.90) -> Optional[float]:
    t = np.asarray(time_arr, dtype=float)
    q = np.asarray(value_arr, dtype=float)
    if len(t) < 2:
        return None
    for i in range(1, len(q)):
        prev_q = q[i - 1]
        curr_q = q[i]
        if np.isnan(prev_q) or np.isnan(curr_q):
            continue
        if prev_q >= threshold and curr_q <= threshold:
            prev_t = t[i - 1]
            curr_t = t[i]
            if np.isclose(curr_q, prev_q):
                return float(curr_t)
            ratio = (threshold - prev_q) / (curr_q - prev_q)
            return float(prev_t + ratio * (curr_t - prev_t))
    return None


def contiguous_known_prefix(group: pd.DataFrame, tol: float = 1e-10) -> pd.DataFrame:
    diff = np.abs(group["q_dis_rel_pred"].to_numpy(dtype=float) - group["q_dis_rel"].to_numpy(dtype=float))
    known_mask = diff <= tol
    last_known = -1
    for idx, flag in enumerate(known_mask):
        if flag:
            last_known = idx
        else:
            break
    if last_known < 0:
        return group.iloc[:1].copy()
    return group.iloc[: last_known + 1].copy()


def contiguous_known_prefix_end_index(group: pd.DataFrame, tol: float = 1e-10) -> int:
    diff = np.abs(group["q_dis_rel_pred"].to_numpy(dtype=float) - group["q_dis_rel"].to_numpy(dtype=float))
    known_mask = diff <= tol
    last_known = -1
    for idx, flag in enumerate(known_mask):
        if flag:
            last_known = idx
        else:
            break
    return max(last_known, 0)


def safe_slope(time_arr: np.ndarray, value_arr: np.ndarray) -> float:
    if len(time_arr) < 2:
        return 0.0
    dt = float(time_arr[-1] - time_arr[0])
    if np.isclose(dt, 0.0):
        return 0.0
    return float((value_arr[-1] - value_arr[0]) / dt)


def slice_slope(df: pd.DataFrame, frac_start: float, frac_end: float) -> float:
    n = len(df)
    if n < 2:
        return 0.0
    start = int(np.floor(frac_start * (n - 1)))
    end = int(np.ceil(frac_end * (n - 1))) + 1
    part = df.iloc[start:end]
    return safe_slope(
        part["Calendar_DateTime(days)"].to_numpy(dtype=float),
        part["q_dis_rel"].to_numpy(dtype=float),
    )


def build_feature_row(task: str, group: pd.DataFrame) -> Optional[CellFeatureRow]:
    group = group.sort_values("Calendar_DateTime(days)").reset_index(drop=True)
    known = contiguous_known_prefix(group)
    known_end_idx = contiguous_known_prefix_end_index(group)
    if len(known) < 4:
        return None

    t = known["Calendar_DateTime(days)"].to_numpy(dtype=float)
    q = known["q_dis_rel"].to_numpy(dtype=float)
    dt = np.diff(t)
    dq = np.diff(q)
    valid_dt = dt[np.abs(dt) > 1e-12]
    local_slopes = np.divide(dq, dt, out=np.zeros_like(dq), where=np.abs(dt) > 1e-12)
    curvature = np.diff(local_slopes) if len(local_slopes) >= 2 else np.array([0.0])

    pred_eol90 = first_crossing_day(
        group["Calendar_DateTime(days)_pred"].to_numpy(dtype=float),
        group["q_dis_rel_pred"].to_numpy(dtype=float),
        threshold=0.90,
    )
    true_eol90 = first_crossing_day(
        group["Calendar_DateTime(days)"].to_numpy(dtype=float),
        group["q_dis_rel"].to_numpy(dtype=float),
        threshold=0.90,
    )

    pred_start_day = float(t[-1])
    pred_start_soh = float(q[-1])
    pred_remaining = None if pred_eol90 is None else float(pred_eol90 - pred_start_day)
    true_remaining = None if true_eol90 is None else float(true_eol90 - pred_start_day)

    future = group.iloc[known_end_idx + 1 :].copy()
    if len(future) > 0:
        pred_q = future["q_dis_rel_pred"].to_numpy(dtype=float)
        true_q = future["q_dis_rel"].to_numpy(dtype=float)
        valid = np.isfinite(pred_q) & np.isfinite(true_q)
        rmse_pred_segment = float(np.sqrt(np.mean((pred_q[valid] - true_q[valid]) ** 2))) if np.any(valid) else None
    else:
        rmse_pred_segment = None

    cell_type = str(group["Cell_type"].iloc[0])
    features = {
        "temperature_c": float(group["Temperature"].iloc[0]),
        "soc_pct": float(group["SOC"].iloc[0]),
        "is_k2e": 1.0 if cell_type == "K2 Energy LFP18650E" else 0.0,
        "is_k2p": 1.0 if cell_type == "K2 Energy LFP18650P" else 0.0,
        "is_panb": 1.0 if cell_type == "Panasonic NCR18650B" else 0.0,
        "is_lco": 1.0 if str(group["Cell_chemistry"].iloc[0]).upper() == "LCO" else 0.0,
        "is_lfp": 1.0 if str(group["Cell_chemistry"].iloc[0]).upper() == "LFP" else 0.0,
        "is_nca": 1.0 if str(group["Cell_chemistry"].iloc[0]).upper() == "NCA" else 0.0,
        "is_nmc": 1.0 if str(group["Cell_chemistry"].iloc[0]).upper() == "NMC" else 0.0,
        "known_duration_days": float(t[-1] - t[0]),
        "known_num_points": float(len(known)),
        "known_end_soh": pred_start_soh,
        "known_drop_abs": float(q[0] - q[-1]),
        "known_drop_per_day": float((q[0] - q[-1]) / max(t[-1] - t[0], 1e-12)),
        "mean_time_step_days": float(valid_dt.mean()) if len(valid_dt) else 0.0,
        "overall_slope": safe_slope(t, q),
        "early_window_slope": slice_slope(known, 0.0, 0.33),
        "middle_window_slope": slice_slope(known, 0.33, 0.66),
        "recent_window_slope": slice_slope(known, 0.66, 1.0),
        "recent_minus_early_slope": slice_slope(known, 0.66, 1.0) - slice_slope(known, 0.0, 0.33),
        "mean_local_slope": float(local_slopes.mean()) if len(local_slopes) else 0.0,
        "slope_std": float(local_slopes.std()) if len(local_slopes) else 0.0,
        "curvature_mean_abs": float(np.mean(np.abs(curvature))) if len(curvature) else 0.0,
        "curvature_mean_signed": float(np.mean(curvature)) if len(curvature) else 0.0,
        "max_single_step_drop": float(np.max(-dq)) if len(dq) else 0.0,
        "known_soh_std": float(np.std(q)),
    }

    return CellFeatureRow(
        task=task,
        cell_id=str(group["Cell_id"].iloc[0]),
        cell_type=cell_type,
        cell_chemistry=str(group["Cell_chemistry"].iloc[0]),
        temperature=float(group["Temperature"].iloc[0]),
        soc=float(group["SOC"].iloc[0]),
        pred_start_day=pred_start_day,
        pred_start_soh=pred_start_soh,
        pred_eol90_day=pred_eol90,
        true_eol90_day=true_eol90,
        pred_eol90_remaining_days=pred_remaining,
        true_eol90_remaining_days=true_remaining,
        rmse_pred_segment=rmse_pred_segment,
        values=features,
    )


def build_dataset(task_family: str) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for task in task_names(task_family):
        prediction_fp = find_test_prediction_json(task)
        df = load_ndjson(prediction_fp)
        for _, group in df.groupby("Cell_id"):
            feature_row = build_feature_row(task, group)
            if feature_row is None:
                continue
            row = {
                "task": feature_row.task,
                "cell_id": feature_row.cell_id,
                "cell_type": feature_row.cell_type,
                "cell_chemistry": feature_row.cell_chemistry,
                "temperature": feature_row.temperature,
                "soc": feature_row.soc,
                "pred_start_day": feature_row.pred_start_day,
                "pred_start_soh": feature_row.pred_start_soh,
                "pred_eol90_day": feature_row.pred_eol90_day,
                "true_eol90_day": feature_row.true_eol90_day,
                "pred_eol90_remaining_days": feature_row.pred_eol90_remaining_days,
                "true_eol90_remaining_days": feature_row.true_eol90_remaining_days,
                "rmse_pred_segment": feature_row.rmse_pred_segment,
            }
            row.update(feature_row.values)
            rows.append(row)
    return pd.DataFrame(rows)


def get_feature_cols(task_family: str, feature_set: str) -> List[str]:
    base_common = [
        "temperature_c",
        "soc_pct",
        "known_duration_days",
        "known_end_soh",
        "known_drop_per_day",
        "mean_time_step_days",
        "early_window_slope",
        "recent_window_slope",
        "recent_minus_early_slope",
        "slope_std",
        "curvature_mean_abs",
        "max_single_step_drop",
    ]
    full_extra = [
        "known_num_points",
        "known_drop_abs",
        "overall_slope",
        "middle_window_slope",
        "mean_local_slope",
        "curvature_mean_signed",
        "known_soh_std",
    ]
    if task_family == "task1":
        family_indicators: List[str] = []
    elif task_family in ("task2", "task2_multichem"):
        family_indicators = ["is_k2e", "is_k2p", "is_panb"]
    elif task_family == "task3_holdout":
        family_indicators = ["is_lco", "is_lfp", "is_nca", "is_nmc"]
    else:
        family_indicators = []

    if feature_set == "compact":
        return base_common + family_indicators
    if feature_set == "compact_v2":
        return [
            "temperature_c",
            "soc_pct",
            "known_duration_days",
            "known_end_soh",
            "known_drop_per_day",
            "mean_time_step_days",
            "recent_window_slope",
            "recent_minus_early_slope",
            "slope_std",
            "curvature_mean_abs",
            "max_single_step_drop",
            *family_indicators,
        ]
    if feature_set == "compact_v2_notime":
        return [
            "temperature_c",
            "soc_pct",
            "known_end_soh",
            "known_drop_per_day",
            "recent_window_slope",
            "recent_minus_early_slope",
            "slope_std",
            "curvature_mean_abs",
            "max_single_step_drop",
            *family_indicators,
        ]
    return [
        "temperature_c",
        "soc_pct",
        "is_k2e",
        "is_k2p",
        "is_panb",
        "is_lco",
        "is_lfp",
        "is_nca",
        "is_nmc",
        "known_duration_days",
        "known_num_points",
        "known_end_soh",
        "known_drop_abs",
        "known_drop_per_day",
        "mean_time_step_days",
        "overall_slope",
        "early_window_slope",
        "middle_window_slope",
        "recent_window_slope",
        "recent_minus_early_slope",
        "mean_local_slope",
        "slope_std",
        "curvature_mean_abs",
        "curvature_mean_signed",
        "max_single_step_drop",
        "known_soh_std",
    ]


def prepare_xy(df: pd.DataFrame, target_col: str, task_family: str, feature_set: str) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    usable = df.dropna(subset=[target_col]).copy()
    feature_cols = get_feature_cols(task_family, feature_set)
    X = usable[feature_cols].copy()
    y = usable[target_col].astype(float).copy()
    return usable, y, feature_cols


def fit_global_ridge(X: pd.DataFrame, y: pd.Series) -> Tuple[Pipeline, np.ndarray, np.ndarray]:
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=1.0)),
        ]
    )
    model.fit(X, y)
    scaler: StandardScaler = model.named_steps["scaler"]
    ridge: Ridge = model.named_steps["ridge"]
    X_scaled = scaler.transform(X)
    contributions = X_scaled * ridge.coef_.reshape(1, -1)
    return model, X_scaled, contributions


def draw_beeswarm(
    ax: plt.Axes,
    df: pd.DataFrame,
    feature_cols: List[str],
    contributions: np.ndarray,
    top_k: int,
    title: str,
    target: str,
) -> Tuple[List[str], Optional[plt.Collection]]:
    mean_abs = np.mean(np.abs(contributions), axis=0)
    order = np.argsort(mean_abs)[::-1][:top_k]
    chosen_features = [feature_cols[i] for i in order]
    chosen_contrib = contributions[:, order]

    rng = np.random.default_rng(42)
    cmap = plt.get_cmap("RdBu")
    last_scatter = None
    for row_idx, feat in enumerate(chosen_features):
        vals = df[feat].to_numpy(dtype=float)
        low, high = np.nanpercentile(vals, [5, 95])
        if np.isclose(high, low):
            norm_vals = np.full_like(vals, 0.5, dtype=float)
        else:
            norm_vals = np.clip((vals - low) / (high - low), 0.0, 1.0)
        jitter = rng.normal(loc=0.0, scale=0.11, size=len(vals))
        y_pos = np.full(len(vals), len(chosen_features) - 1 - row_idx, dtype=float) + jitter
        last_scatter = ax.scatter(
            chosen_contrib[:, row_idx],
            y_pos,
            c=norm_vals,
            cmap=cmap,
            s=12,
            alpha=0.9,
            linewidths=0,
        )

    ax.axvline(0.0, color="#999999", linestyle="--", linewidth=1.0)
    ax.set_yticks(range(len(chosen_features)))
    ax.set_yticklabels([display_feature_name(x) for x in reversed(chosen_features)])
    ax.set_xlabel(impact_xlabel(target))
    ax.set_title(title)
    ax.grid(axis="y", linestyle=":", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return chosen_features, last_scatter


def plot_beeswarm(
    df: pd.DataFrame,
    feature_cols: List[str],
    contributions: np.ndarray,
    top_k: int,
    out_fp: Path,
    title: str,
    target: str,
) -> List[str]:
    fig_h = max(7.0, 0.42 * top_k + 1.5)
    fig, ax = plt.subplots(figsize=(10.5, fig_h))
    chosen_features, last_scatter = draw_beeswarm(ax, df, feature_cols, contributions, top_k, title, target)
    if last_scatter is not None:
        cbar = fig.colorbar(last_scatter, ax=ax, pad=0.02)
        cbar.set_label("Feature value")
        cbar.set_ticks([0.0, 1.0])
        cbar.set_ticklabels(["Low", "High"])
    fig.tight_layout()
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fp, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return chosen_features


def group_importance_matrix(df: pd.DataFrame, target_col: str, feature_cols: List[str], chosen_features: List[str]) -> Tuple[List[str], np.ndarray]:
    group_names: List[str] = []
    rows: List[np.ndarray] = []
    for task, group in sorted(df.groupby("task"), key=lambda item: item[0]):
        grp = group.dropna(subset=[target_col]).copy()
        if len(grp) < 4:
            continue
        X = grp[feature_cols]
        y = grp[target_col].astype(float)
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=1.0)),
            ]
        )
        model.fit(X, y)
        ridge: Ridge = model.named_steps["ridge"]
        scaler: StandardScaler = model.named_steps["scaler"]
        std = np.where(np.isclose(scaler.scale_, 0.0), 1.0, scaler.scale_)
        standardized_strength = np.abs(ridge.coef_)
        strength_map = {feature_cols[i]: standardized_strength[i] for i in range(len(feature_cols))}
        vector = np.array([strength_map.get(name, 0.0) for name in chosen_features], dtype=float)
        if vector.sum() > 0:
            vector = vector / vector.sum()
        rows.append(vector)
        group_names.append(task)
    return group_names, np.vstack(rows) if rows else np.zeros((0, len(chosen_features)))


def draw_heatmap(ax: plt.Axes, group_names: List[str], chosen_features: List[str], matrix: np.ndarray, title: str):
    im = ax.imshow(matrix.T, aspect="auto", cmap="Blues")
    ax.set_xticks(range(len(group_names)))
    ax.set_xticklabels([display_task_name(x) for x in group_names], rotation=45, ha="right")
    ax.set_yticks(range(len(chosen_features)))
    ax.set_yticklabels([display_feature_name(x) for x in chosen_features])
    ax.set_title(title)
    for x in np.arange(-0.5, len(group_names), 1):
        ax.axvline(x + 0.5, color="white", linewidth=0.8, alpha=0.8)
    for y in np.arange(-0.5, len(chosen_features), 1):
        ax.axhline(y + 0.5, color="white", linewidth=0.8, alpha=0.8)
    return im


def plot_heatmap(group_names: List[str], chosen_features: List[str], matrix: np.ndarray, out_fp: Path, title: str) -> None:
    fig_w = max(9.0, 0.55 * len(group_names) + 3.0)
    fig_h = max(7.0, 0.34 * len(chosen_features) + 1.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = draw_heatmap(ax, group_names, chosen_features, matrix, title)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Normalized feature importance")
    fig.tight_layout()
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fp, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_paper_panel(
    df: pd.DataFrame,
    feature_cols: List[str],
    contributions: np.ndarray,
    top_k: int,
    group_names: List[str],
    matrix: np.ndarray,
    chosen_features: List[str],
    out_fp: Path,
    task_family: str,
    target: str,
    r2: float,
) -> None:
    fig = plt.figure(figsize=(16.2, max(7.8, 0.38 * len(chosen_features) + 2.4)))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.28)
    ax_left = fig.add_subplot(gs[0, 0])
    ax_right = fig.add_subplot(gs[0, 1])

    _, scatter = draw_beeswarm(
        ax_left,
        df,
        feature_cols,
        contributions,
        top_k,
        title=f"{display_family_name(task_family)} | surrogate feature-impact map",
        target=target,
    )
    im = draw_heatmap(
        ax_right,
        group_names,
        chosen_features,
        matrix,
        title=f"{display_family_name(task_family)} | condition-wise importance map",
    )

    ax_left.text(-0.10, 1.02, "(c)", transform=ax_left.transAxes, fontsize=15, fontweight="bold")
    ax_right.text(-0.10, 1.02, "(d)", transform=ax_right.transAxes, fontsize=15, fontweight="bold")
    ax_left.text(
        0.98,
        0.02,
        f"$R^2$ = {r2:.3f}\nTarget: {target_label(target)}",
        transform=ax_left.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC", alpha=0.9),
    )

    if scatter is not None:
        cbar_left = fig.colorbar(scatter, ax=ax_left, fraction=0.046, pad=0.03)
        cbar_left.set_label("Feature value")
        cbar_left.set_ticks([0.0, 1.0])
        cbar_left.set_ticklabels(["Low", "High"])
    cbar_right = fig.colorbar(im, ax=ax_right, fraction=0.046, pad=0.03)
    cbar_right.set_label("Feature importance")

    fig.tight_layout()
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fp, dpi=260, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    family_label = display_family_name(args.task_family)
    suffix = "" if args.feature_set == "full" else f"_{args.feature_set}"
    out_dir = OUTPUT_ROOT / f"feature_importance_{family_label}_{args.target}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = build_dataset(args.task_family)
    usable, y, feature_cols = prepare_xy(df, args.target, args.task_family, args.feature_set)
    if len(usable) < 8:
        raise RuntimeError(f"Not enough usable rows for {family_label} and target {args.target}: {len(usable)}")

    model, _, contributions = fit_global_ridge(usable[feature_cols], y)
    preds = model.predict(usable[feature_cols])
    r2 = float(r2_score(y, preds))

    beeswarm_fp = out_dir / "feature_beeswarm.png"
    heatmap_fp = out_dir / "feature_importance_heatmap.png"
    panel_fp = out_dir / "feature_importance_panel_cd.png"
    chosen_features = plot_beeswarm(
        usable,
        feature_cols,
        contributions,
        args.top_k,
        beeswarm_fp,
        title=f"{family_label} | GRU surrogate beeswarm",
        target=args.target,
    )
    group_names, matrix = group_importance_matrix(usable, args.target, feature_cols, chosen_features)
    plot_heatmap(
        group_names,
        chosen_features,
        matrix,
        heatmap_fp,
        title=f"{family_label} | condition-wise importance heatmap",
    )
    plot_paper_panel(
        usable,
        feature_cols,
        contributions,
        args.top_k,
        group_names,
        matrix,
        chosen_features,
        panel_fp,
        family_label,
        args.target,
        r2,
    )

    dataset_fp = out_dir / "feature_dataset.csv"
    usable.to_csv(dataset_fp, index=False)

    summary = {
        "task_family": family_label,
        "target": args.target,
        "feature_set": args.feature_set,
        "n_rows": int(len(usable)),
        "n_tasks": int(usable["task"].nunique()),
        "top_features": chosen_features,
        "surrogate_r2": r2,
        "output_dir": str(out_dir),
        "dataset_csv": str(dataset_fp),
        "beeswarm_png": str(beeswarm_fp),
        "heatmap_png": str(heatmap_fp),
        "panel_png": str(panel_fp),
    }
    summary_fp = out_dir / "summary.json"
    summary_fp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
