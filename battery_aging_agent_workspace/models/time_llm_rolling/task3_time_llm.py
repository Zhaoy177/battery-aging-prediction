from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


TIME_COL = "Calendar_DateTime(days)"
TARGET_COL = "q_dis_rel"
CELL_COL = "Cell_id"


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RollingDataset(Dataset):
    def __init__(self, sequences: Sequence[Dict[str, np.ndarray]], context_len: int):
        self.items: List[Tuple[np.ndarray, np.ndarray]] = []
        for seq in sequences:
            t = seq["time_norm"]
            q = seq["q"]
            if len(q) <= context_len:
                continue
            for end_idx in range(context_len, len(q)):
                q_hist = q[end_idx - context_len:end_idx]
                t_hist = t[end_idx - context_len:end_idx]
                dt_hist = np.diff(np.concatenate(([t_hist[0]], t_hist)))
                feat = np.stack([q_hist, dt_hist, t_hist], axis=1).astype(np.float32)
                y = np.array([q[end_idx]], dtype=np.float32)
                self.items.append((feat, y))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


class TimeLLMRollingRegressor(nn.Module):
    def __init__(self, input_dim: int = 3, hidden_dim: int = 64, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 2,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.encoder(h)
        return self.head(h[:, -1, :])


class RollingConfig:
    def __init__(
        self,
        context_len: int = 12,
        epochs: int = 80,
        batch_size: int = 32,
        learning_rate: float = 2e-3,
        hidden_dim: int = 64,
        num_layers: int = 2,
        nhead: int = 4,
        known_soh_start: float = 0.98,
        early_stopping_patience: int = 8,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.context_len = context_len
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.nhead = nhead
        self.known_soh_start = known_soh_start
        self.early_stopping_patience = early_stopping_patience
        self.device = device


def load_sequences(df: pd.DataFrame, cell_ids: Sequence[Any]) -> List[Dict[str, np.ndarray]]:
    out: List[Dict[str, np.ndarray]] = []
    for cell_id in cell_ids:
        g = df[df[CELL_COL] == cell_id].sort_values(TIME_COL).copy()
        if len(g) < 4:
            continue
        t = g[TIME_COL].astype(float).values
        q = g[TARGET_COL].astype(float).values
        t_norm = t / max(float(t[-1]), 1.0)
        out.append(
            {
                "cell_id": cell_id,
                "time": t.astype(np.float32),
                "time_norm": t_norm.astype(np.float32),
                "q": q.astype(np.float32),
                "cell_type": str(g["Cell_type"].iloc[0]) if "Cell_type" in g.columns else "",
                "temperature": float(g["Temperature"].iloc[0]) if "Temperature" in g.columns else math.nan,
                "soc": float(g["SOC"].iloc[0]) if "SOC" in g.columns else math.nan,
            }
        )
    return out


def train_model(train_sequences: Sequence[Dict[str, np.ndarray]], val_sequences: Sequence[Dict[str, np.ndarray]], cfg: RollingConfig, seed: int) -> Tuple[TimeLLMRollingRegressor, Dict[str, List[float]]]:
    set_all_seeds(seed)
    train_ds = RollingDataset(train_sequences, cfg.context_len)
    val_ds = RollingDataset(val_sequences, cfg.context_len)
    if len(train_ds) == 0:
        raise ValueError("Time-LLM rolling train dataset is empty.")

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False) if len(val_ds) > 0 else None

    model = TimeLLMRollingRegressor(hidden_dim=cfg.hidden_dim, num_layers=cfg.num_layers, nhead=cfg.nhead).to(cfg.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    loss_fn = nn.MSELoss()

    best_state = None
    best_val = float("inf")
    history = {"train_loss": [], "val_loss": []}
    stale_epochs = 0

    for epoch_idx in range(cfg.epochs):
        model.train()
        losses = []
        for x, y in train_loader:
            x = x.to(cfg.device)
            y = y.to(cfg.device)
            pred = model(x)
            loss = loss_fn(pred, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        train_loss = float(np.mean(losses)) if losses else float("inf")
        history["train_loss"].append(train_loss)

        val_loss = train_loss
        if val_loader is not None:
            model.eval()
            vals = []
            with torch.no_grad():
                for x, y in val_loader:
                    x = x.to(cfg.device)
                    y = y.to(cfg.device)
                    pred = model(x)
                    vals.append(float(loss_fn(pred, y).item()))
            val_loss = float(np.mean(vals)) if vals else train_loss
        history["val_loss"].append(val_loss)
        print(
            f"[Task3-TimeLLM] epoch {epoch_idx + 1}/{cfg.epochs} "
            f"train_loss={train_loss:.6f} val_loss={val_loss:.6f}",
            flush=True,
        )

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= cfg.early_stopping_patience:
                print(
                    f"[Task3-TimeLLM] early stopping at epoch {epoch_idx + 1} "
                    f"(best_val={best_val:.6f})",
                    flush=True,
                )
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def rollout_one_cell(model: TimeLLMRollingRegressor, seq: Dict[str, np.ndarray], cfg: RollingConfig) -> pd.DataFrame:
    q_true = seq["q"].copy()
    time = seq["time"].copy()
    time_norm = seq["time_norm"].copy()
    n = len(q_true)
    c = min(cfg.context_len, n - 1)
    threshold_hits = np.where(q_true <= cfg.known_soh_start)[0]
    start_idx = int(threshold_hits[0]) if len(threshold_hits) else c - 1
    start_idx = max(start_idx, c - 1)

    q_pred = np.full(n, np.nan, dtype=np.float32)
    q_pred[:start_idx + 1] = q_true[:start_idx + 1]
    hist = q_true[start_idx - c + 1:start_idx + 1].copy()

    model.eval()
    with torch.no_grad():
        for idx in range(start_idx + 1, n):
            t_hist = time_norm[idx - c:idx]
            dt_hist = np.diff(np.concatenate(([t_hist[0]], t_hist)))
            feat = np.stack([hist[-c:], dt_hist, t_hist], axis=1).astype(np.float32)
            x = torch.from_numpy(feat).unsqueeze(0).to(cfg.device)
            pred = float(model(x).squeeze().cpu().item())
            pred = min(pred, float(hist[-1]))
            pred = max(pred, 0.85)
            q_pred[idx] = pred
            hist = np.concatenate([hist, np.array([pred], dtype=np.float32)])

    return pd.DataFrame(
        {
            CELL_COL: seq["cell_id"],
            "Cell_type": seq["cell_type"],
            "Temperature": seq["temperature"],
            "SOC": seq["soc"],
            TIME_COL: time,
            TARGET_COL: q_true,
            "q_dis_rel_pred": q_pred,
            "Calendar_DateTime(days)_pred": time,
            "prediction_start_idx": np.full(n, start_idx, dtype=np.int32),
        }
    )


def eval_sequences(model: TimeLLMRollingRegressor, sequences: Sequence[Dict[str, np.ndarray]], cfg: RollingConfig) -> Tuple[pd.DataFrame, Dict[str, float]]:
    frames = [rollout_one_cell(model, seq, cfg) for seq in sequences]
    pred_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    valid = pred_df["q_dis_rel_pred"].notna() if len(pred_df) else pd.Series(dtype=bool)
    rmse = float(np.sqrt(np.mean((pred_df.loc[valid, TARGET_COL] - pred_df.loc[valid, "q_dis_rel_pred"]) ** 2))) if valid.any() else float("inf")
    metrics = {
        "rmse": rmse,
        "coverage": float(valid.mean()) if len(pred_df) else 0.0,
        "n_cells": int(pred_df[CELL_COL].nunique()) if len(pred_df) else 0,
    }
    return pred_df, metrics


def save_prediction_json(df: pd.DataFrame, out_path: str) -> str:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_json(out_path, orient="records", lines=True)
    return out_path


def save_curve_plots(df: pd.DataFrame, out_dir: str, max_cells: int | None = None) -> List[str]:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    paths: List[str] = []
    for idx, (cell_id, g) in enumerate(df.groupby(CELL_COL)):
        if max_cells is not None and idx >= max_cells:
            break
        g = g.sort_values(TIME_COL)
        start_idx = int(g["prediction_start_idx"].iloc[0]) if "prediction_start_idx" in g.columns else 0
        pred_curve = g["q_dis_rel_pred"].copy()
        if start_idx > 0:
            pred_curve.iloc[:start_idx] = np.nan
        plt.figure(figsize=(8, 5))
        plt.plot(g[TIME_COL], g[TARGET_COL], label="True SOH", linewidth=2.4)
        plt.plot(g[TIME_COL], pred_curve, label="Predicted SOH", linewidth=2.4)
        plt.axvline(float(g[TIME_COL].iloc[start_idx]), color="gray", linestyle="--", linewidth=1.2, alpha=0.7, label="Prediction Start")
        title = f"Cell {cell_id} | {g['Cell_type'].iloc[0]} | {int(g['Temperature'].iloc[0])}C | SOC{int(g['SOC'].iloc[0])}"
        plt.title(title)
        plt.xlabel(TIME_COL)
        plt.ylabel(TARGET_COL)
        plt.legend(frameon=False)
        plt.tight_layout()
        out_fp = str(Path(out_dir) / f"curve_cell_{cell_id}.png")
        plt.savefig(out_fp, dpi=180, bbox_inches="tight")
        plt.close()
        paths.append(out_fp)
    return paths


def save_trace_json(df: pd.DataFrame, out_dir: str, max_cells: int | None = None) -> str:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    payload: List[Dict[str, Any]] = []
    for idx, (cell_id, g) in enumerate(df.groupby(CELL_COL)):
        if max_cells is not None and idx >= max_cells:
            break
        g = g.sort_values(TIME_COL)
        payload.append(
            {
                "cell_id": str(cell_id),
                "cell_type": str(g["Cell_type"].iloc[0]),
                "temperature": float(g["Temperature"].iloc[0]),
                "soc": int(float(g["SOC"].iloc[0])),
                "prediction_start_idx": int(g["prediction_start_idx"].iloc[0]) if "prediction_start_idx" in g.columns else 0,
                "prediction_start_time_days": float(g[TIME_COL].iloc[int(g["prediction_start_idx"].iloc[0])]) if "prediction_start_idx" in g.columns else float(g[TIME_COL].iloc[0]),
                "prediction_start_soh": float(g[TARGET_COL].iloc[int(g["prediction_start_idx"].iloc[0])]) if "prediction_start_idx" in g.columns else float(g[TARGET_COL].iloc[0]),
                "time_days": g[TIME_COL].astype(float).tolist(),
                "true_soh": g[TARGET_COL].astype(float).tolist(),
                "pred_soh": g["q_dis_rel_pred"].astype(float).tolist(),
                "pred_time_days": g["Calendar_DateTime(days)_pred"].astype(float).tolist(),
            }
        )
    out_fp = str(Path(out_dir) / "time_llm_trace_preview.json")
    with open(out_fp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return out_fp


def run_task3_timellm_rolling(
    df_path: str,
    train_ids: Sequence[Any],
    val_ids: Sequence[Any],
    test_ids: Sequence[Any],
    out_dir: str,
    seed: int,
    context_len: int = 12,
    epochs: int = 80,
    known_soh_start: float = 0.98,
) -> Dict[str, Any]:
    df = pd.read_json(df_path, lines=True)
    cfg = RollingConfig(context_len=context_len, epochs=epochs, known_soh_start=known_soh_start)

    train_sequences = load_sequences(df, train_ids)
    val_sequences = load_sequences(df, val_ids)
    test_sequences = load_sequences(df, test_ids)

    model, history = train_model(train_sequences, val_sequences, cfg, seed)

    val_df, val_metrics = eval_sequences(model, val_sequences, cfg)
    test_df, test_metrics = eval_sequences(model, test_sequences, cfg)

    out_path = Path(out_dir)
    val_json = save_prediction_json(val_df, str(out_path / f"time_llm_val_seed_{seed}.json"))
    test_json = save_prediction_json(test_df, str(out_path / f"time_llm_test_seed_{seed}.json"))
    val_curves = save_curve_plots(val_df, str(out_path / "val_curves"))
    test_curves = save_curve_plots(test_df, str(out_path / "test_curves"))
    val_trace = save_trace_json(val_df, str(out_path / "val_trace"))
    test_trace = save_trace_json(test_df, str(out_path / "test_trace"))

    return {
        "model_name": "Time-LLM-Rolling",
        "val_rmse": val_metrics["rmse"],
        "test_rmse": test_metrics["rmse"],
        "val_q_coverage": val_metrics["coverage"],
        "test_q_coverage": test_metrics["coverage"],
        "val_prediction_json": val_json,
        "test_prediction_json": test_json,
        "val_curve_plots": val_curves,
        "test_curve_plots": test_curves,
        "val_trace_json": val_trace,
        "test_trace_json": test_trace,
        "history_length": len(history["train_loss"]),
        "final_train_loss": history["train_loss"][-1] if history["train_loss"] else None,
        "final_val_loss": history["val_loss"][-1] if history["val_loss"] else None,
        "seed": seed,
    }
