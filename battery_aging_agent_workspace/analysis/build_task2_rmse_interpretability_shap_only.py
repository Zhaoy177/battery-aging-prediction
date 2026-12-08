#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import r2_score


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = WORKSPACE_ROOT / "product" / "output"
SOURCE_SCRIPT = WORKSPACE_ROOT / "analysis" / "build_feature_importance_viz.py"
OUT_DIR = OUTPUT_ROOT / "paper_panels" / "task2_rmse_interpretability_shap_only"

CFG = {
    "metric": "RMSE",
    "task_label": "Task2",
    "task_family": "task2",
    "target": "rmse_pred_segment",
    "feature_set": "compact_v2",
    "source_dir": str(OUTPUT_ROOT / "feature_importance_task2_rmse_pred_segment_compact_v2"),
}


def load_source_module():
    spec = importlib.util.spec_from_file_location("build_feature_importance_viz_task2_shap_only", SOURCE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BF = load_source_module()

plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "font.size": 14,
        "axes.titlesize": 16,
        "axes.labelsize": 15,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
    }
)


def load_dataset():
    source_dir = Path(CFG["source_dir"])
    dataset_fp = source_dir / "feature_dataset.csv"
    df = BF.pd.read_csv(dataset_fp)
    usable, y, feature_cols = BF.prepare_xy(df, CFG["target"], CFG["task_family"], CFG["feature_set"])
    model, _, contributions = BF.fit_global_ridge(usable[feature_cols], y)
    preds = model.predict(usable[feature_cols])
    r2 = float(r2_score(y, preds))
    return usable, y, feature_cols, contributions, r2


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    usable, _, feature_cols, contributions, r2 = load_dataset()

    fig, ax = plt.subplots(1, 1, figsize=(8.4, 6.8), constrained_layout=True)
    _, scatter = BF.draw_beeswarm(
        ax,
        usable,
        feature_cols,
        contributions,
        top_k=15,
        title="",
        target=CFG["target"],
    )
    ax.set_xlabel("Impact on RMSE prediction", labelpad=10)
    ax.tick_params(axis="both", labelsize=12)
    ax.text(
        0.98,
        0.02,
        f"$R^2$ = {r2:.3f}\nTarget: {BF.target_label(CFG['target'])}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=12.5,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
    )

    cbar = fig.colorbar(scatter, ax=ax, fraction=0.05, pad=0.03)
    cbar.set_label("Feature value", fontsize=14)
    cbar.set_ticks([0.0, 1.0])
    cbar.set_ticklabels(["Low", "High"])
    cbar.ax.tick_params(labelsize=11.5)

    stem = "task2_rmse_interpretability_shap_only"
    pdf_fp = OUT_DIR / f"{stem}.pdf"
    svg_fp = OUT_DIR / f"{stem}.svg"
    png_fp = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_fp, bbox_inches="tight")
    fig.savefig(svg_fp, bbox_inches="tight")
    fig.savefig(png_fp, dpi=360, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "pdf": str(pdf_fp),
        "svg": str(svg_fp),
        "png": str(png_fp),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
