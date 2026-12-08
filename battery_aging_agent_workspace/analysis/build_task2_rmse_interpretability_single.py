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
OUT_DIR = OUTPUT_ROOT / "paper_panels" / "task2_rmse_interpretability_single"

CFG = {
    "metric": "RMSE",
    "task_label": "Task2",
    "task_family": "task2",
    "target": "rmse_pred_segment",
    "feature_set": "compact_v2",
    "source_dir": str(OUTPUT_ROOT / "feature_importance_task2_rmse_pred_segment_compact_v2"),
}


def load_source_module():
    spec = importlib.util.spec_from_file_location("build_feature_importance_viz_task2_single", SOURCE_SCRIPT)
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
    summary_fp = source_dir / "summary.json"
    df = BF.pd.read_csv(dataset_fp)
    summary = json.loads(summary_fp.read_text(encoding="utf-8"))
    usable, y, feature_cols = BF.prepare_xy(df, CFG["target"], CFG["task_family"], CFG["feature_set"])
    model, _, contributions = BF.fit_global_ridge(usable[feature_cols], y)
    preds = model.predict(usable[feature_cols])
    r2 = float(r2_score(y, preds))
    top_k = len(summary.get("top_features", [])) or 15
    mean_abs = BF.np.mean(BF.np.abs(contributions), axis=0)
    order = BF.np.argsort(mean_abs)[::-1][:top_k]
    chosen_features = [feature_cols[i] for i in order]
    group_names, matrix = BF.group_importance_matrix(usable, CFG["target"], feature_cols, chosen_features)
    return usable, feature_cols, contributions, chosen_features, group_names, matrix, r2, top_k


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    usable, feature_cols, contributions, chosen_features, group_names, matrix, r2, top_k = load_dataset()

    fig = plt.figure(figsize=(21.5, 8.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 2.65], wspace=0.48)
    ax_left = fig.add_subplot(gs[0, 0])
    ax_right = fig.add_subplot(gs[0, 1])

    _, scatter = BF.draw_beeswarm(
        ax_left,
        usable,
        feature_cols,
        contributions,
        top_k,
        title="",
        target=CFG["target"],
    )
    im = BF.draw_heatmap(
        ax_right,
        group_names,
        chosen_features,
        matrix,
        title="",
    )

    ax_left.set_xlabel("Impact on RMSE prediction", labelpad=10)
    ax_right.set_xlabel("condition-wise importance", labelpad=18)
    ax_left.tick_params(axis="both", labelsize=12)
    ax_right.tick_params(axis="both", labelsize=12)

    ax_left.text(
        0.98,
        0.02,
        f"$R^2$ = {r2:.3f}\nTarget: {BF.target_label(CFG['target'])}",
        transform=ax_left.transAxes,
        ha="right",
        va="bottom",
        fontsize=12.5,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
    )

    cbar_left = fig.colorbar(scatter, ax=ax_left, fraction=0.046, pad=0.02)
    cbar_left.set_label("Feature value", fontsize=14)
    cbar_left.set_ticks([0.0, 1.0])
    cbar_left.set_ticklabels(["Low", "High"])
    cbar_left.ax.tick_params(labelsize=11.5)

    cbar_right = fig.colorbar(im, ax=ax_right, fraction=0.035, pad=0.03)
    cbar_right.set_label("Feature importance", fontsize=14)
    cbar_right.ax.tick_params(labelsize=11.5)

    stem = "task2_rmse_interpretability_single_wide"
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
