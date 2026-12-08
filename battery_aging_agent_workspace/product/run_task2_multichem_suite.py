#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict


PRODUCT_ROOT = Path(__file__).resolve().parent
INPUT_ROOT = PRODUCT_ROOT / "input" / "current"
OUTPUT_ROOT = PRODUCT_ROOT / "output"
MANIFEST_FP = PRODUCT_ROOT / "test_inputs" / "task2_multichem_bundle_manifest.json"


def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run task2 multichem sparse-temperature suite.")
    parser.add_argument("--known-soh-start", type=float, default=0.96)
    parser.add_argument("--gru-epochs", type=int, default=180)
    parser.add_argument("--tinybert-epochs", type=int, default=80)
    parser.add_argument("--tinybert-baseline-epochs", type=int, default=3000)
    parser.add_argument("--only", nargs="*", default=None)
    return parser.parse_args()


def write_suite_summary(payload: Dict[str, Any]) -> None:
    out_json = OUTPUT_ROOT / "task2_multichem_suite_summary.json"
    out_csv = OUTPUT_ROOT / "task2_multichem_suite_summary.csv"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    fieldnames = [
        "bundle_name",
        "status",
        "job_name",
        "task_type",
        "selected_model",
        "val_rmse",
        "test_rmse",
        "gru_val_rmse",
        "gru_test_rmse",
        "time_llm_val_rmse",
        "time_llm_test_rmse",
        "summary_json",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for bundle_name, row in payload.items():
            out = {"bundle_name": bundle_name}
            if isinstance(row, dict):
                out.update({k: row.get(k) for k in fieldnames if k != "bundle_name"})
            writer.writerow(out)


def _metric(block: Any, key: str):
    if not isinstance(block, dict):
        return None
    return block.get(key, block.get(f"{key}_mean"))


def main() -> int:
    args = parse_args()
    manifest = json.loads(MANIFEST_FP.read_text(encoding="utf-8"))
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    suite_summary: Dict[str, Any] = {}
    only = set(args.only or [])

    if only - manifest.keys():
        raise ValueError(f"Unknown scenarios: {sorted(only - manifest.keys())}")

    for bundle_name, info in manifest.items():
        if only and bundle_name not in only:
            continue
        if info.get("status") != "ready":
            suite_summary[bundle_name] = {
                "status": info.get("status"),
                "reason": info.get("reason"),
            }
            write_suite_summary(suite_summary)
            continue

        bundle_root = MANIFEST_FP.parent / Path(info["dataset_root"]).name
        copy_tree(bundle_root, INPUT_ROOT)
        job_name = bundle_name.replace("_product_bundle", "")
        scenario_fp = PRODUCT_ROOT / "_tmp_task2_multichem_scenario.json"
        scenario_fp.write_text(json.dumps([info["scenario"]], ensure_ascii=False, indent=2), encoding="utf-8")
        cmd = [
            sys.executable,
            str(PRODUCT_ROOT / "run_product.py"),
            "--job-name",
            job_name,
            "--scenario-json",
            str(scenario_fp),
            "--known-soh-start",
            str(args.known_soh_start),
            "--gru-epochs",
            str(args.gru_epochs),
            "--tinybert-epochs",
            str(args.tinybert_epochs),
            "--tinybert-baseline-epochs",
            str(args.tinybert_baseline_epochs),
        ]
        try:
            env = os.environ.copy()
            env["HF_HOME"] = str(PRODUCT_ROOT.parents[1] / "hf_cache")
            env["HF_HUB_OFFLINE"] = "1"
            subprocess.run(cmd, cwd=str(PRODUCT_ROOT.parent.parent), env=env, check=True)
            summary_fp = OUTPUT_ROOT / job_name / "battery_aging_agent_summary.json"
            summary = json.loads(summary_fp.read_text(encoding="utf-8"))
            result = summary["results"][0]["result"] if summary.get("results") else {}
            comparison = result.get("comparison", {}) if isinstance(result, dict) else {}
            gru_block = comparison.get("gru", {})
            timellm_block = comparison.get("time_llm", comparison.get("time_llm_baseline", {}))
            suite_summary[bundle_name] = {
                "status": "completed",
                "job_name": job_name,
                "summary_json": str(summary_fp),
                "task_type": summary["results"][0].get("task_type") if summary.get("results") else None,
                "selected_model": result.get("selected_model", result.get("model_name")),
                "val_rmse": result.get("val_rmse_mean", result.get("val_rmse")),
                "test_rmse": result.get("test_rmse_mean", result.get("test_rmse")),
                "gru_val_rmse": _metric(gru_block, "val_rmse"),
                "gru_test_rmse": _metric(gru_block, "test_rmse"),
                "time_llm_val_rmse": _metric(timellm_block, "val_rmse"),
                "time_llm_test_rmse": _metric(timellm_block, "test_rmse"),
            }
        except subprocess.CalledProcessError as exc:
            suite_summary[bundle_name] = {
                "status": "failed",
                "job_name": job_name,
                "returncode": exc.returncode,
            }
        write_suite_summary(suite_summary)

    write_suite_summary(suite_summary)
    print(OUTPUT_ROOT / "task2_multichem_suite_summary.json")
    return int(any(row["status"] == "failed" for row in suite_summary.values()))


if __name__ == "__main__":
    raise SystemExit(main())
