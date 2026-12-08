#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict


PRODUCT_ROOT = Path(__file__).resolve().parent
INPUT_ROOT = PRODUCT_ROOT / "input" / "current"
OUTPUT_ROOT = PRODUCT_ROOT / "output"
TEST_INPUT_ROOT = PRODUCT_ROOT / "test_inputs"
MANIFEST_FP = TEST_INPUT_ROOT / "requested_soc_bundle_manifest.json"


def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the requested SOC-specific product suite.")
    parser.add_argument("--known-soh-start", type=float, default=0.96)
    parser.add_argument("--gru-epochs", type=int, default=180)
    parser.add_argument("--tinybert-epochs", type=int, default=80)
    parser.add_argument("--tinybert-baseline-epochs", type=int, default=3000)
    parser.add_argument("--task3-repeat-runs", type=int, default=1)
    parser.add_argument("--task3-timellm-epochs", type=int, default=80)
    parser.add_argument("--only", nargs="*", default=None, help="Optional list of bundle names to run.")
    return parser.parse_args()


def write_suite_summary(payload: Dict[str, Any]) -> Path:
    out_fp = OUTPUT_ROOT / "requested_soc_suite_summary.json"
    out_fp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_fp


def main() -> int:
    args = parse_args()
    manifest = json.loads(MANIFEST_FP.read_text(encoding="utf-8"))
    suite_summary: Dict[str, Any] = {}
    only = set(args.only or [])

    for bundle_name, info in manifest.items():
        if only and bundle_name not in only:
            continue
        if info.get("status") != "ready":
            suite_summary[bundle_name] = {"status": info.get("status"), "reason": info.get("reason")}
            write_suite_summary(suite_summary)
            continue

        bundle_root = Path(info["dataset_root"])
        copy_tree(bundle_root, INPUT_ROOT)
        job_name = bundle_name.replace("_product_bundle", "")
        scenario_fp = PRODUCT_ROOT / "_tmp_requested_soc_scenario.json"
        scenario_fp.write_text(json.dumps([info["scenario"]], ensure_ascii=False, indent=2), encoding="utf-8")
        cmd = [
            "python3",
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
            "--task3-repeat-runs",
            str(args.task3_repeat_runs),
            "--task3-timellm-epochs",
            str(args.task3_timellm_epochs),
        ]
        try:
            subprocess.run(cmd, cwd=str(PRODUCT_ROOT.parent.parent), check=True)
            summary_fp = OUTPUT_ROOT / job_name / "battery_aging_agent_summary.json"
            summary = json.loads(summary_fp.read_text(encoding="utf-8"))
            result = summary["results"][0]["result"] if summary.get("results") else {}
            comparison = result.get("comparison", {}) if isinstance(result, dict) else {}
            def _metric(block, key):
                if not isinstance(block, dict):
                    return None
                return block.get(key, block.get(f"{key}_mean"))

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
                "augmentation_count": result.get("augmentation_count", 0),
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

    out_fp = write_suite_summary(suite_summary)
    print(out_fp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
