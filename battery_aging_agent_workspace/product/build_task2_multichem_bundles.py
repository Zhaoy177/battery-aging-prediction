#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd


PRODUCT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PRODUCT_ROOT.parent
REPO_ROOT = WORKSPACE_ROOT.parent
TASK2_ROOT = REPO_ROOT / "Data_Comparison (Task 2)"
RAW_ROOT = TASK2_ROOT / "1.Data_Preprocessing"
PROCESSED_ROOT = TASK2_ROOT / "Training_Data"
OUT_ROOT = PRODUCT_ROOT / "test_inputs"

TARGET_CELL_TYPES = [
    "K2 Energy LFP18650E",
    "K2 Energy LFP18650P",
    "Panasonic NCR18650B",
]
TARGET_SOCS = [50, 100]
TARGET_TEMPS = [24, 45, 60]
TARGET_TEMP_TRAIN_FRAC = 0.08


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_master_tables() -> Dict[str, pd.DataFrame]:
    raw_meta = pd.read_csv(RAW_ROOT / "ICWERX_cells.csv")
    raw_df = pd.read_json(RAW_ROOT / "json_files" / "Data Processing" / "df_cal.json", lines=True)
    processed_df = pd.read_json(PROCESSED_ROOT / "json_files" / "df_files" / "df_cal_enhanced.json", lines=True)
    raw_meta["Temperature"] = pd.to_numeric(raw_meta["Temperature"], errors="coerce")
    raw_meta["SOC"] = pd.to_numeric(raw_meta["SOC"], errors="coerce").round().astype("Int64")
    processed_df["Temperature"] = pd.to_numeric(processed_df["Temperature"], errors="coerce")
    processed_df["SOC"] = pd.to_numeric(processed_df["SOC"], errors="coerce").round().astype("Int64")
    return {"raw_meta": raw_meta, "raw_df": raw_df, "processed_df": processed_df}


def unique_meta(processed_df: pd.DataFrame) -> pd.DataFrame:
    cols = ["Cell_id", "Cell_type", "Cell_chemistry", "Temperature", "SOC", "Test_id"]
    available = [c for c in cols if c in processed_df.columns]
    meta = processed_df[available].drop_duplicates().copy()
    meta["Cell_id"] = meta["Cell_id"].astype(int)
    return meta.sort_values(["Cell_type", "SOC", "Temperature", "Cell_id"]).reset_index(drop=True)


def select_cells(
    meta: pd.DataFrame,
    *,
    cell_type: Optional[str] = None,
    soc: Optional[int] = None,
    temperatures: Optional[Sequence[int]] = None,
    limit: Optional[int] = None,
) -> List[int]:
    df = meta.copy()
    if cell_type is not None:
        df = df[df["Cell_type"].astype(str) == str(cell_type)]
    if soc is not None:
        df = df[df["SOC"].astype(float).round().astype(int) == int(soc)]
    if temperatures is not None:
        allowed = {int(t) for t in temperatures}
        df = df[df["Temperature"].astype(float).round().astype(int).isin(allowed)]
    df = df.sort_values(["Temperature", "Cell_id"])
    if limit is not None:
        df = df.head(limit)
    return df["Cell_id"].astype(int).tolist()


def split_ids(cell_ids: Sequence[int], val_frac: float = 0.2, seed: int = 42) -> Tuple[List[int], List[int], List[int]]:
    ids = sorted({int(x) for x in cell_ids})
    rng = pd.Series(ids).sample(frac=1.0, random_state=seed).tolist()
    if len(rng) < 3:
        return list(rng), [], []
    n_val = max(1, int(round(len(rng) * val_frac)))
    n_test = max(1, int(round(len(rng) * val_frac)))
    if n_val + n_test >= len(rng):
        n_val = 1
        n_test = 1
    val_ids = rng[:n_val]
    test_ids = rng[n_val:n_val + n_test]
    train_ids = rng[n_val + n_test:]
    if not train_ids:
        train_ids = rng[n_val:]
        val_ids = rng[:1]
        test_ids = rng[1:2]
    return [int(x) for x in train_ids], [int(x) for x in val_ids], [int(x) for x in test_ids]


def write_bundle(
    name: str,
    cell_ids: Sequence[int],
    tables: Dict[str, pd.DataFrame],
    soh_tables: Dict[str, Dict[str, pd.DataFrame]],
) -> Dict[str, object]:
    dataset_root = OUT_ROOT / name
    if dataset_root.exists():
        shutil.rmtree(dataset_root)
    raw_root = ensure_dir(dataset_root / "raw" / "json_files" / "Data Processing")
    processed_root = ensure_dir(dataset_root / "processed" / "Training_Data")
    ensure_dir(processed_root / "json_files" / "df_files")
    ensure_dir(processed_root / "json_files" / "soh_files")
    ensure_dir(processed_root / "Results_selection")
    ensure_dir(processed_root / "pred_and_fit")

    cell_set = {int(x) for x in cell_ids}
    raw_meta = tables["raw_meta"][tables["raw_meta"]["Cell_id"].astype(int).isin(cell_set)].copy()
    raw_df = tables["raw_df"][tables["raw_df"]["Cell_id"].astype(int).isin(cell_set)].copy()
    processed_df = tables["processed_df"][tables["processed_df"]["Cell_id"].astype(int).isin(cell_set)].copy()

    raw_meta.to_csv(dataset_root / "raw" / "ICWERX_cells.csv", index=False)
    raw_df.to_json(raw_root / "df_cal.json", orient="records", lines=True)
    shutil.copy2(RAW_ROOT / "ICWERX_cells.xlsx", dataset_root / "raw" / "ICWERX_cells.xlsx")
    processed_df.to_json(processed_root / "json_files" / "df_files" / "df_cal_enhanced.json", orient="records", lines=True)

    for tag, tag_tables in soh_tables.items():
        for prefix, df in tag_tables.items():
            subset = df[df["Cell_id"].astype(int).isin(cell_set)].copy()
            subset.to_json(
                processed_root / "json_files" / "soh_files" / f"{prefix}_{tag}.json",
                orient="records",
                lines=True,
            )

    summary_meta = processed_df[["Cell_id", "Cell_type", "Cell_chemistry", "Temperature", "SOC"]].drop_duplicates()
    return {
        "bundle_name": name,
        "dataset_root": str(dataset_root),
        "n_cells": int(summary_meta["Cell_id"].nunique()),
        "distribution": (
            summary_meta.groupby(["Cell_type", "SOC", "Temperature"])["Cell_id"]
            .nunique()
            .reset_index(name="n_cells")
            .to_dict(orient="records")
        ),
    }


def build_soh_tables() -> Dict[str, Dict[str, pd.DataFrame]]:
    out: Dict[str, Dict[str, pd.DataFrame]] = {}
    for tag in ("94", "96", "98"):
        out[tag] = {}
        for prefix in ("df_cal_total_soh", "df_cal_early_soh", "df_cal_rest_soh"):
            fp = PROCESSED_ROOT / "json_files" / "soh_files" / f"{prefix}_{tag}.json"
            out[tag][prefix] = pd.read_json(fp, lines=True)
    return out


def build_manifest(meta: pd.DataFrame, bundle_map: Dict[int, str]) -> Dict[str, Dict[str, object]]:
    full_data_root = str(PROCESSED_ROOT)
    full_df_path = str(PROCESSED_ROOT / "json_files" / "df_files" / "df_cal_enhanced.json")
    manifest: Dict[str, Dict[str, object]] = {}

    for sparse_temp in TARGET_TEMPS:
        dataset_root = bundle_map[sparse_temp]
        source_temps = [t for t in TARGET_TEMPS if t != sparse_temp]
        for cell_type in TARGET_CELL_TYPES:
            for soc in TARGET_SOCS:
                short_type = (
                    "k2e" if cell_type == "K2 Energy LFP18650E"
                    else "k2p" if cell_type == "K2 Energy LFP18650P"
                    else "panb"
                )
                bundle_name = f"task2_sparse{sparse_temp}_{short_type}_soc{soc}_product_bundle"

                target_all = select_cells(meta, cell_type=cell_type, soc=soc, temperatures=[sparse_temp])
                if len(target_all) == 0:
                    manifest[bundle_name] = {
                        "status": "impossible",
                        "reason": f"No {cell_type} SOC{soc} cells at {sparse_temp}C in the original dataset.",
                    }
                    continue

                visible_target = max(1, int(math.ceil(len(target_all) * TARGET_TEMP_TRAIN_FRAC)))
                visible_target_ids = select_cells(meta, cell_type=cell_type, soc=soc, temperatures=[sparse_temp], limit=visible_target)
                hidden_target_ids = [cid for cid in target_all if cid not in set(visible_target_ids)]
                if len(hidden_target_ids) < 2:
                    manifest[bundle_name] = {
                        "status": "impossible",
                        "reason": f"Not enough held-out {cell_type} SOC{soc} cells at {sparse_temp}C for validation/test.",
                    }
                    continue

                source_ids: List[int] = []
                for temp in source_temps:
                    source_ids.extend(select_cells(meta, cell_type=cell_type, soc=soc, temperatures=[temp]))
                train_ids = sorted(set(source_ids + visible_target_ids))
                _, val_ids, test_ids = split_ids(hidden_target_ids)

                manifest[bundle_name] = {
                    "status": "ready",
                    "bundle_name": bundle_name,
                    "dataset_root": dataset_root,
                    "scenario": {
                        "name": bundle_name.replace("_product_bundle", ""),
                        "target_chemistry": cell_type,
                        "target_temperature": sparse_temp,
                        "target_soc": soc,
                        "task_hint": "task2",
                        "explicit_train_ids": train_ids,
                        "explicit_val_ids": val_ids,
                        "explicit_test_ids": test_ids,
                        "explicit_final_train_ids": train_ids + val_ids,
                        "explicit_final_test_ids": test_ids,
                        "model_data_root": full_data_root,
                        "model_df_path": full_df_path,
                    },
                }
    return manifest


def main() -> int:
    tables = load_master_tables()
    meta = unique_meta(tables["processed_df"])
    meta = meta[
        meta["Cell_type"].isin(TARGET_CELL_TYPES)
        & meta["SOC"].astype(float).round().astype(int).isin(TARGET_SOCS)
        & meta["Temperature"].astype(float).round().astype(int).isin(TARGET_TEMPS)
    ].copy()

    soh_tables = build_soh_tables()
    bundle_map: Dict[int, str] = {}

    all_bundle_ids = sorted(meta["Cell_id"].astype(int).unique().tolist())
    for sparse_temp in TARGET_TEMPS:
        bundle_name = f"task2_sparse{sparse_temp}_multichem_product_bundle"
        info = write_bundle(bundle_name, all_bundle_ids, tables, soh_tables)
        bundle_map[sparse_temp] = info["dataset_root"]

    manifest = build_manifest(meta, bundle_map)
    manifest_fp = OUT_ROOT / "task2_multichem_bundle_manifest.json"
    with open(manifest_fp, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    print(manifest_fp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
