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
    return meta.sort_values(["Cell_chemistry", "Cell_type", "SOC", "Temperature", "Cell_id"]).reset_index(drop=True)


def round_robin_take(df: pd.DataFrame, limit: Optional[int], by: str = "Temperature") -> pd.DataFrame:
    if limit is None or len(df) <= limit:
        return df.copy()
    groups = [g.sort_values("Cell_id").copy() for _, g in df.groupby(by, sort=True)]
    picked: List[pd.Series] = []
    while len(picked) < limit and any(len(g) > 0 for g in groups):
        for idx, group in enumerate(groups):
            if len(group) == 0 or len(picked) >= limit:
                continue
            picked.append(group.iloc[0])
            groups[idx] = group.iloc[1:].copy()
    return pd.DataFrame(picked)


def select_cells(
    meta: pd.DataFrame,
    *,
    cell_type: Optional[str] = None,
    chemistry: Optional[str] = None,
    soc: Optional[int] = None,
    temperatures: Optional[Sequence[int]] = None,
    limit: Optional[int] = None,
    round_robin: bool = False,
) -> List[int]:
    df = meta.copy()
    if cell_type is not None:
        df = df[df["Cell_type"].astype(str) == str(cell_type)]
    if chemistry is not None:
        df = df[df["Cell_chemistry"].astype(str) == str(chemistry)]
    if soc is not None:
        df = df[df["SOC"].astype(float).round().astype(int) == int(soc)]
    if temperatures is not None:
        allowed = {int(t) for t in temperatures}
        df = df[df["Temperature"].astype(float).round().astype(int).isin(allowed)]
    if round_robin:
        df = round_robin_take(df, limit, by="Temperature")
    elif limit is not None:
        df = df.sort_values(["Temperature", "Cell_id"]).head(limit)
    return df["Cell_id"].astype(int).tolist()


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
            summary_meta.groupby(["Cell_chemistry", "SOC", "Temperature"])["Cell_id"]
            .nunique()
            .reset_index(name="n_cells")
            .to_dict(orient="records")
        ),
    }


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


def bundle_distribution(meta: pd.DataFrame, cell_ids: Sequence[int]) -> List[Dict[str, object]]:
    sub = meta[meta["Cell_id"].astype(int).isin({int(x) for x in cell_ids})].copy()
    return (
        sub.groupby(["Cell_chemistry", "SOC", "Temperature"])["Cell_id"]
        .nunique()
        .reset_index(name="n_cells")
        .to_dict(orient="records")
    )


def build_requested_manifest(meta: pd.DataFrame) -> Dict[str, Dict[str, object]]:
    full_data_root = str(PROCESSED_ROOT)
    full_df_path = str(PROCESSED_ROOT / "json_files" / "df_files" / "df_cal_enhanced.json")
    cell_type = "K2 Energy LFP18650E"
    manifest: Dict[str, Dict[str, object]] = {}

    def add_task1(name: str, soc: int, temp: int) -> None:
        all_ids = select_cells(meta, cell_type=cell_type, soc=soc, temperatures=[temp])
        train_ids, val_ids, test_ids = split_ids(all_ids)
        manifest[name] = {
            "status": "ready",
            "bundle_ids": all_ids,
            "scenario": {
                "name": name.replace("_product_bundle", ""),
                "target_chemistry": cell_type,
                "target_temperature": temp,
                "target_soc": soc,
                "task_hint": "task1",
                "explicit_train_ids": train_ids,
                "explicit_val_ids": val_ids,
                "explicit_test_ids": test_ids,
                "explicit_final_train_ids": train_ids + val_ids,
                "explicit_final_test_ids": test_ids,
                "model_data_root": full_data_root,
                "model_df_path": full_df_path,
            },
        }

    def add_task2(name: str, soc: int, target_temp: int) -> None:
        target_all = select_cells(meta, cell_type=cell_type, soc=soc, temperatures=[target_temp])
        if len(target_all) == 0:
            manifest[name] = {"status": "impossible", "reason": "No target-temperature cells in the original dataset."}
            return
        visible_target = max(1, int(math.ceil(len(target_all) * 0.08)))
        visible_target_ids = select_cells(meta, cell_type=cell_type, soc=soc, temperatures=[target_temp], limit=visible_target)
        hidden_target_ids = [cid for cid in target_all if cid not in set(visible_target_ids)]
        if len(hidden_target_ids) < 2:
            manifest[name] = {"status": "impossible", "reason": "Not enough held-out target-temperature cells for validation/test."}
            return
        other_temps = [24, 45, 60]
        other_temps = [t for t in other_temps if t != target_temp]
        source_ids: List[int] = []
        for temp in other_temps:
            source_ids.extend(select_cells(meta, cell_type=cell_type, soc=soc, temperatures=[temp]))
        train_ids = sorted(set(source_ids + visible_target_ids))
        _, val_ids, test_ids = split_ids(hidden_target_ids)
        manifest[name] = {
            "status": "ready",
            "bundle_ids": train_ids,
            "scenario": {
                "name": name.replace("_product_bundle", ""),
                "target_chemistry": cell_type,
                "target_temperature": target_temp,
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

    def add_task3(name: str, soc: int, target_chem: str) -> None:
        target_all = select_cells(meta, chemistry=target_chem, soc=soc, temperatures=[24, 45, 60])
        if len(target_all) == 0:
            manifest[name] = {"status": "impossible", "reason": "No target-chemistry cells in the original dataset."}
            return
        visible_target = max(1, int(math.ceil(len(target_all) * 0.08)))
        visible_target_ids = select_cells(meta, chemistry=target_chem, soc=soc, temperatures=[24, 45, 60], limit=visible_target, round_robin=True)
        hidden_target_ids = [cid for cid in target_all if cid not in set(visible_target_ids)]
        if len(hidden_target_ids) < 2:
            manifest[name] = {"status": "impossible", "reason": "Not enough held-out target-chemistry cells for validation/test."}
            return
        source_chemistries = [chem for chem in ["LCO", "LFP", "NCA", "NMC"] if chem != target_chem]
        train_ids: List[int] = list(visible_target_ids)
        for chem in source_chemistries:
            train_ids.extend(select_cells(meta, chemistry=chem, soc=soc, temperatures=[24, 45, 60]))
        _, val_ids, test_ids = split_ids(hidden_target_ids)
        manifest[name] = {
            "status": "ready",
            "bundle_ids": sorted(set(train_ids)),
            "scenario": {
                "name": name.replace("_product_bundle", ""),
                "target_cell_chemistry": target_chem,
                "target_soc": soc,
                "task_hint": "task3",
                "explicit_train_ids": sorted(set(train_ids)),
                "explicit_val_ids": val_ids,
                "explicit_test_ids": test_ids,
                "explicit_final_train_ids": sorted(set(train_ids + val_ids)),
                "explicit_final_test_ids": test_ids,
                "explicit_source_chemistries": source_chemistries,
                "model_data_root": full_data_root,
                "model_df_path": full_df_path,
            },
        }

    add_task1("task1_soc50_product_bundle", 50, 45)
    add_task1("task1_soc100_product_bundle", 100, 60)
    add_task1("task1_24_soc50_product_bundle", 50, 24)
    add_task1("task1_24_soc100_product_bundle", 100, 24)
    add_task1("task1_45_soc50_product_bundle", 50, 45)
    add_task1("task1_45_soc100_product_bundle", 100, 45)
    add_task1("task1_60_soc50_product_bundle", 50, 60)
    add_task1("task1_60_soc100_product_bundle", 100, 60)
    add_task2("task2_sparse24_soc50_product_bundle", 50, 24)
    add_task2("task2_sparse24_soc100_product_bundle", 100, 24)
    add_task2("task2_sparse45_soc50_product_bundle", 50, 45)
    add_task2("task2_sparse45_soc100_product_bundle", 100, 45)
    add_task2("task2_sparse60_soc50_product_bundle", 50, 60)
    add_task2("task2_sparse60_soc100_product_bundle", 100, 60)
    add_task3("task3_sparse_lco_soc50_product_bundle", 50, "LCO")
    add_task3("task3_sparse_lco_soc100_product_bundle", 100, "LCO")
    add_task3("task3_sparse_lfp_soc50_product_bundle", 50, "LFP")
    add_task3("task3_sparse_lfp_soc100_product_bundle", 100, "LFP")
    add_task3("task3_sparse_nca_soc50_product_bundle", 50, "NCA")
    add_task3("task3_sparse_nca_soc100_product_bundle", 100, "NCA")
    add_task3("task3_sparse_nmc_soc50_product_bundle", 50, "NMC")
    add_task3("task3_sparse_nmc_soc100_product_bundle", 100, "NMC")
    return manifest


def main() -> int:
    tables = load_master_tables()
    meta = unique_meta(tables["processed_df"])
    soh_dir = PROCESSED_ROOT / "json_files" / "soh_files"
    soh_tables: Dict[str, Dict[str, pd.DataFrame]] = {}
    for fp in sorted(soh_dir.glob("df_cal_total_soh_*.json")):
        tag = fp.stem.split("_")[-1]
        soh_tables[tag] = {
            "df_cal_total_soh": pd.read_json(soh_dir / f"df_cal_total_soh_{tag}.json", lines=True),
            "df_cal_early_soh": pd.read_json(soh_dir / f"df_cal_early_soh_{tag}.json", lines=True),
            "df_cal_rest_soh": pd.read_json(soh_dir / f"df_cal_rest_soh_{tag}.json", lines=True),
        }

    manifest = build_requested_manifest(meta)
    out_manifest: Dict[str, object] = {}
    for name, info in manifest.items():
        if info.get("status") != "ready":
            out_manifest[name] = {"bundle_name": name, **info}
            continue
        bundle_ids = info["bundle_ids"]
        bundle_info = write_bundle(name, bundle_ids, tables, soh_tables)
        bundle_info["scenario"] = info["scenario"]
        bundle_info["distribution"] = bundle_distribution(meta, bundle_ids)
        out_manifest[name] = {"status": "ready", **bundle_info}

    manifest_fp = OUT_ROOT / "requested_soc_bundle_manifest.json"
    manifest_fp.write_text(json.dumps(out_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(manifest_fp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
