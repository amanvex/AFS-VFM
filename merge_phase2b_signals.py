"""
AFS-VFM Phase 2B — Master Signal Merger & Label Enricher
========================================================
Merges all 20 Phase 2B signal shards from `results/PHASE 2B/` into a single
3,000,000-row dataset (`results/full_phase2b_signals_10k.csv`), and attaches:
  1. Persistence flags (`diverged_k2`, `diverged_k3`) per (image, degradation, model).
  2. Trajectory failure summary (`first_failure_frame`, `survived`) for prediction divergence.
  3. Ground-truth correctness & failure (`gt_correct`, `gt_failure`) for DINOv2 on ImageNet
     (where 1,000-class ImageNet labels align 1:1 with `IMAGENET_1K_CLASSES`).
"""

import argparse
import glob
import json
import os
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd

from build_failure_labels import parse_imagenet_class_id
from src.data.imagenet_classes import IMAGENET_1K_CLASSES, get_clean_label


def merge_phase2b_shards(
    input_dir: str = "results/PHASE 2B",
    output_csv: str = "results/full_phase2b_signals_10k.csv",
    summary_json: str = "results/phase2b_merge_summary.json",
    expected_shards: int = 20,
) -> Dict[str, Any]:
    """Merge Phase 2B signal shards and attach persistence, trajectory, and GT labels."""
    for label, path_val in (("input_dir", input_dir), ("output_csv", output_csv), ("summary_json", summary_json)):
        if not path_val or not isinstance(path_val, str) or not path_val.strip():
            raise ValueError(f"{label} must be a non-empty path string, got {path_val!r}")
    if expected_shards is not None:
        if isinstance(expected_shards, bool) or not isinstance(expected_shards, int) or expected_shards < 1:
            raise ValueError(f"expected_shards must be an integer >= 1 when specified, got {expected_shards!r}")
    shard_files = sorted(glob.glob(os.path.join(input_dir, "shard_*_signals.csv")))
    if not shard_files:
        raise FileNotFoundError(f"No Phase 2B signal shards found in {input_dir}")
    if expected_shards and len(shard_files) != expected_shards:
        print(f"[WARNING] Expected {expected_shards} shards, found {len(shard_files)}")

    dfs: List[pd.DataFrame] = []
    base_cols = None
    for fpath in shard_files:
        if os.path.getsize(fpath) == 0:
            raise ValueError(f"Empty zero-byte Phase 2B shard CSV encountered: {fpath}")
        df = pd.read_csv(fpath)
        if df.empty:
            raise ValueError(f"Phase 2B shard CSV contains zero data rows: {fpath}")
        if base_cols is None:
            base_cols = list(df.columns)
        elif list(df.columns) != base_cols:
            raise ValueError(f"Schema mismatch in {fpath}: {list(df.columns)} != {base_cols}")
        dfs.append(df)

    merged = pd.concat(dfs, ignore_index=True)
    key_cols = ["dataset", "image", "degradation", "model", "frame"]
    merged = merged.drop_duplicates(subset=key_cols, keep="last")
    merged = merged.sort_values(key_cols, ignore_index=True)

    # Persistence flags (k=2 and k=3 consecutive frames of prediction_divergence)
    div = merged["prediction_divergence"].astype(np.int8)
    grp = div.groupby([merged["image"], merged["degradation"], merged["model"]], sort=False)
    merged["diverged_k2"] = (
        grp.rolling(2, min_periods=2).sum().reset_index(level=[0, 1, 2], drop=True) == 2
    ).fillna(False).astype(bool)
    merged["diverged_k3"] = (
        grp.rolling(3, min_periods=3).sum().reset_index(level=[0, 1, 2], drop=True) == 3
    ).fillna(False).astype(bool)

    # Trajectory-level first_failure_frame & survived (for prediction_divergence)
    fail_frames = merged.loc[merged["prediction_divergence"].astype(bool)].groupby(
        ["image", "degradation", "model"], sort=False
    )["frame"].min()
    traj_index = pd.MultiIndex.from_frame(merged[["image", "degradation", "model"]])
    fff_series = traj_index.map(fail_frames).to_series(index=merged.index)
    merged["first_failure_frame"] = fff_series.astype("float32")
    merged["survived"] = fff_series.isna().astype(bool)

    # Ground-truth correctness for DINOv2 on ImageNet (1000-class alignment)
    is_dino_img = (merged["dataset"] == "imagenet") & (merged["model"] == "dinov2")
    file_to_gt: Dict[str, Tuple[str, str]] = {}
    for fname in merged.loc[is_dino_img, "image"].unique():
        cid = parse_imagenet_class_id(fname)
        if cid is not None:
            file_to_gt[fname] = (
                IMAGENET_1K_CLASSES[cid].strip().lower(),
                get_clean_label(IMAGENET_1K_CLASSES[cid]).strip().lower(),
            )

    gt_correct = pd.Series(pd.NA, index=merged.index, dtype="boolean")
    if file_to_gt:
        sub_files = merged.loc[is_dino_img, "image"]
        sub_preds = merged.loc[is_dino_img, "prediction"].fillna("").astype(str).str.strip().str.lower()
        gt_full = sub_files.map(lambda f: file_to_gt[f][0] if f in file_to_gt else "")
        gt_clean = sub_files.map(lambda f: file_to_gt[f][1] if f in file_to_gt else "")
        has_gt = sub_files.isin(file_to_gt)
        gt_correct.loc[is_dino_img] = pd.Series(
            np.where(has_gt, (sub_preds == gt_full) | (sub_preds == gt_clean), pd.NA),
            index=sub_files.index,
            dtype="boolean",
        )
    merged["gt_correct"] = gt_correct
    merged["gt_failure"] = ~gt_correct

    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    merged.to_csv(output_csv, index=False, encoding="utf-8")

    summary: Dict[str, Any] = {
        "shards_merged": len(shard_files),
        "total_rows": int(len(merged)),
        "unique_images": int(merged["image"].nunique()),
        "models": sorted(merged["model"].unique().tolist()),
        "degradations": sorted(merged["degradation"].unique().tolist()),
        "output_csv": output_csv,
        "file_size_mb": round(os.path.getsize(output_csv) / (1024 * 1024), 2),
        "per_model_stats": {},
    }

    for m in summary["models"]:
        sub = merged[merged["model"] == m]
        gt_sub = sub[sub["gt_failure"].notna()]
        summary["per_model_stats"][m] = {
            "rows": int(len(sub)),
            "divergence_rate_pct": round(float(sub["prediction_divergence"].mean() * 100.0), 2),
            "diverged_k2_rate_pct": round(float(sub["diverged_k2"].mean() * 100.0), 2),
            "diverged_k3_rate_pct": round(float(sub["diverged_k3"].mean() * 100.0), 2),
            "trajectory_survival_pct": round(float(sub.groupby(["image", "degradation"])["survived"].first().mean() * 100.0), 2),
            "gt_coverage_rows": int(len(gt_sub)),
            "gt_failure_rate_pct": round(float(gt_sub["gt_failure"].astype(bool).mean() * 100.0), 2) if len(gt_sub) else None,
        }

    os.makedirs(os.path.dirname(os.path.abspath(summary_json)), exist_ok=True)
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge Phase 2B signal shards and attach labels")
    parser.add_argument("--input-dir", default="results/PHASE 2B")
    parser.add_argument("--output", default="results/full_phase2b_signals_10k.csv")
    parser.add_argument("--summary", default="results/phase2b_merge_summary.json")
    parser.add_argument("--expected-shards", type=int, default=20)
    args = parser.parse_args()

    res = merge_phase2b_shards(args.input_dir, args.output, args.summary, args.expected_shards)
    print(json.dumps(res, indent=2))
