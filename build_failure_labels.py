"""
AFS-VFM Failure Label & Agreement Builder
=========================================
Enriches the merged 10k benchmark CSV with:
  1. Renamed self-referenced labels ("prediction_divergence" instead of "failure").
  2. Persistence-based divergence flags (k=2 and k=3 consecutive frames).
  3. Ground-truth correctness & failure labels where ground truth exists:
     - ImageNet images: class ID parsed from filename for DINOv2 and CLIP.
     - COCO images: annotated category set from instances_val2017.json for DETR (when available).

Outputs an enriched CSV and prints/saves a coverage and 3-way agreement summary.
"""

import argparse
import json
import os
import re
from typing import Dict, Optional, Set, Tuple, Any

import numpy as np
import pandas as pd

from src.data.imagenet_classes import IMAGENET_1K_CLASSES, get_clean_label


_IMAGENET_CLASS_RE = re.compile(r"_class(\d+)\.", re.IGNORECASE)


def parse_imagenet_class_id(filename: str) -> Optional[int]:
    """Extract integer ImageNet-1K class ID from filenames like 'imagenet_000001_class91.jpg'."""
    if not isinstance(filename, str):
        return None
    match = _IMAGENET_CLASS_RE.search(filename)
    if not match:
        return None
    cid = int(match.group(1))
    if 0 <= cid < len(IMAGENET_1K_CLASSES):
        return cid
    return None


def load_coco_category_map(annotations_path: Optional[str]) -> Dict[str, Set[str]]:
    """Load mapping from COCO filename (e.g. '000000000139.jpg') to set of lowercase category names."""
    if not annotations_path or not os.path.isfile(annotations_path):
        return {}
    with open(annotations_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    cat_id_to_name = {c["id"]: c["name"].strip().lower() for c in data.get("categories", [])}
    img_id_to_file = {img["id"]: img["file_name"] for img in data.get("images", [])}
    file_to_cats: Dict[str, Set[str]] = {}
    for ann in data.get("annotations", []):
        fname = img_id_to_file.get(ann.get("image_id"))
        cname = cat_id_to_name.get(ann.get("category_id"))
        if fname and cname:
            file_to_cats.setdefault(fname, set()).add(cname)
    return file_to_cats


def _compute_persistence_flags(df: pd.DataFrame, col: str, k: int) -> pd.Series:
    """Return boolean Series: True at frame t when col has been True for k consecutive frames."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"Persistence window k must be an integer >= 1, got {k!r}")
    vals = df[col].astype(np.int8)
    roll = vals.groupby([df["image"], df["degradation"]], sort=False).rolling(k, min_periods=k).sum()
    return (roll.reset_index(level=[0, 1], drop=True) == k).fillna(False).astype(bool)


def _agreement_stats(a: pd.Series, b: pd.Series, mask: pd.Series) -> Dict[str, Any]:
    """Compute agreement rate and positive/negative breakdown between two boolean Series."""
    sub_a = a[mask].astype(bool)
    sub_b = b[mask].astype(bool)
    n = int(len(sub_a))
    if n == 0:
        return {"rows": 0, "agreement_pct": None}
    agree = float((sub_a == sub_b).mean() * 100.0)
    both_true = int((sub_a & sub_b).sum())
    only_a = int((sub_a & ~sub_b).sum())
    only_b = int((~sub_a & sub_b).sum())
    both_false = int((~sub_a & ~sub_b).sum())
    return {
        "rows": n,
        "agreement_pct": round(agree, 2),
        "both_fail": both_true,
        "only_first_fail": only_a,
        "only_second_fail": only_b,
        "both_pass": both_false,
    }


def build_failure_labels(
    input_csv: str,
    output_csv: str,
    summary_json: str,
    coco_annotations: Optional[str] = None,
) -> Dict[str, Any]:
    """Build prediction divergence, persistence (k=2, k=3), and ground-truth labels."""
    for label, path_val in (("input_csv", input_csv), ("output_csv", output_csv), ("summary_json", summary_json)):
        if not path_val or not isinstance(path_val, str) or not path_val.strip():
            raise ValueError(f"{label} must be a non-empty file path string, got {path_val!r}")
    if not os.path.isfile(input_csv):
        raise FileNotFoundError(f"Input benchmark CSV not found: {input_csv}")

    df = pd.read_csv(input_csv)
    df = df.sort_values(["dataset", "image", "degradation", "frame"]).reset_index(drop=True)

    # Rename self-referenced failure to prediction_divergence (keep explicit naming)
    for model in ("dinov2", "clip", "detr"):
        df[f"{model}_prediction_divergence"] = df[f"{model}_failure"].astype(bool)
        df[f"{model}_diverged_k2"] = _compute_persistence_flags(df, f"{model}_prediction_divergence", 2)
        df[f"{model}_diverged_k3"] = _compute_persistence_flags(df, f"{model}_prediction_divergence", 3)

    # Ground-truth correctness: ImageNet (DINOv2 & CLIP)
    is_imagenet = df["dataset"] == "imagenet"
    gt_full = pd.Series(pd.NA, index=df.index, dtype="object")
    gt_clean = pd.Series(pd.NA, index=df.index, dtype="object")

    unique_img_files = df.loc[is_imagenet, "image"].unique()
    file_to_gt: Dict[str, Tuple[str, str]] = {}
    for fname in unique_img_files:
        cid = parse_imagenet_class_id(fname)
        if cid is not None:
            full_lbl = IMAGENET_1K_CLASSES[cid].strip().lower()
            clean_lbl = get_clean_label(IMAGENET_1K_CLASSES[cid]).strip().lower()
            file_to_gt[fname] = (full_lbl, clean_lbl)

    gt_full.loc[is_imagenet] = df.loc[is_imagenet, "image"].map(
        lambda f: file_to_gt[f][0] if f in file_to_gt else pd.NA
    )
    gt_clean.loc[is_imagenet] = df.loc[is_imagenet, "image"].map(
        lambda f: file_to_gt[f][1] if f in file_to_gt else pd.NA
    )

    for model in ("dinov2", "clip"):
        pred_norm = df[f"{model}_prediction"].fillna("").astype(str).str.strip().str.lower()
        has_gt = gt_full.notna()
        correct = pd.Series(pd.NA, index=df.index, dtype="boolean")
        correct.loc[has_gt] = (pred_norm.loc[has_gt] == gt_full.loc[has_gt]) | (
            pred_norm.loc[has_gt] == gt_clean.loc[has_gt]
        )
        df[f"{model}_gt_correct"] = correct
        df[f"{model}_gt_failure"] = ~correct

    # Ground-truth correctness: COCO (DETR) if instances_val2017.json is available
    coco_map = load_coco_category_map(coco_annotations)
    detr_correct = pd.Series(pd.NA, index=df.index, dtype="boolean")
    if coco_map:
        is_coco = df["dataset"] == "coco"
        coco_preds = df.loc[is_coco, "detr_prediction"].fillna("").astype(str).str.strip().str.lower()
        coco_files = df.loc[is_coco, "image"]
        detr_correct.loc[is_coco] = [
            (pred in coco_map[fname]) if fname in coco_map else pd.NA
            for fname, pred in zip(coco_files, coco_preds)
        ]
    df["detr_gt_correct"] = detr_correct
    df["detr_gt_failure"] = ~detr_correct

    # Save enriched CSV
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8")

    # Compute coverage & agreement report
    summary: Dict[str, Any] = {
        "total_rows": int(len(df)),
        "total_images": int(df["image"].nunique()),
        "coco_annotations_loaded": bool(coco_map),
        "coverage": {},
        "agreement": {},
    }

    for model in ("dinov2", "clip", "detr"):
        div_col = f"{model}_prediction_divergence"
        k2_col = f"{model}_diverged_k2"
        k3_col = f"{model}_diverged_k3"
        gt_col = f"{model}_gt_failure"
        gt_mask = df[gt_col].notna()
        all_mask = pd.Series(True, index=df.index)

        summary["coverage"][model] = {
            "prediction_divergence_images": int(df["image"].nunique()),
            "persistence_k2_k3_images": int(df["image"].nunique()),
            "ground_truth_images": int(df.loc[gt_mask, "image"].nunique()),
            "ground_truth_rows": int(gt_mask.sum()),
            "divergence_rate_pct": round(float(df[div_col].mean() * 100.0), 2),
            "persistence_k2_rate_pct": round(float(df[k2_col].mean() * 100.0), 2),
            "persistence_k3_rate_pct": round(float(df[k3_col].mean() * 100.0), 2),
            "gt_failure_rate_pct": (
                round(float(df.loc[gt_mask, gt_col].astype(bool).mean() * 100.0), 2)
                if gt_mask.any()
                else None
            ),
        }

        summary["agreement"][model] = {
            "divergence_vs_k2": _agreement_stats(df[div_col], df[k2_col], all_mask),
            "divergence_vs_k3": _agreement_stats(df[div_col], df[k3_col], all_mask),
            "k2_vs_k3": _agreement_stats(df[k2_col], df[k3_col], all_mask),
            "divergence_vs_gt": _agreement_stats(df[div_col], df[gt_col], gt_mask),
            "k2_vs_gt": _agreement_stats(df[k2_col], df[gt_col], gt_mask),
            "k3_vs_gt": _agreement_stats(df[k3_col], df[gt_col], gt_mask),
        }

    os.makedirs(os.path.dirname(os.path.abspath(summary_json)), exist_ok=True)
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build prediction divergence, persistence, and GT failure labels")
    parser.add_argument("--input", default="results/full_benchmark_10k.csv")
    parser.add_argument("--output", default="results/full_benchmark_10k_labeled.csv")
    parser.add_argument("--summary", default="results/failure_label_agreement.json")
    parser.add_argument("--coco-annotations", default=None, help="Optional path to COCO instances_val2017.json")
    args = parser.parse_args()

    res = build_failure_labels(args.input, args.output, args.summary, args.coco_annotations)
    print(json.dumps(res, indent=2))
