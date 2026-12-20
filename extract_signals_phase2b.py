"""
AFS-VFM Phase 2B — Full 10k Internal Signal Re-Extraction Pipeline
==================================================================
Re-extracts per-frame internal telemetry across the 10k benchmark dataset in
20 deterministic, resumable shards with row-count verification and environment logging.

Columns stored per row (long format: one row per image x degradation x frame x model):
  Identifiers:
    - image, dataset, degradation, frame, severity_pct, model, prediction, prediction_divergence
  Reference-free signals (available at deployment without clean frame-0):
    - ref_free_top1_confidence (float16)
    - ref_free_logit_margin (float16)
    - ref_free_attention_entropy (float16)
    - ref_free_detr_objectness (float16)
    - ref_free_detr_num_detections (int16)
  Reference-dependent signals (require clean frame-0 reference):
    - ref_dep_cosine_sim (float16)
    - ref_dep_l2_distance (float16)
    - ref_dep_top5_overlap (float16)
"""

import argparse
import json
import os
import random
import time
from typing import Dict, List, Any, Optional

import numpy as np
import pandas as pd
import torch
import transformers
from PIL import Image

from src.degradation.degradation import DegradationPipeline
from src.models.model_loader import VisionModelLoader
from src.models.signal_extractor import SignalExtractor


DEGRADATIONS = ["blur", "occlusion", "lighting", "scale", "viewpoint"]
NUM_FRAMES = 20
DEFAULT_MODELS = ["dinov2", "clip", "detr"]
CLIP_CANDIDATE_LABELS = [
    "a dog", "a cat", "a car", "a bicycle", "an airplane",
    "a clock", "fruit", "a person", "a coffee cup", "a traffic scene",
    "a bird", "a boat", "a horse", "a chair", "a bottle",
    "a bus", "a truck", "a train", "a flower", "a tree",
]

FLOAT16_SIGNAL_COLS = [
    "ref_free_top1_confidence",
    "ref_free_logit_margin",
    "ref_free_attention_entropy",
    "ref_free_detr_objectness",
    "ref_dep_cosine_sim",
    "ref_dep_l2_distance",
    "ref_dep_top5_overlap",
]


def set_deterministic_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_environment_metadata(seed: int) -> Dict[str, Any]:
    """Capture hardware and library versions for per-shard auditability."""
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    return {
        "seed": seed,
        "gpu_type": gpu_name,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }


def _resolve_image_path(image_name: str, dataset: str, coco_dir: str, imagenet_dir: str) -> str:
    ds_key = str(dataset or "").strip().lower()
    if ds_key == "coco":
        base_dir = coco_dir
    elif ds_key == "imagenet":
        base_dir = imagenet_dir
    else:
        raise ValueError(f"Unsupported dataset '{dataset}'. Expected 'coco' or 'imagenet'.")
    return os.path.join(base_dir, image_name)


def _cast_signal_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    for col in FLOAT16_SIGNAL_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float16)
    if "ref_free_detr_num_detections" in df.columns:
        df["ref_free_detr_num_detections"] = (
            pd.to_numeric(df["ref_free_detr_num_detections"], errors="coerce")
            .fillna(-1)
            .astype(np.int16)
        )
    return df


def run_shard(
    shard_idx: int,
    num_shards: int,
    manifest_df: pd.DataFrame,
    coco_dir: str,
    imagenet_dir: str,
    output_dir: str,
    models: List[str],
    seed: int = 42,
) -> str:
    """Extract signals for a single shard with resume + row-count verification."""
    if isinstance(num_shards, bool) or not isinstance(num_shards, int) or num_shards < 1:
        raise ValueError(f"num_shards must be an integer >= 1, got {num_shards!r}")
    if isinstance(shard_idx, bool) or not isinstance(shard_idx, int) or shard_idx < 0 or shard_idx >= num_shards:
        raise ValueError(f"shard_idx must be within [0, {num_shards - 1}], got {shard_idx!r}")
    os.makedirs(output_dir, exist_ok=True)
    shard_csv = os.path.join(output_dir, f"shard_{shard_idx:03d}_of_{num_shards:03d}_signals.csv")
    meta_json = os.path.join(output_dir, f"shard_{shard_idx:03d}_of_{num_shards:03d}_meta.json")

    unique_imgs = manifest_df[["image", "dataset"]].drop_duplicates().sort_values(["dataset", "image"])
    chunks = np.array_split(unique_imgs, num_shards)
    shard_imgs = chunks[shard_idx]
    expected_rows = len(shard_imgs) * len(DEGRADATIONS) * NUM_FRAMES * len(models)

    if os.path.isfile(shard_csv):
        try:
            with open(shard_csv, "r", encoding="utf-8") as f:
                existing_rows = sum(1 for _ in f) - 1
            if existing_rows == expected_rows:
                print(f"[SKIP] Shard {shard_idx:03d}/{num_shards:03d} already complete ({expected_rows:,} rows).")
                return shard_csv
            print(f"[RESUME] Shard {shard_idx:03d} incomplete ({existing_rows:,}/{expected_rows:,} rows); re-running.")
        except OSError:
            pass

    set_deterministic_seed(seed + shard_idx)
    env_meta = get_environment_metadata(seed + shard_idx)
    t_start = time.perf_counter()

    loader = VisionModelLoader()
    loaded = {m: loader.load_model(m) for m in models}
    for m_name, (model_obj, _) in loaded.items():
        if "dinov2" in m_name and hasattr(model_obj, "set_attn_implementation"):
            try:
                model_obj.set_attn_implementation("eager")
            except Exception:
                pass
    extractor = SignalExtractor(device=loader.device)
    pipeline = DegradationPipeline(num_frames=NUM_FRAMES, schedule="linear")

    total_imgs = len(shard_imgs)
    print(f"[START] Shard {shard_idx:03d}/{num_shards:03d}: {total_imgs} images ({expected_rows:,} target rows)", flush=True)

    rows: List[Dict[str, Any]] = []
    for img_idx, (_, img_row) in enumerate(shard_imgs.iterrows(), start=1):
        img_name = img_row["image"]
        dataset = img_row["dataset"]
        img_path = _resolve_image_path(img_name, dataset, coco_dir, imagenet_dir)
        if not os.path.isfile(img_path):
            raise FileNotFoundError(f"Source image missing for shard {shard_idx}: {img_path}")
        pil_clean = Image.open(img_path).convert("RGB")
        np_clean = np.asarray(pil_clean)

        for deg in DEGRADATIONS:
            frames_np = pipeline.generate_sequence(np_clean, deg)
            severities = np.round(np.linspace(0.0, 100.0, NUM_FRAMES)).astype(int)

            for m_name in models:
                model_obj, proc_obj = loaded[m_name]
                ref_emb = None
                ref_top5 = None
                baseline_pred = None

                for f_idx in range(NUM_FRAMES):
                    frame_pil = Image.fromarray(frames_np[f_idx])
                    sig = extractor.extract(
                        m_name,
                        model_obj,
                        proc_obj,
                        frame_pil,
                        candidate_labels=CLIP_CANDIDATE_LABELS if m_name in ("clip", "siglip") else None,
                    )
                    emb = sig.get("cls_embedding", sig.get("image_embedding"))
                    top5 = sig.get("top5_labels", sig.get("top5_detection_labels"))
                    pred = sig.get("prediction", "")

                    if f_idx == 0:
                        ref_emb = emb
                        ref_top5 = top5
                        baseline_pred = pred

                    cos_sim = SignalExtractor.cosine_similarity(ref_emb, emb) if (ref_emb is not None and emb is not None) else np.nan
                    l2_dist = SignalExtractor.l2_distance(ref_emb, emb) if (ref_emb is not None and emb is not None) else np.nan
                    t5_ov = SignalExtractor.top5_overlap(ref_top5, top5) if (ref_top5 is not None and top5 is not None) else np.nan

                    rows.append({
                        "image": img_name,
                        "dataset": dataset,
                        "degradation": deg,
                        "frame": f_idx + 1,
                        "severity_pct": int(severities[f_idx]),
                        "model": m_name,
                        "prediction": pred,
                        "prediction_divergence": bool(pred != baseline_pred),
                        # Reference-free signals
                        "ref_free_top1_confidence": sig.get("top1_confidence", sig.get("top_detection_confidence", np.nan)),
                        "ref_free_logit_margin": sig.get("logit_margin", np.nan),
                        "ref_free_attention_entropy": sig.get("attention_entropy", sig.get("prediction_entropy", np.nan)),
                        "ref_free_detr_objectness": sig.get("objectness_score", np.nan),
                        "ref_free_detr_num_detections": sig.get("num_detections_above_threshold", -1),
                        # Reference-dependent signals
                        "ref_dep_cosine_sim": cos_sim,
                        "ref_dep_l2_distance": l2_dist,
                        "ref_dep_top5_overlap": t5_ov,
                    })

        if img_idx == 1 or img_idx % 5 == 0 or img_idx == total_imgs:
            elapsed = time.perf_counter() - t_start
            eta_min = ((elapsed / img_idx) * (total_imgs - img_idx)) / 60.0
            print(
                f"[Shard {shard_idx:03d}] {img_idx}/{total_imgs} images | "
                f"{len(rows):,} rows | elapsed {elapsed / 60.0:.1f}m | ETA {eta_min:.1f}m",
                flush=True,
            )

    out_df = _cast_signal_dtypes(pd.DataFrame(rows))
    if len(out_df) != expected_rows:
        raise RuntimeError(f"Shard {shard_idx} row count mismatch: got {len(out_df)}, expected {expected_rows}")

    out_df.to_csv(shard_csv, index=False, encoding="utf-8")
    env_meta.update({
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "row_count": int(len(out_df)),
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    })
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(env_meta, f, indent=2)

    print(f"[DONE] Shard {shard_idx:03d}/{num_shards:03d} -> {shard_csv} ({len(out_df):,} rows)")
    return shard_csv


def load_or_scan_manifest(
    manifest_path: Optional[str],
    coco_dir: str,
    imagenet_dir: str,
) -> pd.DataFrame:
    """Load (image, dataset) manifest CSV, or scan dataset directories if manifest is absent."""
    if manifest_path and os.path.isfile(manifest_path):
        return pd.read_csv(manifest_path, usecols=["image", "dataset"]).drop_duplicates()

    rows: List[Dict[str, str]] = []
    for folder, ds_name in ((coco_dir, "coco"), (imagenet_dir, "imagenet")):
        if os.path.isdir(folder):
            for fname in sorted(os.listdir(folder)):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    rows.append({"image": fname, "dataset": ds_name})
    if not rows:
        raise FileNotFoundError(
            f"Manifest not found ({manifest_path}) and no images found in {coco_dir} or {imagenet_dir}. "
            "Run 'python download_dataset.py' first."
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2B resumable signal re-extraction across 10k benchmark shards")
    parser.add_argument("--manifest", default="src/data/manifest_10k.csv")
    parser.add_argument("--coco-dir", default="data/coco_val")
    parser.add_argument("--imagenet-dir", default="data/imagenet_val")
    parser.add_argument("--output-dir", default="results/phase2b_shards")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=20)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = load_or_scan_manifest(args.manifest, args.coco_dir, args.imagenet_dir)
    run_shard(
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        manifest_df=manifest,
        coco_dir=args.coco_dir,
        imagenet_dir=args.imagenet_dir,
        output_dir=args.output_dir,
        models=args.models,
        seed=args.seed,
    )
