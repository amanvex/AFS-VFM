"""
AFS-VFM Zero-Shot Generalization & Stress-Test Evaluation
=========================================================
Evaluates trained reference-free early warning predictors with zero retraining across:
  1. Cross-Architecture & Scale Transfer:
     - DINOv2-Large (304M params) scored by DINOv2-Base predictor
     - SigLIP (pairwise sigmoid loss) scored by CLIP predictor
  2. Non-Linear Temporal Schedules & Compound Corruptions:
     - Exponential, Step Shock, and Oscillatory schedules
     - Night Motion and Adverse Weather compound corruptions
"""

import argparse
import glob
import os
import time
from typing import Dict, List, Tuple, Any, Optional

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, brier_score_loss

from src.degradation.degradation import DegradationPipeline
from src.models.model_loader import VisionModelLoader
from src.models.signal_extractor import SignalExtractor
from run_step3_train_early_warning import (
    CausalEarlyWarningGRU,
    REF_FREE_FEATURES,
    SEQ_LEN,
    bootstrap_auc_ci,
    build_causal_features,
    build_window_sequences,
    compute_ece,
    predict_gru_proba,
    prepare_strict_prefailure_subset,
    set_all_seeds,
)


DEGRADATIONS = ["blur", "occlusion", "lighting", "scale", "viewpoint"]
NUM_FRAMES = 20
CLIP_CANDIDATE_LABELS = [
    "a dog", "a cat", "a car", "a bicycle", "an airplane",
    "a clock", "fruit", "a person", "a coffee cup", "a traffic scene",
    "a bird", "a boat", "a horse", "a chair", "a bottle",
    "a bus", "a truck", "a train", "a flower", "a tree",
]

STRESS_CONFIGS = [
    ("blur", "exponential", {"gamma": 3.0}),
    ("lighting", "step_shock", {"shock_frame": 10, "pre_shock": 0.0, "post_shock": 0.85}),
    ("blur", "oscillatory", {"amplitude": 0.25, "frequency": 2.0}),
    ("night_motion", "linear", {}),
    ("adverse_weather", "linear", {}),
]


def sample_eval_manifest(
    manifest_path: str,
    coco_dir: str,
    imagenet_dir: str,
    num_images: int,
    seed: int = 42,
) -> pd.DataFrame:
    """Sample a balanced (COCO + ImageNet) subset of images present on disk."""
    if os.path.isfile(manifest_path):
        df = pd.read_csv(manifest_path, usecols=["image", "dataset"]).drop_duplicates()
    else:
        rows = []
        for folder, ds in ((coco_dir, "coco"), (imagenet_dir, "imagenet")):
            if os.path.isdir(folder):
                for fname in sorted(os.listdir(folder)):
                    if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                        rows.append({"image": fname, "dataset": ds})
        df = pd.DataFrame(rows)

    if df.empty or "dataset" not in df.columns:
        raise FileNotFoundError(
            f"No evaluation images found in '{coco_dir}' or '{imagenet_dir}' and manifest '{manifest_path}' is missing."
        )
    per_ds = max(1, num_images // 2)
    coco_sub = df[df["dataset"] == "coco"].sample(n=min(per_ds, (df["dataset"] == "coco").sum()), random_state=seed)
    img_sub = df[df["dataset"] == "imagenet"].sample(n=min(per_ds, (df["dataset"] == "imagenet").sum()), random_state=seed)
    return pd.concat([coco_sub, img_sub], ignore_index=True)


def resolve_model_artifact(filename: str, models_dir: str) -> str:
    """Locate a trained predictor artifact in models_dir or /kaggle/input."""
    if not filename or not isinstance(filename, str) or not filename.strip():
        raise ValueError(f"filename must be a non-empty string, got {filename!r}")
    direct = os.path.join(models_dir, filename)
    if os.path.isfile(direct):
        return direct
    if os.path.isdir("/kaggle/input"):
        matches = glob.glob(f"/kaggle/input/**/{filename}", recursive=True)
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Trained artifact '{filename}' not found in '{models_dir}' or '/kaggle/input'.")


def load_trained_predictors(
    source_vfm: str,
    models_dir: str,
    device: torch.device,
) -> Tuple[Any, Tuple[CausalEarlyWarningGRU, np.ndarray, np.ndarray, torch.device]]:
    """Load saved reference-free sklearn and Causal GRU predictors for a source VFM."""
    sklearn_path = resolve_model_artifact(f"{source_vfm}_ref_free_best.joblib", models_dir)
    gru_path = resolve_model_artifact(f"{source_vfm}_causal_gru.pt", models_dir)

    bundle = joblib.load(sklearn_path)
    if not isinstance(bundle, dict) or "classifier" not in bundle:
        raise ValueError(f"Invalid sklearn predictor bundle schema in {sklearn_path}")
    clf = bundle["classifier"]

    ckpt = torch.load(gru_path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or not {"mean", "std", "state_dict"}.issubset(ckpt.keys()):
        raise ValueError(f"Invalid GRU checkpoint schema in {gru_path}")
    gru_model = CausalEarlyWarningGRU(input_dim=len(ckpt["mean"].ravel()), hidden_dim=32).to(device)
    gru_model.load_state_dict(ckpt["state_dict"])
    gru_model.eval()
    return clf, (gru_model, ckpt["mean"], ckpt["std"], device)


def extract_trajectories_for_model(
    target_model: str,
    manifest_df: pd.DataFrame,
    coco_dir: str,
    imagenet_dir: str,
    configs: List[Tuple[str, str, Dict[str, Any]]],
) -> pd.DataFrame:
    """Run GPU inference and extract reference-free signals across given degradation configs."""
    if manifest_df is None or manifest_df.empty:
        raise ValueError("manifest_df cannot be None or empty")
    if not configs:
        raise ValueError("configs cannot be empty")
    loader = VisionModelLoader()
    model_obj, proc_obj = loader.load_model(target_model)
    if "dinov2" in target_model and hasattr(model_obj, "set_attn_implementation"):
        try:
            model_obj.set_attn_implementation("eager")
        except Exception:
            pass
    extractor = SignalExtractor(device=loader.device)

    rows: List[Dict[str, Any]] = []
    total_imgs = len(manifest_df)
    t_start = time.perf_counter()

    for idx, (_, img_row) in enumerate(manifest_df.iterrows(), start=1):
        img_name = img_row["image"]
        dataset = str(img_row["dataset"] or "").strip().lower()
        if dataset == "coco":
            base_dir = coco_dir
        elif dataset == "imagenet":
            base_dir = imagenet_dir
        else:
            raise ValueError(f"Unsupported dataset '{img_row['dataset']}'. Expected 'coco' or 'imagenet'.")
        img_path = os.path.join(base_dir, img_name)
        if not os.path.isfile(img_path):
            raise FileNotFoundError(f"Image not found: {img_path}")

        np_clean = np.asarray(Image.open(img_path).convert("RGB"))
        for deg_name, sched_name, sched_params in configs:
            pipeline = DegradationPipeline(
                num_frames=NUM_FRAMES, schedule=sched_name, schedule_params=sched_params
            )
            frames_np = pipeline.generate_sequence(np_clean, deg_name)
            severities = np.round(pipeline.last_severities * 100.0).astype(int)
            traj_tag = f"{deg_name}__{sched_name}"

            baseline_pred = None
            for f_idx in range(NUM_FRAMES):
                frame_pil = Image.fromarray(frames_np[f_idx])
                sig = extractor.extract(
                    target_model,
                    model_obj,
                    proc_obj,
                    frame_pil,
                    candidate_labels=CLIP_CANDIDATE_LABELS if target_model in ("clip", "siglip") else None,
                )
                pred = sig.get("prediction", "")
                if f_idx == 0:
                    baseline_pred = pred

                rows.append({
                    "image": img_name,
                    "dataset": dataset,
                    "degradation": traj_tag,
                    "schedule": sched_name,
                    "frame": f_idx + 1,
                    "severity_pct": int(severities[f_idx]),
                    "model": target_model,
                    "prediction": pred,
                    "prediction_divergence": bool(pred != baseline_pred),
                    "ref_free_top1_confidence": sig.get("top1_confidence", sig.get("top_detection_confidence", np.nan)),
                    "ref_free_logit_margin": sig.get("logit_margin", np.nan),
                    "ref_free_attention_entropy": sig.get("attention_entropy", sig.get("prediction_entropy", np.nan)),
                    "ref_free_detr_objectness": sig.get("objectness_score", np.nan),
                    "ref_free_detr_num_detections": sig.get("num_detections_above_threshold", 0),
                    "ref_dep_cosine_sim": np.nan,
                    "ref_dep_l2_distance": np.nan,
                    "ref_dep_top5_overlap": np.nan,
                })

        if idx == 1 or idx % 25 == 0 or idx == total_imgs:
            elapsed = time.perf_counter() - t_start
            eta_min = ((elapsed / idx) * (total_imgs - idx)) / 60.0
            print(f"  [{target_model}] {idx}/{total_imgs} images | elapsed {elapsed / 60.0:.1f}m | ETA {eta_min:.1f}m", flush=True)

    df = pd.DataFrame(rows)
    fail_f = df.loc[df["prediction_divergence"]].groupby(["image", "degradation"])["frame"].min()
    t_idx = pd.MultiIndex.from_frame(df[["image", "degradation"]])
    fff = t_idx.map(fail_f).to_series(index=df.index)
    df["first_failure_frame"] = fff.astype("float32")
    df["survived"] = fff.isna().astype(bool)
    return df


def score_zero_shot(
    df_raw: pd.DataFrame,
    source_vfm: str,
    models_dir: str,
    group_col: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Score extracted trajectories zero-shot using saved reference-free predictors."""
    if df_raw is None or df_raw.empty:
        return []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clf, (gru_model, g_mean, g_std, g_dev) = load_trained_predictors(source_vfm, models_dir, device)

    df_feat = build_causal_features(df_raw)
    df_sub = prepare_strict_prefailure_subset(df_feat, failure_mode="divergence").reset_index(drop=True)
    if df_sub.empty:
        return []

    seq_full = build_window_sequences(df_feat, seq_len=SEQ_LEN)
    key_idx = df_feat.set_index(["image", "degradation", "frame"]).index
    sub_keys = pd.MultiIndex.from_frame(df_sub[["image", "degradation", "frame"]])
    seq_sub = seq_full[key_idx.get_indexer(sub_keys)]

    X_rf = np.nan_to_num(df_sub[REF_FREE_FEATURES].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    p_sklearn = clf.predict_proba(X_rf)[:, 1]
    p_gru = predict_gru_proba(gru_model, seq_sub, g_mean, g_std, g_dev)
    p_conf = -df_sub["confidence"].to_numpy(dtype=np.float64)

    groups = [None] if group_col is None else sorted(df_sub[group_col].unique().tolist())
    results: List[Dict[str, Any]] = []

    for g_val in groups:
        mask = np.ones(len(df_sub), dtype=bool) if g_val is None else (df_sub[group_col] == g_val).to_numpy()
        y = df_sub.loc[mask, "target_imminent"].to_numpy()
        imgs = df_sub.loc[mask, "image"].to_numpy()
        if len(np.unique(y)) < 2:
            continue

        for pred_name, scores, is_prob in (
            ("ref_free_ml", p_sklearn[mask], True),
            ("causal_gru_gpu", p_gru[mask], True),
            ("baseline_raw_confidence", p_conf[mask], False),
        ):
            auc, lo, hi = bootstrap_auc_ci(imgs, y, scores, n_boot=150)
            pr_auc = round(float(average_precision_score(y, scores)), 4)
            results.append({
                "target_model": df_raw["model"].iloc[0],
                "source_predictor": source_vfm,
                "regime": g_val if g_val is not None else "all_degradations",
                "predictor": pred_name,
                "auroc": auc,
                "ci_low": lo,
                "ci_high": hi,
                "pr_auc": pr_auc,
                "brier": round(float(brier_score_loss(y, scores)), 4) if is_prob else None,
                "ece": compute_ece(y, scores) if is_prob else None,
                "n_prefail_rows": int(mask.sum()),
                "n_positives": int(y.sum()),
            })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot cross-model and non-linear schedule generalization evaluation")
    parser.add_argument("--mode", choices=("all", "models", "schedules"), default="all")
    parser.add_argument("--manifest", default="src/data/manifest_10k.csv")
    parser.add_argument("--coco-dir", default="data/coco_val")
    parser.add_argument("--imagenet-dir", default="data/imagenet_val")
    parser.add_argument("--models-dir", default="src/earlywarning/models")
    parser.add_argument("--output-dir", default="results/generalization")
    parser.add_argument("--num-model-images", type=int, default=500)
    parser.add_argument("--num-stress-images", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_all_seeds(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.mode in ("all", "models"):
        print("\n=== Cross-Architecture & Scale Transfer (DINOv2-Large & SigLIP) ===", flush=True)
        model_manifest = sample_eval_manifest(args.manifest, args.coco_dir, args.imagenet_dir, args.num_model_images, args.seed)
        linear_configs = [(d, "linear", {}) for d in DEGRADATIONS]
        transfer_rows: List[Dict[str, Any]] = []

        for target_m, source_vfm in (("dinov2_large", "dinov2"), ("siglip", "clip")):
            df_t = extract_trajectories_for_model(target_m, model_manifest, args.coco_dir, args.imagenet_dir, linear_configs)
            transfer_rows.extend(score_zero_shot(df_t, source_vfm, args.models_dir))

        out_model_csv = os.path.join(args.output_dir, "model_transfer_benchmark.csv")
        pd.DataFrame(transfer_rows).to_csv(out_model_csv, index=False)
        print(f"Saved cross-model transfer benchmark to {out_model_csv}", flush=True)

    if args.mode in ("all", "schedules"):
        print("\n=== Non-Linear Schedules & Compound Corruptions Stress Test ===", flush=True)
        stress_manifest = sample_eval_manifest(args.manifest, args.coco_dir, args.imagenet_dir, args.num_stress_images, args.seed + 1)
        stress_rows: List[Dict[str, Any]] = []

        for vfm in ("dinov2", "clip", "detr"):
            df_s = extract_trajectories_for_model(vfm, stress_manifest, args.coco_dir, args.imagenet_dir, STRESS_CONFIGS)
            stress_rows.extend(score_zero_shot(df_s, vfm, args.models_dir, group_col="degradation"))

        out_stress_csv = os.path.join(args.output_dir, "schedule_compound_transfer.csv")
        pd.DataFrame(stress_rows).to_csv(out_stress_csv, index=False)
        print(f"Saved schedule/compound generalization benchmark to {out_stress_csv}", flush=True)


if __name__ == "__main__":
    main()
