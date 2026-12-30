"""
AFS-VFM Step 2 — Anticipatory Signal & Lead-Time Analysis (Phase 2B, 3M Rows)
=============================================================================
Evaluates all reference-free and reference-dependent internal signals across
`results/full_phase2b_signals_10k.csv` (3,000,000 rows, 10,000 images):
  1. Same-frame failure detection AUROC (frames 2..20) with image-level bootstrap CIs.
  2. Pre-failure anticipatory AUROC (predicting failure within next 1..3 frames
     strictly on pre-failure frames: frame < first_failure_frame).
  3. Measured lead time (delta_t in frames and severity_pct), reporting positive,
     zero, and negative lead times honestly per model and per degradation.
  4. Per-frame signal trajectory curves (frames 1..20) for Figure 3.
"""

import argparse
import json
import os
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


# Signal definitions: (column, higher_is_healthier, is_reference_free, applicable_models)
SIGNAL_SPECS: List[Tuple[str, bool, bool, Tuple[str, ...]]] = [
    ("ref_free_top1_confidence", True, True, ("dinov2", "clip", "detr")),
    ("ref_free_logit_margin", True, True, ("dinov2", "clip")),
    ("ref_free_attention_entropy", False, True, ("dinov2", "clip")),
    ("ref_free_detr_objectness", True, True, ("detr",)),
    ("ref_free_detr_num_detections", True, True, ("detr",)),
    ("ref_dep_cosine_sim", True, False, ("dinov2", "clip", "detr")),
    ("ref_dep_l2_distance", False, False, ("dinov2", "clip", "detr")),
    ("ref_dep_top5_overlap", True, False, ("dinov2", "clip", "detr")),
]


def _bootstrap_auc_over_images(
    image_ids: np.ndarray,
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_boot: int = 200,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute point AUROC and 95% CI by resampling unique image IDs."""
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return float("nan"), float("nan"), float("nan")
    point_auc = float(roc_auc_score(y_true, y_score))
    rng = np.random.default_rng(seed)

    # Map each unique image to its slice indices for fast bootstrap
    unique_imgs, inverse = np.unique(image_ids, return_inverse=True)
    order = np.argsort(inverse, kind="mergesort")
    sorted_y = y_true[order]
    sorted_s = y_score[order]
    counts = np.bincount(inverse)
    starts = np.zeros(len(unique_imgs), dtype=np.int64)
    starts[1:] = np.cumsum(counts[:-1])

    # Group into fast per-image slices
    img_slices = [slice(starts[i], starts[i] + counts[i]) for i in range(len(unique_imgs))]
    n_imgs = len(unique_imgs)

    boot_aucs = []
    for _ in range(n_boot):
        chosen = rng.integers(0, n_imgs, size=n_imgs)
        yb = np.concatenate([sorted_y[img_slices[idx]] for idx in chosen])
        sb = np.concatenate([sorted_s[img_slices[idx]] for idx in chosen])
        if yb.min() == yb.max():
            continue
        boot_aucs.append(float(roc_auc_score(yb, sb)))

    if not boot_aucs:
        rounded = round(point_auc, 4)
        return rounded, rounded, rounded
    ci_low, ci_high = np.percentile(boot_aucs, [2.5, 97.5])
    return round(point_auc, 4), round(float(ci_low), 4), round(float(ci_high), 4)


def _bootstrap_mean_ci(
    image_ids: np.ndarray,
    values: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute mean and 95% CI by resampling unique image IDs."""
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError(f"n_boot must be an integer >= 1, got {n_boot!r}")
    vals = np.asarray(values, dtype=np.float64)
    finite_mask = np.isfinite(vals)
    if not finite_mask.any():
        return float("nan"), float("nan"), float("nan")
    # Average per image first so each image has equal weight, then bootstrap images
    df_tmp = pd.DataFrame({"img": np.asarray(image_ids)[finite_mask], "val": vals[finite_mask]})
    img_means = df_tmp.groupby("img", sort=False)["val"].mean().to_numpy(dtype=np.float64)
    point = float(np.mean(img_means))
    rng = np.random.default_rng(seed)
    n = len(img_means)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = img_means[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return round(point, 4), round(float(ci_low), 4), round(float(ci_high), 4)


def run_step2_analysis(
    input_csv: str = "results/full_phase2b_signals_10k.csv",
    output_dir: str = "results",
    n_boot_auc: int = 100,
    n_boot_lt: int = 500,
) -> Dict[str, Any]:
    """Run Step 2 anticipatory signal AUROC, lead-time, and trajectory analysis."""
    if not input_csv or not os.path.isfile(input_csv):
        raise FileNotFoundError(f"Phase 2B merged CSV not found: {input_csv}")
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(input_csv, low_memory=False)

    # Sort deterministically
    df = df.sort_values(["model", "dataset", "image", "degradation", "frame"]).reset_index(drop=True)

    # Pre-compute imminent failure target on pre-failure frames: failure in [frame+1, frame+3]
    fff = df["first_failure_frame"]
    pre_fail_mask = (~df["survived"]) & fff.notna() & (df["frame"] < fff)
    imminent_1to3 = ((fff - df["frame"]) >= 1) & ((fff - df["frame"]) <= 3)

    auroc_rows: List[Dict[str, Any]] = []
    for model in ("dinov2", "clip", "detr"):
        m_df = df[df["model"] == model]
        # Same-frame evaluation uses frames 2..20 (frame 1 is always baseline divergence=False)
        sf_df = m_df[m_df["frame"] >= 2]
        # Pre-failure anticipatory evaluation uses strictly pre-failure frames
        pf_df = m_df[pre_fail_mask.loc[m_df.index]]
        pf_target = imminent_1to3.loc[pf_df.index].astype(int).to_numpy()

        for col, higher_healthy, is_ref_free, app_models in SIGNAL_SPECS:
            if model not in app_models:
                continue

            # 1) Same-frame detection AUROC
            sf_vals = pd.to_numeric(sf_df[col], errors="coerce").to_numpy(dtype=np.float64)
            sf_valid = np.isfinite(sf_vals)
            sf_y = sf_df["prediction_divergence"].astype(int).to_numpy()[sf_valid]
            sf_imgs = sf_df["image"].to_numpy()[sf_valid]
            sf_raw = sf_vals[sf_valid]
            sf_score = -sf_raw if higher_healthy else sf_raw

            # Check actual direction empirically so entropy direction is never inverted
            raw_auc = float(roc_auc_score(sf_y, sf_score))
            if raw_auc < 0.5:
                sf_score = -sf_score
                direction = "higher_is_failure" if higher_healthy else "lower_is_failure"
                sign = -1.0
            else:
                direction = "lower_is_failure" if higher_healthy else "higher_is_failure"
                sign = 1.0

            sf_auc, sf_lo, sf_hi = _bootstrap_auc_over_images(sf_imgs, sf_y, sf_score, n_boot=n_boot_auc)

            # 2) Pre-failure anticipatory AUROC (predicting failure within next 1..3 frames)
            pf_vals = pd.to_numeric(pf_df[col], errors="coerce").to_numpy(dtype=np.float64)
            pf_valid = np.isfinite(pf_vals)
            pf_y = pf_target[pf_valid]
            pf_imgs = pf_df["image"].to_numpy()[pf_valid]
            pf_raw = pf_vals[pf_valid]
            pf_base = -pf_raw if higher_healthy else pf_raw
            pf_score = sign * pf_base

            if len(np.unique(pf_y)) > 1:
                pf_auc, pf_lo, pf_hi = _bootstrap_auc_over_images(pf_imgs, pf_y, pf_score, n_boot=n_boot_auc)
            else:
                pf_auc, pf_lo, pf_hi = float("nan"), float("nan"), float("nan")

            auroc_rows.append({
                "model": model,
                "signal": col,
                "signal_type": "reference_free" if is_ref_free else "reference_dependent",
                "direction": direction,
                "same_frame_auroc": sf_auc,
                "same_frame_ci_low": sf_lo,
                "same_frame_ci_high": sf_hi,
                "prefail_1to3_auroc": pf_auc,
                "prefail_ci_low": pf_lo,
                "prefail_ci_high": pf_hi,
                "same_frame_n": int(len(sf_y)),
                "prefail_n": int(len(pf_y)),
            })

    auroc_df = pd.DataFrame(auroc_rows)
    auroc_csv = os.path.join(output_dir, "phase2b_signal_auroc.csv")
    auroc_df.to_csv(auroc_csv, index=False, encoding="utf-8")

    # Lead-time analysis using primary reference-free & reference-dependent signals
    # Calibration: 10th percentile of healthy Frame-1 values (or 90th if higher_is_failure)
    lead_signals = {
        "dinov2": [("ref_free_top1_confidence", True), ("ref_free_logit_margin", True), ("ref_dep_cosine_sim", True)],
        "clip": [("ref_free_top1_confidence", True), ("ref_free_logit_margin", True), ("ref_dep_cosine_sim", True)],
        "detr": [("ref_free_top1_confidence", True), ("ref_free_detr_objectness", True), ("ref_dep_cosine_sim", True)],
    }

    lead_rows: List[Dict[str, Any]] = []
    for model in ("dinov2", "clip", "detr"):
        m_df = df[df["model"] == model]
        f1_df = m_df[m_df["frame"] == 1]

        for sig_col, higher_healthy in lead_signals[model]:
            clean_vals = pd.to_numeric(f1_df[sig_col], errors="coerce").dropna().to_numpy(dtype=np.float64)
            # For cosine_sim (1.0 at frame 1), use 0.90 fixed healthy drop threshold; for others use 10th percentile of clean frame 1
            if sig_col == "ref_dep_cosine_sim":
                thr = 0.90
            else:
                thr = float(np.percentile(clean_vals, 10.0))

            # Evaluate on failing trajectories (frame >= 2)
            fail_df = m_df[(~m_df["survived"]) & (m_df["frame"] >= 2)].copy()
            vals = pd.to_numeric(fail_df[sig_col], errors="coerce")
            fail_df["triggered"] = vals <= thr if higher_healthy else vals >= thr

            # First triggered frame per failing trajectory
            trig_df = fail_df[fail_df["triggered"]]
            first_trig = trig_df.groupby(["image", "degradation"], sort=False).first()[["frame", "severity_pct"]]
            first_trig = first_trig.rename(columns={"frame": "t_signal", "severity_pct": "s_signal"})

            traj_base = (
                fail_df.groupby(["image", "degradation"], sort=False)
                .first()[["first_failure_frame"]]
                .rename(columns={"first_failure_frame": "t_fail"})
            )
            # Severity at t_fail: (t_fail - 1) * (100 / 19)
            traj_base["s_fail"] = np.round((traj_base["t_fail"] - 1.0) * (100.0 / 19.0))
            joined = traj_base.join(first_trig, how="left")

            available_degs = set(joined.index.get_level_values("degradation")) if len(joined) else set()
            for deg in ["ALL"] + sorted(m_df["degradation"].unique().tolist()):
                if deg != "ALL" and deg not in available_degs:
                    continue
                sub_j = joined if deg == "ALL" else joined.xs(deg, level="degradation")
                n_fail_traj = int(len(sub_j))
                valid_j = sub_j.dropna(subset=["t_signal"])
                n_trig = int(len(valid_j))
                if n_trig == 0:
                    continue
                dt_frames = (valid_j["t_fail"] - valid_j["t_signal"]).to_numpy(dtype=np.float64)
                dt_sev = (valid_j["s_fail"] - valid_j["s_signal"]).to_numpy(dtype=np.float64)
                imgs_j = valid_j.index.get_level_values("image").to_numpy() if deg == "ALL" else valid_j.index.to_numpy()

                mean_f, lo_f, hi_f = _bootstrap_mean_ci(imgs_j, dt_frames, n_boot=n_boot_lt)
                mean_s, lo_s, hi_s = _bootstrap_mean_ci(imgs_j, dt_sev, n_boot=n_boot_lt)

                lead_rows.append({
                    "model": model,
                    "signal": sig_col,
                    "degradation": deg,
                    "threshold_used": round(thr, 4),
                    "failing_trajectories": n_fail_traj,
                    "triggered_trajectories": n_trig,
                    "pct_triggered": round(100.0 * n_trig / max(1, n_fail_traj), 2),
                    "mean_lead_frames": mean_f,
                    "ci_low_frames": lo_f,
                    "ci_high_frames": hi_f,
                    "median_lead_frames": round(float(np.median(dt_frames)), 2),
                    "mean_lead_severity_pct": mean_s,
                    "ci_low_sev": lo_s,
                    "ci_high_sev": hi_s,
                    "pct_early_gt0": round(float((dt_frames > 0).mean() * 100.0), 2),
                    "pct_exact_0": round(float((dt_frames == 0).mean() * 100.0), 2),
                    "pct_late_lt0": round(float((dt_frames < 0).mean() * 100.0), 2),
                })

    lead_df = pd.DataFrame(lead_rows)
    lead_csv = os.path.join(output_dir, "phase2b_lead_time.csv")
    lead_df.to_csv(lead_csv, index=False, encoding="utf-8")

    # Per-frame signal trajectories (frames 1..20) for Angel's Figure 3
    traj_cols = [
        "ref_free_top1_confidence",
        "ref_free_logit_margin",
        "ref_free_attention_entropy",
        "ref_free_detr_objectness",
        "ref_dep_cosine_sim",
        "ref_dep_l2_distance",
        "prediction_divergence",
    ]
    traj_summary = (
        df.groupby(["model", "degradation", "frame", "severity_pct"], as_index=False)[traj_cols]
        .agg(["mean", "std"])
    )
    # Flatten multi-index columns cleanly
    traj_summary.columns = [
        "_".join(c).strip("_") if isinstance(c, tuple) else c
        for c in traj_summary.columns
    ]
    traj_csv = os.path.join(output_dir, "phase2b_signal_trajectories.csv")
    traj_summary.to_csv(traj_csv, index=False, encoding="utf-8")

    summary = {
        "auroc_csv": auroc_csv,
        "lead_time_csv": lead_csv,
        "trajectories_csv": traj_csv,
        "auroc_highlights": auroc_df.to_dict(orient="records"),
        "lead_time_all_degradations": lead_df[lead_df["degradation"] == "ALL"].to_dict(orient="records"),
    }
    summary_json = os.path.join(output_dir, "phase2b_step2_summary.json")
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Step 2 anticipatory signal & lead-time analysis")
    parser.add_argument("--input", default="results/full_phase2b_signals_10k.csv")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    res = run_step2_analysis(args.input, args.output_dir)
    print("AUROC TABLE:")
    print(pd.DataFrame(res["auroc_highlights"]).to_string(index=False))
    print("\nLEAD TIME (ALL DEGRADATIONS):")
    print(pd.DataFrame(res["lead_time_all_degradations"]).to_string(index=False))
