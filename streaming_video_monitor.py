"""
AFS-VFM Real-Time Streaming Video Early Warning Monitor
=======================================================
Runs a Vision Foundation Model (DINOv2, CLIP, or DETR) frame-by-frame on a
stored `.mp4` video (or progressive image sequence) while your trained
Reference-Free Early Warning predictor monitors internal signals in real time.

Outputs (saved to `--output-dir`, default `results/demo`):
  1. `annotated_demo.mp4` — Playable video with live [OK / WARNING / CRITICAL] HUD
  2. `streaming_warning_strip.png` — Key-frame strip for publication/presentation
  3. `streaming_demo_log.csv` — Per-frame predictions, probabilities, and timings
  4. `streaming_latency.json` — Hardware, batch_size=1 VFM vs. Monitor latency & overhead
"""

import argparse
import json
import os
import platform
import time
from collections import deque
from typing import Dict, List, Any, Optional, Tuple

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.degradation.compound import CompoundDegradation
from src.degradation.degradation import DegradationPipeline
from src.models.model_loader import VisionModelLoader
from src.models.signal_extractor import SignalExtractor
from evaluate_generalization import resolve_model_artifact
from run_step3_train_early_warning import CausalEarlyWarningGRU, REF_FREE_FEATURES


# Calibrated 10% FAR (WARNING) and 1% FAR (CRITICAL) thresholds from Step 3 benchmark
CALIBRATED_THRESHOLDS: Dict[str, Tuple[float, float]] = {
    "dinov2": (0.638, 0.760),
    "clip": (0.628, 0.745),
    "detr": (0.575, 0.757),
}

CLIP_CANDIDATE_LABELS = [
    "a car", "a truck", "a bus", "a person", "a bicycle",
    "a traffic light", "a street sign", "a road", "a dog", "a tree",
    "a building", "a motorcycle", "a van", "a crosswalk", "a bridge",
]


class OnlineCausalFeatureState:
    """Computes the exact 16 Reference-Free causal features frame-by-frame in O(1)."""

    def __init__(self) -> None:
        self.conf_hist: deque = deque(maxlen=3)
        self.margin_hist: deque = deque(maxlen=3)
        self.ent_hist: deque = deque(maxlen=3)
        self.det_hist: deque = deque(maxlen=3)
        self.d_conf_hist: deque = deque(maxlen=2)
        self.d_margin_hist: deque = deque(maxlen=2)
        self.peak_conf: float = 0.0
        self.peak_margin: float = -1e9

    def update(self, sig: Dict[str, Any], model_name: str) -> np.ndarray:
        conf = float(np.clip(sig.get("top1_confidence", sig.get("top_detection_confidence", 0.5)) or 0.5, 0.0, 1.0))
        if model_name == "detr":
            margin = float(sig.get("objectness_score", 0.0) or 0.0)
        else:
            margin = float(sig.get("logit_margin", 0.0) or 0.0)
        ent = float(sig.get("attention_entropy", sig.get("prediction_entropy", 0.0)) or 0.0)
        det_num = float(max(0, sig.get("num_detections_above_threshold", 0) or 0))

        self.peak_conf = max(self.peak_conf, conf)
        self.peak_margin = max(self.peak_margin, margin)

        d_conf = conf - self.conf_hist[-1] if len(self.conf_hist) >= 1 else 0.0
        d_margin = margin - self.margin_hist[-1] if len(self.margin_hist) >= 1 else 0.0
        d_ent = ent - self.ent_hist[-1] if len(self.ent_hist) >= 1 else 0.0
        d_det = det_num - self.det_hist[-1] if len(self.det_hist) >= 1 else 0.0

        a_conf = d_conf - self.d_conf_hist[-1] if len(self.d_conf_hist) >= 1 else 0.0
        a_margin = d_margin - self.d_margin_hist[-1] if len(self.d_margin_hist) >= 1 else 0.0

        self.conf_hist.append(conf)
        self.margin_hist.append(margin)
        self.ent_hist.append(ent)
        self.det_hist.append(det_num)
        self.d_conf_hist.append(d_conf)
        self.d_margin_hist.append(d_margin)

        feat = np.array([
            conf,
            margin,
            ent,
            det_num,
            d_conf,
            d_margin,
            d_ent,
            d_det,
            a_conf,
            a_margin,
            float(np.mean(self.conf_hist)),
            float(np.std(self.conf_hist)) if len(self.conf_hist) > 1 else 0.0,
            float(np.mean(self.margin_hist)),
            float(np.mean(self.ent_hist)),
            self.peak_conf - conf,
            self.peak_margin - margin,
        ], dtype=np.float64)
        return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)


def _draw_hud(
    frame_rgb: np.ndarray,
    frame_idx: int,
    total_frames: int,
    status: str,
    prob: float,
    pred: str,
    vfm_ms: float,
    mon_ms: float,
) -> np.ndarray:
    """Overlay clean telemetry HUD onto an RGB frame and return BGR for OpenCV video."""
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    colors = {
        "OK": (60, 180, 75),
        "WARNING": (0, 190, 255),
        "CRITICAL": (40, 40, 235),
    }
    badge_color = colors.get(status, (200, 200, 200))

    overlay = bgr.copy()
    cv2.rectangle(overlay, (12, 12), (min(w - 12, 540), 118), (15, 18, 24), -1)
    bgr = cv2.addWeighted(overlay, 0.72, bgr, 0.28, 0)
    cv2.rectangle(bgr, (12, 12), (22, 118), badge_color, -1)

    cv2.putText(bgr, f"STATUS: {status}  |  FAIL RISK: {prob * 100:5.1f}%", (32, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, badge_color, 2, cv2.LINE_AA)
    cv2.putText(bgr, f"Frame {frame_idx}/{total_frames}  |  Pred: {pred[:28]}", (32, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(bgr, f"VFM: {vfm_ms:.1f} ms  |  Monitor: {mon_ms:.3f} ms", (32, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (190, 210, 230), 1, cv2.LINE_AA)
    return bgr


def _load_frames(
    video_path: Optional[str],
    image_path: Optional[str],
    max_frames: int,
    degrade: str,
    degrade_start_frac: float,
) -> Tuple[List[np.ndarray], float]:
    """Load RGB frames from MP4 video or generate progressive sequence from an image."""
    frames: List[np.ndarray] = []
    fps = 10.0

    if video_path and os.path.isfile(video_path):
        cap = cv2.VideoCapture(video_path)
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if src_fps and src_fps > 0:
            fps = min(30.0, float(src_fps))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        stride = max(1, total // max_frames) if total > max_frames else 1
        idx = 0
        while cap.isOpened() and len(frames) < max_frames:
            ret, bgr = cap.read()
            if not ret:
                break
            if idx % stride == 0:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            idx += 1
        cap.release()
    elif image_path and os.path.isfile(image_path):
        clean = np.asarray(Image.open(image_path).convert("RGB"))
        for _ in range(max_frames):
            frames.append(clean.copy())
    else:
        raise FileNotFoundError("Provide a valid --video or --image path.")

    if degrade and degrade.lower() != "none":
        n = len(frames)
        start_idx = int(n * np.clip(degrade_start_frac, 0.0, 0.9))
        for i in range(start_idx, n):
            sev = (i - start_idx + 1) / max(1, n - start_idx)
            if degrade in ("night_motion", "adverse_weather", "sensor_stress", "turbulent_flight"):
                frames[i] = CompoundDegradation.apply(frames[i], float(sev), degrade)
            else:
                pipe = DegradationPipeline(num_frames=2)
                frames[i] = pipe._TRANSFORMS[degrade](frames[i], float(sev))

    return frames, fps


def _save_warning_strip(
    frames_rgb: List[np.ndarray],
    log_df: pd.DataFrame,
    out_png: str,
) -> None:
    """Save a 6-panel publication-ready strip highlighting OK, WARNING, peak-risk, and failure frames."""
    n = len(frames_rgb)
    picks = {0, n - 1}
    warn_rows = log_df[log_df["status"].isin(["WARNING", "CRITICAL"])]
    if not warn_rows.empty:
        picks.add(int(warn_rows.index[0]))
    if not log_df.empty:
        picks.add(int(log_df["failure_prob"].idxmax()))
    div_rows = log_df[log_df["prediction_divergence"].astype(bool)]
    if not div_rows.empty:
        picks.add(int(div_rows.index[0]))
    for cand in np.linspace(0, n - 1, min(6, n), dtype=int).tolist():
        if len(picks) >= min(6, n):
            break
        picks.add(int(cand))
    indices = sorted(picks)[:6]
    fig, axes = plt.subplots(1, len(indices), figsize=(3.4 * len(indices), 3.6), dpi=180)
    if len(indices) == 1:
        axes = [axes]

    color_map = {"OK": "#2ca02c", "WARNING": "#ff9800", "CRITICAL": "#d62728"}
    for ax, idx in zip(axes, indices):
        row = log_df.iloc[idx]
        ax.imshow(frames_rgb[idx])
        st = str(row["status"])
        col = color_map.get(st, "#333333")
        ax.set_title(
            f"Frame {int(row['frame'])}: {st} ({row['failure_prob']*100:.0f}%)\n"
            f"Pred: {str(row['prediction'])[:18]}",
            fontsize=8.5,
            color=col,
            fontweight="bold",
        )
        for spine in ax.spines.values():
            spine.set_edgecolor(col)
            spine.set_linewidth(2.5)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def run_streaming_demo(
    vfm: str = "dinov2",
    video_path: Optional[str] = "data/demo_videos/day_street.mp4",
    image_path: Optional[str] = "data/sample_dog.jpg",
    models_dir: str = "src/earlywarning/models",
    output_dir: str = "results/demo",
    max_frames: int = 36,
    degrade: str = "night_motion",
    degrade_start: float = 0.35,
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)

    frames, fps = _load_frames(video_path, image_path, max_frames, degrade, degrade_start)
    loader = VisionModelLoader()
    model_obj, proc_obj = loader.load_model(vfm)
    if "dinov2" in vfm and hasattr(model_obj, "set_attn_implementation"):
        try:
            model_obj.set_attn_implementation("eager")
        except Exception:
            pass
    extractor = SignalExtractor(device=loader.device)

    bundle = joblib.load(resolve_model_artifact(f"{vfm}_ref_free_best.joblib", models_dir))
    clf = bundle["classifier"]
    warn_thr, crit_thr = CALIBRATED_THRESHOLDS[vfm]

    feat_state = OnlineCausalFeatureState()
    vfm_times: List[float] = []
    mon_times: List[float] = []
    logs: List[Dict[str, Any]] = []

    h, w = frames[0].shape[:2]
    mp4_out = os.path.join(output_dir, "annotated_demo.mp4")
    writer = cv2.VideoWriter(mp4_out, cv2.VideoWriter_fourcc(*"mp4v"), max(4.0, fps / 2.0), (w, h))

    baseline_pred = None
    first_warn_frame = None
    first_fail_frame = None

    for idx, frame_rgb in enumerate(frames, start=1):
        pil_img = Image.fromarray(frame_rgb)

        if loader.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        sig = extractor.extract(
            vfm, model_obj, proc_obj, pil_img,
            candidate_labels=CLIP_CANDIDATE_LABELS if vfm == "clip" else None,
        )
        if loader.device.type == "cuda":
            torch.cuda.synchronize()
        vfm_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        feat_vec = feat_state.update(sig, vfm).reshape(1, -1)
        prob = float(clf.predict_proba(feat_vec)[0, 1])
        mon_ms = (time.perf_counter() - t1) * 1000.0

        pred = str(sig.get("prediction", ""))
        if idx == 1:
            baseline_pred = pred
        diverged = bool(pred != baseline_pred)

        if prob >= crit_thr:
            status = "CRITICAL"
        elif prob >= warn_thr:
            status = "WARNING"
        else:
            status = "OK"

        if status in ("WARNING", "CRITICAL") and first_warn_frame is None:
            first_warn_frame = idx
        if diverged and first_fail_frame is None:
            first_fail_frame = idx

        vfm_times.append(vfm_ms)
        mon_times.append(mon_ms)
        logs.append({
            "frame": idx,
            "prediction": pred,
            "prediction_divergence": diverged,
            "failure_prob": round(prob, 4),
            "status": status,
            "vfm_ms": round(vfm_ms, 3),
            "monitor_ms": round(mon_ms, 4),
        })

        hud_bgr = _draw_hud(frame_rgb, idx, len(frames), status, prob, pred, vfm_ms, mon_ms)
        writer.write(hud_bgr)

    writer.release()

    log_df = pd.DataFrame(logs)
    log_csv = os.path.join(output_dir, "streaming_demo_log.csv")
    log_df.to_csv(log_csv, index=False)

    strip_png = os.path.join(output_dir, "streaming_warning_strip.png")
    _save_warning_strip(frames, log_df, strip_png)

    vfm_mean = float(np.mean(vfm_times))
    mon_mean = float(np.mean(mon_times))
    latency_summary = {
        "vfm": vfm,
        "device": str(loader.device),
        "cpu_platform": platform.processor() or platform.machine(),
        "batch_size": 1,
        "total_frames": len(frames),
        "degradation_applied": degrade,
        "first_warning_frame": first_warn_frame,
        "first_divergence_frame": first_fail_frame,
        "lead_time_frames": (first_fail_frame - first_warn_frame) if (first_fail_frame and first_warn_frame) else None,
        "vfm_mean_ms": round(vfm_mean, 3),
        "vfm_p95_ms": round(float(np.percentile(vfm_times, 95)), 3),
        "monitor_mean_ms": round(mon_mean, 4),
        "monitor_p95_ms": round(float(np.percentile(mon_times, 95)), 4),
        "monitor_overhead_pct": round(100.0 * mon_mean / max(1e-6, vfm_mean), 3),
    }
    lat_json = os.path.join(output_dir, "streaming_latency.json")
    with open(lat_json, "w", encoding="utf-8") as f:
        json.dump(latency_summary, f, indent=2)

    return latency_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-time streaming video early warning demo")
    parser.add_argument("--vfm", choices=("dinov2", "clip", "detr"), default="dinov2")
    parser.add_argument("--video", default="data/demo_videos/day_street.mp4")
    parser.add_argument("--image", default="data/sample_dog.jpg")
    parser.add_argument("--models-dir", default="src/earlywarning/models")
    parser.add_argument("--output-dir", default="results/demo")
    parser.add_argument("--max-frames", type=int, default=36)
    parser.add_argument("--degrade", default="night_motion")
    parser.add_argument("--degrade-start", type=float, default=0.35)
    args = parser.parse_args()

    res = run_streaming_demo(
        vfm=args.vfm,
        video_path=args.video,
        image_path=args.image,
        models_dir=args.models_dir,
        output_dir=args.output_dir,
        max_frames=args.max_frames,
        degrade=args.degrade,
        degrade_start=args.degrade_start,
    )
    print(json.dumps(res, indent=2))
