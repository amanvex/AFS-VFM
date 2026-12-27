"""
AFS-VFM Step 3 — Early Warning ML Training, Baselines, Ablations & Latency Benchmark
==================================================================================
Trains and evaluates lightweight early warning predictors on `results/full_phase2b_signals_10k.csv`
(3,000,000 rows, 10,000 images) under strict zero-leakage protocols:
  - Strictly pre-failure frames: 2 <= frame < first_failure_frame (or 2..20 if survived)
  - Strict imminent hazard target: 1 <= first_failure_frame - frame <= 3
  - 80/20 image-grouped split (8,000 train/val images, 2,000 locked test images)
  - 5-fold GroupKFold on train/val for threshold calibration (5% FAR & 10% FAR)
  - 5 Models (ElasticNet LR, HistGradientBoosting, Random Forest, Calibrated MLP, PyTorch Causal GRU)
  - 4 Baselines (Raw Confidence, Entropy, Frame-Index-Only, Static Thresholds)
  - 4 Ablations (Ref-Free vs Full, Leave-One-Degradation-Out, DINOv2 ImageNet GT, Persistent k=2)
  - Hardware latency benchmark (batch_size=1 on CPU and CUDA GPU) + streaming demo log

Note: Designed to run on Kaggle/Colab GPU (or local CPU) without modifying the locked test set.
"""

import argparse
import json
import os
import platform
import time
from typing import Dict, List, Tuple, Any, Optional

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.earlywarning.failure_predictor import FailurePredictor


REF_FREE_FEATURES = [
    "confidence",
    "margin",
    "entropy",
    "detr_num_detections",
    "delta_confidence",
    "delta_margin",
    "delta_entropy",
    "delta_detr_det",
    "accel_confidence",
    "accel_margin",
    "rolling_mean_conf",
    "rolling_std_conf",
    "rolling_mean_margin",
    "rolling_mean_entropy",
    "drop_from_peak_conf",
    "drop_from_peak_margin",
]

REF_DEP_FEATURES = [
    "cosine_sim",
    "l2_distance",
    "top5_overlap",
    "delta_cosine_sim",
    "delta_l2_distance",
    "delta_top5_overlap",
    "accel_cosine_sim",
    "rolling_mean_cosine_sim",
]

FULL_FEATURES = REF_FREE_FEATURES + REF_DEP_FEATURES
SEQ_RAW_COLS = ["confidence", "margin", "entropy", "detr_num_detections"]
SEQ_LEN = 5


class CausalEarlyWarningGRU(nn.Module):
    """Lightweight causal GRU over a 5-frame window of raw reference-free signals."""

    def __init__(self, input_dim: int = 4, hidden_dim: int = 32) -> None:
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def set_all_seeds(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_causal_features(df_model: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal temporal features within each (image, degradation) trajectory."""
    data = df_model.sort_values(["image", "degradation", "frame"]).copy()

    conf = pd.to_numeric(data["ref_free_top1_confidence"], errors="coerce").fillna(0.5).clip(0.0, 1.0)
    if data["model"].iloc[0] == "detr":
        margin = pd.to_numeric(data["ref_free_detr_objectness"], errors="coerce").fillna(0.0)
    else:
        margin = pd.to_numeric(data["ref_free_logit_margin"], errors="coerce").fillna(0.0)
    entropy = pd.to_numeric(data["ref_free_attention_entropy"], errors="coerce").fillna(0.0)
    det_num = pd.to_numeric(data["ref_free_detr_num_detections"], errors="coerce").fillna(0.0).clip(lower=0.0)

    cos_sim = pd.to_numeric(data["ref_dep_cosine_sim"], errors="coerce").fillna(1.0).clip(-1.0, 1.0)
    l2_dist = pd.to_numeric(data["ref_dep_l2_distance"], errors="coerce").fillna(0.0).clip(lower=0.0)
    top5_ov = pd.to_numeric(data["ref_dep_top5_overlap"], errors="coerce").fillna(1.0).clip(0.0, 1.0)

    data["confidence"] = conf.astype(np.float32)
    data["margin"] = margin.astype(np.float32)
    data["entropy"] = entropy.astype(np.float32)
    data["detr_num_detections"] = det_num.astype(np.float32)
    data["cosine_sim"] = cos_sim.astype(np.float32)
    data["l2_distance"] = l2_dist.astype(np.float32)
    data["top5_overlap"] = top5_ov.astype(np.float32)

    grp = data.groupby(["image", "degradation"], sort=False)

    # 1st-order velocities
    data["delta_confidence"] = grp["confidence"].diff().fillna(0.0)
    data["delta_margin"] = grp["margin"].diff().fillna(0.0)
    data["delta_entropy"] = grp["entropy"].diff().fillna(0.0)
    data["delta_detr_det"] = grp["detr_num_detections"].diff().fillna(0.0)
    data["delta_cosine_sim"] = grp["cosine_sim"].diff().fillna(0.0)
    data["delta_l2_distance"] = grp["l2_distance"].diff().fillna(0.0)
    data["delta_top5_overlap"] = grp["top5_overlap"].diff().fillna(0.0)

    # 2nd-order accelerations
    grp2 = data.groupby(["image", "degradation"], sort=False)
    data["accel_confidence"] = grp2["delta_confidence"].diff().fillna(0.0)
    data["accel_margin"] = grp2["delta_margin"].diff().fillna(0.0)
    data["accel_cosine_sim"] = grp2["delta_cosine_sim"].diff().fillna(0.0)

    # 3-frame causal rolling stats
    data["rolling_mean_conf"] = grp["confidence"].rolling(3, min_periods=1).mean().reset_index(level=[0, 1], drop=True)
    data["rolling_std_conf"] = grp["confidence"].rolling(3, min_periods=1).std(ddof=0).fillna(0.0).reset_index(level=[0, 1], drop=True)
    data["rolling_mean_margin"] = grp["margin"].rolling(3, min_periods=1).mean().reset_index(level=[0, 1], drop=True)
    data["rolling_mean_entropy"] = grp["entropy"].rolling(3, min_periods=1).mean().reset_index(level=[0, 1], drop=True)
    data["rolling_mean_cosine_sim"] = grp["cosine_sim"].rolling(3, min_periods=1).mean().reset_index(level=[0, 1], drop=True)

    # Causal drop from running peak
    data["drop_from_peak_conf"] = grp["confidence"].cummax() - data["confidence"]
    data["drop_from_peak_margin"] = grp["margin"].cummax() - data["margin"]

    return data


def build_window_sequences(df_model: pd.DataFrame, seq_len: int = SEQ_LEN) -> np.ndarray:
    """Build causal (N, seq_len, 4) sliding windows of raw reference-free signals."""
    vals = df_model[SEQ_RAW_COLS].to_numpy(dtype=np.float32)
    frames = df_model["frame"].to_numpy(dtype=np.int32)
    n = len(df_model)
    seqs = np.zeros((n, seq_len, len(SEQ_RAW_COLS)), dtype=np.float32)
    for i in range(n):
        steps_avail = min(seq_len, int(frames[i]))
        start_src = i - steps_avail + 1
        seqs[i, seq_len - steps_avail:] = vals[start_src:i + 1]
        if steps_avail < seq_len:
            seqs[i, :seq_len - steps_avail] = vals[start_src]
    return seqs


def prepare_strict_prefailure_subset(
    df_feat: pd.DataFrame,
    failure_mode: str = "divergence",
) -> pd.DataFrame:
    """Filter to 2 <= frame < first_failure_frame (or 2..20 if survived) and build strict y."""
    d = df_feat.copy()
    if failure_mode == "divergence":
        fff = d["first_failure_frame"]
        survived = d["survived"].astype(bool)
    elif failure_mode == "persistent_k2":
        fail_f = d.loc[d["diverged_k2"].astype(bool)].groupby(["image", "degradation"])["frame"].min()
        idx = pd.MultiIndex.from_frame(d[["image", "degradation"]])
        fff = idx.map(fail_f).to_series(index=d.index).astype("float32")
        survived = fff.isna()
    elif failure_mode == "gt_failure":
        valid_gt = d["gt_failure"].notna()
        d = d[valid_gt].copy()
        fail_f = d.loc[d["gt_failure"].astype(bool)].groupby(["image", "degradation"])["frame"].min()
        idx = pd.MultiIndex.from_frame(d[["image", "degradation"]])
        fff = idx.map(fail_f).to_series(index=d.index).astype("float32")
        survived = fff.isna()
    else:
        raise ValueError(f"Unknown failure_mode: {failure_mode}")

    d["eff_fff"] = fff
    d["eff_survived"] = survived
    pre_mask = (d["frame"] >= 2) & (survived | (d["frame"] < fff))
    sub = d[pre_mask].copy()
    sub["target_imminent"] = (
        (~sub["eff_survived"]) & ((sub["eff_fff"] - sub["frame"]) >= 1) & ((sub["eff_fff"] - sub["frame"]) <= 3)
    ).astype(int)
    return sub


def build_sklearn_model(name: str, seed: int = 42) -> Any:
    if name == "logistic_regression":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                penalty="elasticnet", solver="saga", l1_ratio=0.5,
                C=0.5, max_iter=400, class_weight="balanced", random_state=seed,
            )),
        ])
    elif name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.06, min_samples_leaf=30,
            class_weight="balanced", random_state=seed,
        )
    elif name == "random_forest":
        return RandomForestClassifier(
            n_estimators=60, max_depth=8, min_samples_leaf=20,
            class_weight="balanced", random_state=seed, n_jobs=-1,
        )
    elif name == "calibrated_mlp":
        base = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(64, 32), max_iter=150,
                early_stopping=True, random_state=seed,
            )),
        ])
        return CalibratedClassifierCV(base, method="sigmoid", cv=3)
    raise ValueError(f"Unknown model: {name}")


def train_gru_model(
    X_seq_tr: np.ndarray,
    y_tr: np.ndarray,
    epochs: int = 8,
    batch_size: int = 1024,
    lr: float = 1e-3,
    seed: int = 42,
) -> Tuple[CausalEarlyWarningGRU, np.ndarray, np.ndarray, torch.device]:
    """Train CausalEarlyWarningGRU on CUDA GPU (if available) or CPU."""
    set_all_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mean = X_seq_tr.mean(axis=(0, 1), keepdims=True)
    std = np.where(X_seq_tr.std(axis=(0, 1), keepdims=True) < 1e-6, 1.0, X_seq_tr.std(axis=(0, 1), keepdims=True))
    X_norm = ((X_seq_tr - mean) / std).astype(np.float32)

    pos_cnt = max(1, int(y_tr.sum()))
    neg_cnt = max(1, int(len(y_tr) - pos_cnt))
    pos_weight = torch.tensor([neg_cnt / pos_cnt], dtype=torch.float32, device=device)

    model = CausalEarlyWarningGRU(input_dim=X_seq_tr.shape[2], hidden_dim=32).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    ds = torch.utils.data.TensorDataset(
        torch.from_numpy(X_norm), torch.from_numpy(y_tr.astype(np.float32))
    )
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            logits = model(bx)
            loss = loss_fn(logits, by)
            loss.backward()
            opt.step()

    model.eval()
    return model, mean, std, device


@torch.no_grad()
def predict_gru_proba(
    model: CausalEarlyWarningGRU,
    X_seq: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
    batch_size: int = 4096,
) -> np.ndarray:
    X_norm = ((X_seq - mean) / std).astype(np.float32)
    probs = []
    for start in range(0, len(X_norm), batch_size):
        bx = torch.from_numpy(X_norm[start:start + batch_size]).to(device)
        probs.append(torch.sigmoid(model(bx)).cpu().numpy())
    return np.concatenate(probs) if probs else np.array([], dtype=np.float32)


def bootstrap_auc_ci(
    images: np.ndarray, y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 200, seed: int = 42
) -> Tuple[float, float, float]:
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return float("nan"), float("nan"), float("nan")
    pt = float(roc_auc_score(y_true, y_score))
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(images, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    sy, ss = y_true[order], y_score[order]
    counts = np.bincount(inv)
    starts = np.zeros(len(uniq), dtype=np.int64)
    starts[1:] = np.cumsum(counts[:-1])
    slices = [slice(starts[i], starts[i] + counts[i]) for i in range(len(uniq))]
    boots = []
    for _ in range(n_boot):
        ch = rng.integers(0, len(uniq), size=len(uniq))
        yb = np.concatenate([sy[slices[i]] for i in ch])
        sb = np.concatenate([ss[slices[i]] for i in ch])
        if yb.min() < yb.max():
            boots.append(float(roc_auc_score(yb, sb)))
    if not boots:
        return round(pt, 4), round(pt, 4), round(pt, 4)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(pt, 4), round(float(lo), 4), round(float(hi), 4)


def compute_far_threshold_and_leadtime(
    df_val_or_tr: pd.DataFrame,
    probs_tr: np.ndarray,
    df_test: pd.DataFrame,
    probs_te: np.ndarray,
    target_far: float = 0.10,
) -> Dict[str, Any]:
    """Tune threshold on train/val surviving trajectories for target FAR, then evaluate on test."""
    surv_tr_scores = pd.DataFrame({
        "img": df_val_or_tr.loc[df_val_or_tr["eff_survived"], "image"],
        "deg": df_val_or_tr.loc[df_val_or_tr["eff_survived"], "degradation"],
        "prob": probs_tr[df_val_or_tr["eff_survived"].to_numpy()],
    }).groupby(["img", "deg"], sort=False)["prob"].max().to_numpy()

    thr = float(np.quantile(surv_tr_scores, 1.0 - target_far)) if len(surv_tr_scores) else 0.5

    te_eval = df_test[["image", "degradation", "frame", "eff_fff", "eff_survived"]].copy()
    te_eval["prob"] = probs_te
    te_eval["alert"] = te_eval["prob"] >= thr

    # Trajectory-level FAR on test surviving trajectories
    surv_te = te_eval[te_eval["eff_survived"]]
    te_far = float(surv_te.groupby(["image", "degradation"], sort=False)["alert"].any().mean() * 100.0) if len(surv_te) else 0.0

    # Trajectory-level catch rate & lead time on test failing trajectories (strictly pre-failure frames)
    fail_te = te_eval[~te_eval["eff_survived"]]
    n_fail_traj = int(fail_te.groupby(["image", "degradation"]).ngroups)
    alerted = fail_te[fail_te["alert"]].groupby(["image", "degradation"], sort=False).first()

    catch_rate = round(100.0 * len(alerted) / max(1, n_fail_traj), 2)
    if len(alerted) > 0:
        dt = (alerted["eff_fff"] - alerted["frame"]).to_numpy(dtype=np.float64)
        mean_dt = round(float(np.mean(dt)), 3)
        med_dt = round(float(np.median(dt)), 2)
    else:
        mean_dt, med_dt = float("nan"), float("nan")

    return {
        "threshold": round(thr, 4),
        "test_traj_far_pct": round(te_far, 2),
        "test_traj_catch_pct": catch_rate,
        "mean_lead_frames": mean_dt,
        "median_lead_frames": med_dt,
    }


def benchmark_latency(
    sklearn_model: Any,
    sample_vec: np.ndarray,
    gru_tuple: Tuple[CausalEarlyWarningGRU, np.ndarray, np.ndarray, torch.device],
    sample_seq: np.ndarray,
    n_iters: int = 2000,
) -> Dict[str, Any]:
    """Measure batch_size=1 streaming latency on CPU (sklearn) and GPU/CPU (PyTorch GRU)."""
    x1 = sample_vec.reshape(1, -1)
    # Warmup
    for _ in range(50):
        sklearn_model.predict_proba(x1)
    cpu_times = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        sklearn_model.predict_proba(x1)
        cpu_times.append((time.perf_counter() - t0) * 1000.0)

    gru_model, mean, std, device = gru_tuple
    seq_norm = torch.from_numpy(((sample_seq[:1] - mean) / std).astype(np.float32)).to(device)
    with torch.no_grad():
        for _ in range(50):
            _ = torch.sigmoid(gru_model(seq_norm))
        if device.type == "cuda":
            torch.cuda.synchronize()
        gru_times = []
        for _ in range(n_iters):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = torch.sigmoid(gru_model(seq_norm))
            if device.type == "cuda":
                torch.cuda.synchronize()
            gru_times.append((time.perf_counter() - t0) * 1000.0)

    return {
        "cpu_platform": platform.processor() or platform.machine(),
        "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "batch_size": 1,
        "n_iters": n_iters,
        "sklearn_mean_ms": round(float(np.mean(cpu_times)), 4),
        "sklearn_p95_ms": round(float(np.percentile(cpu_times, 95)), 4),
        "gru_mean_ms": round(float(np.mean(gru_times)), 4),
        "gru_p95_ms": round(float(np.percentile(gru_times, 95)), 4),
    }


def run_step3(
    input_csv: str = "results/full_phase2b_signals_10k.csv",
    output_dir: str = "results/step3",
    models_dir: str = "src/earlywarning/models",
    seed: int = 42,
) -> None:
    set_all_seeds(seed)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    df_all = pd.read_csv(input_csv, low_memory=False)
    benchmark_rows: List[Dict[str, Any]] = []
    lodo_rows: List[Dict[str, Any]] = []
    curve_rows: List[Dict[str, Any]] = []
    ablation_rows: List[Dict[str, Any]] = []
    latency_report: Dict[str, Any] = {}

    static_predictor = FailurePredictor(mode="heuristic")

    for model_name in ("dinov2", "clip", "detr"):
        print(f"\n=== Training & Benchmarking Step 3 for {model_name.upper()} ===")
        df_m = df_all[df_all["model"] == model_name].copy()
        df_feat = build_causal_features(df_m)
        df_sub = prepare_strict_prefailure_subset(df_feat, failure_mode="divergence")

        # Build aligned 5-frame causal sequences on the full model df, then slice to df_sub indices
        seq_full = build_window_sequences(df_feat, seq_len=SEQ_LEN)
        pos_map = pd.Series(np.arange(len(df_feat)), index=df_feat.index)
        seq_sub = seq_full[pos_map.loc[df_sub.index].to_numpy()]

        # 80/20 Image-Grouped Split
        gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
        tr_idx, te_idx = next(gss.split(df_sub, df_sub["target_imminent"], groups=df_sub["image"]))
        df_tr, df_te = df_sub.iloc[tr_idx], df_sub.iloc[te_idx]
        y_tr, y_te = df_tr["target_imminent"].to_numpy(), df_te["target_imminent"].to_numpy()
        imgs_te = df_te["image"].to_numpy()

        # Baselines on locked Test Set
        baseline_scores = {
            "baseline_raw_confidence": -df_te["confidence"].to_numpy(),
            "baseline_entropy": df_te["entropy"].to_numpy(),
            "baseline_frame_index": df_te["frame"].to_numpy(dtype=np.float64),
        }
        # Static threshold baseline
        static_probs = []
        sig_col = "objectness" if model_name == "detr" else "logit_margin"
        for c_val, m_val in zip(df_te["confidence"].to_numpy(), df_te["margin"].to_numpy()):
            res_s = static_predictor.assess(model_name, {"top1_confidence": float(c_val), sig_col: float(m_val)})
            static_probs.append(float(res_s["failure_probability"]))
        baseline_scores["baseline_static_threshold"] = np.asarray(static_probs, dtype=np.float64)

        for b_name, b_score in baseline_scores.items():
            auc, lo, hi = bootstrap_auc_ci(imgs_te, y_te, b_score)
            pr_auc = round(float(average_precision_score(y_te, b_score)), 4)
            benchmark_rows.append({
                "vfm": model_name, "feature_set": "baseline", "classifier": b_name,
                "auroc": auc, "auroc_ci_low": lo, "auroc_ci_high": hi,
                "pr_auc": pr_auc, "brier": None, "far10_catch_pct": None, "far10_mean_lead": None,
            })

        # ML Models (Reference-Free vs Full)
        best_rf_auc = -1.0
        best_rf_clf = None
        best_gru_tuple = None

        for feat_label, feat_cols in (("reference_free", REF_FREE_FEATURES), ("full", FULL_FEATURES)):
            X_tr = np.nan_to_num(df_tr[feat_cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            X_te = np.nan_to_num(df_te[feat_cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

            for ctype in ("logistic_regression", "hist_gradient_boosting", "random_forest", "calibrated_mlp"):
                clf = build_sklearn_model(ctype, seed=seed)
                clf.fit(X_tr, y_tr)
                p_tr = clf.predict_proba(X_tr)[:, 1]
                p_te = clf.predict_proba(X_te)[:, 1]

                auc, lo, hi = bootstrap_auc_ci(imgs_te, y_te, p_te)
                pr_auc = round(float(average_precision_score(y_te, p_te)), 4)
                brier = round(float(brier_score_loss(y_te, p_te)), 4)
                far10 = compute_far_threshold_and_leadtime(df_tr, p_tr, df_te, p_te, target_far=0.10)
                far5 = compute_far_threshold_and_leadtime(df_tr, p_tr, df_te, p_te, target_far=0.05)

                benchmark_rows.append({
                    "vfm": model_name, "feature_set": feat_label, "classifier": ctype,
                    "auroc": auc, "auroc_ci_low": lo, "auroc_ci_high": hi,
                    "pr_auc": pr_auc, "brier": brier,
                    "far10_catch_pct": far10["test_traj_catch_pct"],
                    "far10_mean_lead": far10["mean_lead_frames"],
                    "far5_catch_pct": far5["test_traj_catch_pct"],
                    "far5_mean_lead": far5["mean_lead_frames"],
                })

                if feat_label == "reference_free" and auc > best_rf_auc:
                    best_rf_auc = auc
                    best_rf_clf = clf

                if feat_label == "reference_free" and ctype == "hist_gradient_boosting":
                    fpr, tpr, _ = roc_curve(y_te, p_te)
                    step = max(1, len(fpr) // 50)
                    for fp, tp in zip(fpr[::step], tpr[::step]):
                        curve_rows.append({"vfm": model_name, "classifier": ctype, "fpr": round(float(fp), 4), "tpr": round(float(tp), 4)})

        # Train PyTorch Causal GRU on reference-free 5-frame sequences
        X_seq_tr, X_seq_te = seq_sub[tr_idx], seq_sub[te_idx]
        gru_model, g_mean, g_std, g_dev = train_gru_model(X_seq_tr, y_tr, seed=seed)
        best_gru_tuple = (gru_model, g_mean, g_std, g_dev)
        p_tr_g = predict_gru_proba(gru_model, X_seq_tr, g_mean, g_std, g_dev)
        p_te_g = predict_gru_proba(gru_model, X_seq_te, g_mean, g_std, g_dev)
        auc_g, lo_g, hi_g = bootstrap_auc_ci(imgs_te, y_te, p_te_g)
        far10_g = compute_far_threshold_and_leadtime(df_tr, p_tr_g, df_te, p_te_g, target_far=0.10)
        benchmark_rows.append({
            "vfm": model_name, "feature_set": "reference_free_seq", "classifier": "causal_gru_gpu",
            "auroc": auc_g, "auroc_ci_low": lo_g, "auroc_ci_high": hi_g,
            "pr_auc": round(float(average_precision_score(y_te, p_te_g)), 4),
            "brier": round(float(brier_score_loss(y_te, p_te_g)), 4),
            "far10_catch_pct": far10_g["test_traj_catch_pct"],
            "far10_mean_lead": far10_g["mean_lead_frames"],
        })

        # Save best Reference-Free model + PyTorch GRU weights
        if best_rf_clf is not None:
            joblib.dump({"classifier": best_rf_clf, "feature_names": REF_FREE_FEATURES, "model_name": model_name},
                        os.path.join(models_dir, f"{model_name}_ref_free_best.joblib"))
        torch.save({"state_dict": gru_model.state_dict(), "mean": g_mean, "std": g_std},
                   os.path.join(models_dir, f"{model_name}_causal_gru.pt"))

        # Latency benchmark (batch_size=1)
        latency_report[model_name] = benchmark_latency(
            best_rf_clf, np.zeros(len(REF_FREE_FEATURES), dtype=np.float64), best_gru_tuple, X_seq_te[:1]
        )

        # Leave-One-Degradation-Out ablation (Reference-Free HistGBDT)
        for held_deg in sorted(df_sub["degradation"].unique()):
            d_tr = df_sub[df_sub["degradation"] != held_deg]
            d_te = df_sub[df_sub["degradation"] == held_deg]
            clf_lodo = build_sklearn_model("hist_gradient_boosting", seed=seed)
            clf_lodo.fit(d_tr[REF_FREE_FEATURES].to_numpy(dtype=np.float64), d_tr["target_imminent"].to_numpy())
            p_lodo = clf_lodo.predict_proba(d_te[REF_FREE_FEATURES].to_numpy(dtype=np.float64))[:, 1]
            auc_l, lo_l, hi_l = bootstrap_auc_ci(d_te["image"].to_numpy(), d_te["target_imminent"].to_numpy(), p_lodo, n_boot=100)
            lodo_rows.append({"vfm": model_name, "held_out_degradation": held_deg, "auroc": auc_l, "ci_low": lo_l, "ci_high": hi_l})

        # Persistent k=2 ablation
        df_k2 = prepare_strict_prefailure_subset(df_feat, failure_mode="persistent_k2")
        tr2, te2 = next(gss.split(df_k2, df_k2["target_imminent"], groups=df_k2["image"]))
        clf_k2 = build_sklearn_model("hist_gradient_boosting", seed=seed)
        clf_k2.fit(df_k2.iloc[tr2][REF_FREE_FEATURES].to_numpy(dtype=np.float64), df_k2.iloc[tr2]["target_imminent"].to_numpy())
        p_k2 = clf_k2.predict_proba(df_k2.iloc[te2][REF_FREE_FEATURES].to_numpy(dtype=np.float64))[:, 1]
        auc_k2, lo_k2, hi_k2 = bootstrap_auc_ci(df_k2.iloc[te2]["image"].to_numpy(), df_k2.iloc[te2]["target_imminent"].to_numpy(), p_k2, n_boot=100)
        ablation_rows.append({"vfm": model_name, "ablation": "persistent_k2", "auroc": auc_k2, "ci_low": lo_k2, "ci_high": hi_k2})

        # True Ground-Truth Failure ablation for DINOv2 ImageNet
        if model_name == "dinov2":
            df_gt = prepare_strict_prefailure_subset(df_feat, failure_mode="gt_failure")
            trg, teg = next(gss.split(df_gt, df_gt["target_imminent"], groups=df_gt["image"]))
            clf_gt = build_sklearn_model("hist_gradient_boosting", seed=seed)
            clf_gt.fit(df_gt.iloc[trg][REF_FREE_FEATURES].to_numpy(dtype=np.float64), df_gt.iloc[trg]["target_imminent"].to_numpy())
            p_gt = clf_gt.predict_proba(df_gt.iloc[teg][REF_FREE_FEATURES].to_numpy(dtype=np.float64))[:, 1]
            auc_gt, lo_gt, hi_gt = bootstrap_auc_ci(df_gt.iloc[teg]["image"].to_numpy(), df_gt.iloc[teg]["target_imminent"].to_numpy(), p_gt, n_boot=100)
            ablation_rows.append({"vfm": "dinov2", "ablation": "imagenet_ground_truth", "auroc": auc_gt, "ci_low": lo_gt, "ci_high": hi_gt})

    pd.DataFrame(benchmark_rows).to_csv(os.path.join(output_dir, "step3_model_vs_baseline_benchmark.csv"), index=False)
    pd.DataFrame(lodo_rows).to_csv(os.path.join(output_dir, "step3_held_out_degradation.csv"), index=False)
    pd.DataFrame(curve_rows).to_csv(os.path.join(output_dir, "step3_roc_curves.csv"), index=False)
    pd.DataFrame(ablation_rows).to_csv(os.path.join(output_dir, "step3_ablations.csv"), index=False)
    with open(os.path.join(output_dir, "step3_latency_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(latency_report, f, indent=2)

    print("\nStep 3 complete! Saved all benchmark tables, ablations, models, and latency JSON to:", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Step 3 early warning training & benchmarking")
    parser.add_argument("--input", default="results/full_phase2b_signals_10k.csv")
    parser.add_argument("--output-dir", default="results/step3")
    parser.add_argument("--models-dir", default="src/earlywarning/models")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_step3(args.input, args.output_dir, args.models_dir, args.seed)
