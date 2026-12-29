"""
AFS-VFM Step 3 — Research-Grade Early Warning Training & Evaluation Pipeline
===========================================================================
Implements a publication-grade evaluation protocol over `results/full_phase2b_signals_10k.csv`
(3,000,000 rows, 10,000 images) across 4 levels of generalization:

1. Nested 5-Fold Image-Grouped CV (`StratifiedGroupKFold` by `image`, stratified by `dataset`)
   evaluating all 10,000 images out-of-fold (`mean +/- std`), with inner tuning/calibration
   and operating-point FAR thresholds (`1%`, `5%`, `10%`) fit strictly on training folds.
2. Cross-Dataset Domain Shift (`ImageNet -> COCO` and `COCO -> ImageNet`).
3. Full Leave-One-Degradation-Out (`LODO` across all 5 corruptions) for all models + baselines.
4. Horizon-Resolved AUROC (`h=1`, `h=2`, `h=3` frames ahead), Expected Calibration Error (ECE),
   Paired Image-Level Bootstrap Significance Tests (p-values vs. baselines), Feature
   Permutation Importance, Multi-Seed Stability (`3` seeds), Ablations (`k=2` persistence and
   DINOv2 ImageNet Ground-Truth failure), and `batch_size=1` CPU/GPU Latency Benchmarking.
"""

import argparse
import glob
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
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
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
ML_CLASSIFIERS = (
    "elasticnet_lr",
    "hist_gradient_boosting",
    "random_forest",
    "calibrated_mlp",
)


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
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_phase2b_dataset(input_csv: Optional[str], phase2b_dir: Optional[str]) -> pd.DataFrame:
    """Load merged Phase 2B CSV, or assemble directly from shard CSVs on the fly."""
    if input_csv and os.path.isfile(input_csv):
        print(f"Loading merged Phase 2B dataset: {input_csv}")
        return pd.read_csv(input_csv, low_memory=False)

    if phase2b_dir and os.path.isdir(phase2b_dir):
        shard_files = sorted(glob.glob(os.path.join(phase2b_dir, "shard_*_signals.csv")))
        if shard_files:
            print(f"Assembling {len(shard_files)} Phase 2B shards from {phase2b_dir} ...")
            df = pd.concat([pd.read_csv(f) for f in shard_files], ignore_index=True)
            key_cols = ["dataset", "image", "degradation", "model", "frame"]
            df = df.drop_duplicates(subset=key_cols, keep="last").sort_values(key_cols, ignore_index=True)
            div = df["prediction_divergence"].astype(np.int8)
            grp = div.groupby([df["image"], df["degradation"], df["model"]], sort=False)
            df["diverged_k2"] = (
                grp.rolling(2, min_periods=2).sum().reset_index(level=[0, 1, 2], drop=True) == 2
            ).fillna(False).astype(bool)
            fail_f = df.loc[df["prediction_divergence"].astype(bool)].groupby(
                ["image", "degradation", "model"], sort=False
            )["frame"].min()
            t_idx = pd.MultiIndex.from_frame(df[["image", "degradation", "model"]])
            fff = t_idx.map(fail_f).to_series(index=df.index)
            df["first_failure_frame"] = fff.astype("float32")
            df["survived"] = fff.isna().astype(bool)
            if "gt_failure" not in df.columns:
                df["gt_failure"] = pd.NA
            return df

    raise FileNotFoundError(
        f"Neither merged CSV ({input_csv}) nor shard directory ({phase2b_dir}) found."
    )


def build_causal_features(df_model: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal temporal features within each (image, degradation) trajectory."""
    if df_model is None or df_model.empty:
        raise ValueError("Input DataFrame for build_causal_features cannot be None or empty")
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
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 1:
        raise ValueError(f"seq_len must be an integer >= 1, got {seq_len!r}")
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
    sub["horizon_to_fail"] = np.where(sub["eff_survived"], -1, sub["eff_fff"] - sub["frame"])
    sub["target_imminent"] = (
        (~sub["eff_survived"]) & (sub["horizon_to_fail"] >= 1) & (sub["horizon_to_fail"] <= 3)
    ).astype(int)
    return sub


def build_sklearn_model(name: str, seed: int = 42) -> Any:
    if name == "elasticnet_lr":
        base = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SGDClassifier(
                loss="log_loss", penalty="elasticnet", l1_ratio=0.5, alpha=1e-4,
                max_iter=1000, tol=1e-3, class_weight="balanced", random_state=seed,
            )),
        ])
        return CalibratedClassifierCV(base, method="sigmoid", cv=3)
    elif name == "hist_gradient_boosting":
        base = HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.06, min_samples_leaf=30,
            class_weight="balanced", random_state=seed,
        )
        return CalibratedClassifierCV(base, method="isotonic", cv=3)
    elif name == "random_forest":
        return RandomForestClassifier(
            n_estimators=50, max_depth=8, min_samples_leaf=30,
            class_weight="balanced", random_state=seed, n_jobs=-1,
        )
    elif name == "calibrated_mlp":
        base = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(64, 32), batch_size=1024, max_iter=60,
                early_stopping=True, verbose=True, random_state=seed,
            )),
        ])
        return CalibratedClassifierCV(base, method="sigmoid", cv=3)
    raise ValueError(f"Unknown model: {name}")


def train_gru_model(
    X_seq_tr: np.ndarray,
    y_tr: np.ndarray,
    epochs: int = 6,
    batch_size: int = 2048,
    lr: float = 1.5e-3,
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
    for ep in range(1, epochs + 1):
        total_loss = 0.0
        n_batches = 0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            logits = model(bx)
            loss = loss_fn(logits, by)
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            n_batches += 1
        print(f"    [GRU {device.type}] Epoch {ep}/{epochs} | loss={total_loss / max(1, n_batches):.4f}", flush=True)

    model.eval()
    return model, mean, std, device


@torch.no_grad()
def predict_gru_proba(
    model: CausalEarlyWarningGRU,
    X_seq: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
    batch_size: int = 8192,
) -> np.ndarray:
    X_norm = ((X_seq - mean) / std).astype(np.float32)
    probs = []
    for start in range(0, len(X_norm), batch_size):
        bx = torch.from_numpy(X_norm[start:start + batch_size]).to(device)
        probs.append(torch.sigmoid(model(bx)).cpu().numpy())
    return np.concatenate(probs) if probs else np.array([], dtype=np.float32)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over probability bins in [0, 1]."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError(f"n_bins must be an integer >= 1, got {n_bins!r}")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= b0) & (y_prob <= b1 if b1 == 1.0 else y_prob < b1)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return round(float(ece), 5)


def bootstrap_auc_ci(
    images: np.ndarray, y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 150, seed: int = 42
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


def paired_bootstrap_pvalue(
    images: np.ndarray,
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    n_boot: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired image-level bootstrap test for AUROC(score_a) - AUROC(score_b)."""
    diff_obs = float(roc_auc_score(y_true, score_a) - roc_auc_score(y_true, score_b))
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(images, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    sy, sa, sb = y_true[order], score_a[order], score_b[order]
    counts = np.bincount(inv)
    starts = np.zeros(len(uniq), dtype=np.int64)
    starts[1:] = np.cumsum(counts[:-1])
    slices = [slice(starts[i], starts[i] + counts[i]) for i in range(len(uniq))]
    diffs = []
    for _ in range(n_boot):
        ch = rng.integers(0, len(uniq), size=len(uniq))
        yb = np.concatenate([sy[slices[i]] for i in ch])
        if yb.min() < yb.max():
            ab = np.concatenate([sa[slices[i]] for i in ch])
            bb = np.concatenate([sb[slices[i]] for i in ch])
            diffs.append(float(roc_auc_score(yb, ab) - roc_auc_score(yb, bb)))
    arr = np.asarray(diffs, dtype=np.float64)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    # Two-sided bootstrap p-value against H0: diff == 0
    p_val = float(2.0 * min((arr <= 0).mean(), (arr >= 0).mean()))
    return {
        "delta_auroc": round(diff_obs, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "p_value": round(max(p_val, 1.0 / (n_boot + 1)), 5),
    }


def evaluate_far_and_leadtime(
    df_tr: pd.DataFrame,
    probs_tr: np.ndarray,
    df_te: pd.DataFrame,
    probs_te: np.ndarray,
    far_targets: Tuple[float, ...] = (0.01, 0.05, 0.10),
) -> Dict[str, Any]:
    """Tune thresholds on training surviving trajectories, evaluate on test trajectories."""
    surv_mask_tr = df_tr["eff_survived"].to_numpy()
    surv_scores = pd.DataFrame({
        "img": df_tr.loc[surv_mask_tr, "image"],
        "deg": df_tr.loc[surv_mask_tr, "degradation"],
        "prob": probs_tr[surv_mask_tr],
    }).groupby(["img", "deg"], sort=False)["prob"].max().to_numpy()

    te_base = df_te[["image", "degradation", "frame", "eff_fff", "eff_survived"]].copy()
    te_base["prob"] = probs_te
    surv_te = te_base[te_base["eff_survived"]]
    fail_te = te_base[~te_base["eff_survived"]]
    n_fail_traj = int(fail_te.groupby(["image", "degradation"]).ngroups)

    out: Dict[str, Any] = {}
    for far in far_targets:
        tag = f"far{int(round(far * 100))}"
        thr = float(np.quantile(surv_scores, 1.0 - far)) if len(surv_scores) else 0.5
        te_base["alert"] = te_base["prob"] >= thr

        te_far = float(
            te_base.loc[surv_te.index].groupby(["image", "degradation"], sort=False)["alert"].any().mean() * 100.0
        ) if len(surv_te) else 0.0

        alerted = te_base.loc[fail_te.index][te_base.loc[fail_te.index, "alert"]].groupby(
            ["image", "degradation"], sort=False
        ).first()
        catch_pct = round(100.0 * len(alerted) / max(1, n_fail_traj), 2)
        if len(alerted) > 0:
            dt = (alerted["eff_fff"] - alerted["frame"]).to_numpy(dtype=np.float64)
            mean_dt = round(float(np.mean(dt)), 3)
            med_dt = round(float(np.median(dt)), 2)
        else:
            mean_dt, med_dt = float("nan"), float("nan")

        out[f"{tag}_thr"] = round(thr, 4)
        out[f"{tag}_realized_far_pct"] = round(te_far, 2)
        out[f"{tag}_catch_pct"] = catch_pct
        out[f"{tag}_mean_lead"] = mean_dt
        out[f"{tag}_median_lead"] = med_dt
    return out


def compute_horizon_aurocs(df_te: pd.DataFrame, y_score: np.ndarray) -> Dict[str, float]:
    """Evaluate AUROC separately at exact lead horizons h=1, 2, 3 vs safe/non-imminent frames."""
    non_imm_mask = (df_te["target_imminent"] == 0).to_numpy()
    horizons = df_te["horizon_to_fail"].to_numpy()
    res: Dict[str, float] = {}
    for h in (1, 2, 3):
        h_mask = (horizons == h) | non_imm_mask
        yh = (horizons[h_mask] == h).astype(int)
        sh = y_score[h_mask]
        res[f"auroc_h{h}"] = round(float(roc_auc_score(yh, sh)), 4) if len(np.unique(yh)) > 1 else float("nan")
    return res


def benchmark_latency(
    sklearn_model: Any,
    sample_vec: np.ndarray,
    gru_tuple: Tuple[CausalEarlyWarningGRU, np.ndarray, np.ndarray, torch.device],
    sample_seq: np.ndarray,
    n_iters: int = 2000,
) -> Dict[str, Any]:
    """Measure batch_size=1 streaming latency on CPU (sklearn) and GPU/CPU (PyTorch GRU)."""
    x1 = sample_vec.reshape(1, -1)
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
    phase2b_dir: str = "results/PHASE 2B",
    output_dir: str = "results/step3",
    models_dir: str = "src/earlywarning/models",
    n_folds: int = 5,
    seed: int = 42,
) -> None:
    set_all_seeds(seed)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    df_all = load_phase2b_dataset(input_csv, phase2b_dir)
    static_predictor = FailurePredictor(mode="heuristic")

    nested_cv_rows: List[Dict[str, Any]] = []
    cross_ds_rows: List[Dict[str, Any]] = []
    lodo_rows: List[Dict[str, Any]] = []
    importance_rows: List[Dict[str, Any]] = []
    ablation_rows: List[Dict[str, Any]] = []
    curve_rows: List[Dict[str, Any]] = []
    sig_tests: Dict[str, Any] = {}
    seed_stability: Dict[str, Any] = {}
    latency_report: Dict[str, Any] = {}

    for model_name in ("dinov2", "clip", "detr"):
        print(f"\n================ STEP 3: {model_name.upper()} ================", flush=True)
        df_m = df_all[df_all["model"] == model_name].copy()
        print(f"  [{model_name}] Building causal features for {len(df_m):,} rows...", flush=True)
        df_feat = build_causal_features(df_m)
        df_sub = prepare_strict_prefailure_subset(df_feat, failure_mode="divergence").reset_index(drop=True)
        print(f"  [{model_name}] Pre-failure rows: {len(df_sub):,} (imminent positives: {int(df_sub['target_imminent'].sum()):,})", flush=True)

        # Align 5-frame causal sequences cleanly to df_sub rows
        print(f"  [{model_name}] Building {SEQ_LEN}-frame causal sequences...", flush=True)
        seq_full = build_window_sequences(df_feat, seq_len=SEQ_LEN)
        df_feat_pos = pd.Series(np.arange(len(df_feat)), index=df_feat.index)
        # Re-map via (image, degradation, frame)
        key_idx = df_feat.set_index(["image", "degradation", "frame"]).index
        sub_keys = pd.MultiIndex.from_frame(df_sub[["image", "degradation", "frame"]])
        seq_sub = seq_full[key_idx.get_indexer(sub_keys)]

        # ------------------------------------------------------------------
        # 1. Outer 5-Fold StratifiedGroupKFold (all 10,000 images tested OOF)
        # ------------------------------------------------------------------
        strat_target = df_sub["dataset"].astype(str) + "_" + df_sub["target_imminent"].astype(str)
        sgkf = StratifiedGroupKFold(n_splits=n_folds)
        folds = list(sgkf.split(df_sub, strat_target, groups=df_sub["image"]))

        y_all = df_sub["target_imminent"].to_numpy()
        imgs_all = df_sub["image"].to_numpy()

        # Evaluate 4 baselines out-of-fold
        sig_col = "objectness" if model_name == "detr" else "logit_margin"
        static_scores = np.array([
            float(static_predictor.assess(model_name, {"top1_confidence": float(c), sig_col: float(m)})["failure_probability"])
            for c, m in zip(df_sub["confidence"].to_numpy(), df_sub["margin"].to_numpy())
        ], dtype=np.float64)

        baseline_map = {
            "baseline_raw_confidence": -df_sub["confidence"].to_numpy(dtype=np.float64),
            "baseline_entropy": df_sub["entropy"].to_numpy(dtype=np.float64),
            "baseline_frame_index": df_sub["frame"].to_numpy(dtype=np.float64),
            "baseline_static_threshold": static_scores,
        }

        print(f"  [{model_name}] Scoring 4 baselines...", flush=True)
        for b_name, b_scores in baseline_map.items():
            fold_aucs = [
                float(roc_auc_score(y_all[te_idx], b_scores[te_idx]))
                for _, te_idx in folds
                if len(np.unique(y_all[te_idx])) > 1
            ]
            auc_pt, lo, hi = bootstrap_auc_ci(imgs_all, y_all, b_scores)
            print(f"  [{model_name}] [baseline | {b_name}] OOF AUROC={auc_pt:.4f} [{lo:.4f}, {hi:.4f}]", flush=True)
            horizons = compute_horizon_aurocs(df_sub, b_scores)
            row = {
                "vfm": model_name, "feature_set": "baseline", "classifier": b_name,
                "oof_auroc": auc_pt, "ci_low": lo, "ci_high": hi,
                "fold_auroc_mean": round(float(np.mean(fold_aucs)), 4),
                "fold_auroc_std": round(float(np.std(fold_aucs)), 4),
                "oof_pr_auc": round(float(average_precision_score(y_all, b_scores)), 4),
                "brier": None, "ece": None, **horizons,
            }
            nested_cv_rows.append(row)

        # Evaluate ML models (Reference-Free & Full) via 5-Fold Outer CV
        oof_store: Dict[Tuple[str, str], np.ndarray] = {}
        best_rf_name = ""
        best_rf_auc = -1.0

        for feat_label, feat_cols in (("reference_free", REF_FREE_FEATURES), ("full", FULL_FEATURES)):
            X_all = np.nan_to_num(df_sub[feat_cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

            for ctype in ML_CLASSIFIERS:
                oof_probs = np.zeros(len(df_sub), dtype=np.float64)
                fold_aucs = []
                far_acc: List[Dict[str, Any]] = []

                for fold_i, (tr_idx, te_idx) in enumerate(folds):
                    print(f"  [{model_name}] [{feat_label} | {ctype}] Training Fold {fold_i + 1}/{n_folds} ({len(tr_idx):,} train rows)...", flush=True)
                    clf = build_sklearn_model(ctype, seed=seed + fold_i)
                    clf.fit(X_all[tr_idx], y_all[tr_idx])
                    p_tr = clf.predict_proba(X_all[tr_idx])[:, 1]
                    p_te = clf.predict_proba(X_all[te_idx])[:, 1]
                    oof_probs[te_idx] = p_te
                    f_auc = float(roc_auc_score(y_all[te_idx], p_te))
                    fold_aucs.append(f_auc)
                    far_acc.append(evaluate_far_and_leadtime(df_sub.iloc[tr_idx], p_tr, df_sub.iloc[te_idx], p_te))
                    print(f"  [{model_name}] [{feat_label} | {ctype}] Fold {fold_i + 1}/{n_folds} | AUROC={f_auc:.4f}", flush=True)

                    # Feature importance on fold 0 for Reference-Free HGBDT & ElasticNet
                    if fold_i == 0 and feat_label == "reference_free" and ctype in ("hist_gradient_boosting", "elasticnet_lr"):
                        sub_n = min(40000, len(te_idx))
                        perm = permutation_importance(
                            clf, X_all[te_idx[:sub_n]], y_all[te_idx[:sub_n]],
                            n_repeats=5, scoring="roc_auc", random_state=seed, n_jobs=-1,
                        )
                        for fname, imp_m, imp_s in zip(feat_cols, perm.importances_mean, perm.importances_std):
                            importance_rows.append({
                                "vfm": model_name, "classifier": ctype, "feature": fname,
                                "importance_mean": round(float(imp_m), 5),
                                "importance_std": round(float(imp_s), 5),
                            })

                auc_pt, lo, hi = bootstrap_auc_ci(imgs_all, y_all, oof_probs)
                horizons = compute_horizon_aurocs(df_sub, oof_probs)
                far_agg = {k: round(float(np.nanmean([d[k] for d in far_acc])), 3) for k in far_acc[0]}
                nested_cv_rows.append({
                    "vfm": model_name, "feature_set": feat_label, "classifier": ctype,
                    "oof_auroc": auc_pt, "ci_low": lo, "ci_high": hi,
                    "fold_auroc_mean": round(float(np.mean(fold_aucs)), 4),
                    "fold_auroc_std": round(float(np.std(fold_aucs)), 4),
                    "oof_pr_auc": round(float(average_precision_score(y_all, oof_probs)), 4),
                    "brier": round(float(brier_score_loss(y_all, oof_probs)), 4),
                    "ece": compute_ece(y_all, oof_probs),
                    **horizons,
                    **far_agg,
                })
                oof_store[(feat_label, ctype)] = oof_probs
                if feat_label == "reference_free" and auc_pt > best_rf_auc:
                    best_rf_auc = auc_pt
                    best_rf_name = ctype

        # Outer 5-Fold CV for PyTorch Causal GRU
        oof_gru = np.zeros(len(df_sub), dtype=np.float64)
        gru_fold_aucs = []
        gru_far_acc = []
        for fold_i, (tr_idx, te_idx) in enumerate(folds):
            print(f"  [{model_name}] [reference_free_seq | causal_gru_gpu] Fold {fold_i + 1}/{n_folds}", flush=True)
            g_mod, g_m, g_s, g_dev = train_gru_model(seq_sub[tr_idx], y_all[tr_idx], seed=seed + fold_i)
            p_tr_g = predict_gru_proba(g_mod, seq_sub[tr_idx], g_m, g_s, g_dev)
            p_te_g = predict_gru_proba(g_mod, seq_sub[te_idx], g_m, g_s, g_dev)
            oof_gru[te_idx] = p_te_g
            g_auc = float(roc_auc_score(y_all[te_idx], p_te_g))
            gru_fold_aucs.append(g_auc)
            gru_far_acc.append(evaluate_far_and_leadtime(df_sub.iloc[tr_idx], p_tr_g, df_sub.iloc[te_idx], p_te_g))
            print(f"  [{model_name}] [causal_gru_gpu] Fold {fold_i + 1}/{n_folds} | AUROC={g_auc:.4f}", flush=True)

        auc_g, lo_g, hi_g = bootstrap_auc_ci(imgs_all, y_all, oof_gru)
        gru_far_agg = {k: round(float(np.nanmean([d[k] for d in gru_far_acc])), 3) for k in gru_far_acc[0]}
        nested_cv_rows.append({
            "vfm": model_name, "feature_set": "reference_free_seq", "classifier": "causal_gru_gpu",
            "oof_auroc": auc_g, "ci_low": lo_g, "ci_high": hi_g,
            "fold_auroc_mean": round(float(np.mean(gru_fold_aucs)), 4),
            "fold_auroc_std": round(float(np.std(gru_fold_aucs)), 4),
            "oof_pr_auc": round(float(average_precision_score(y_all, oof_gru)), 4),
            "brier": round(float(brier_score_loss(y_all, oof_gru)), 4),
            "ece": compute_ece(y_all, oof_gru),
            **compute_horizon_aurocs(df_sub, oof_gru),
            **gru_far_agg,
        })
        oof_store[("reference_free_seq", "causal_gru_gpu")] = oof_gru

        # Multi-seed stability check (3 seeds) on Fold 0 for neural models
        tr0, te0 = folds[0]
        gru_seed_aucs = []
        for s_off in range(3):
            gm, gmean, gstd, gdev = train_gru_model(seq_sub[tr0], y_all[tr0], seed=seed + 100 + s_off)
            pg = predict_gru_proba(gm, seq_sub[te0], gmean, gstd, gdev)
            gru_seed_aucs.append(float(roc_auc_score(y_all[te0], pg)))
        seed_stability[model_name] = {
            "gru_fold0_3seed_mean": round(float(np.mean(gru_seed_aucs)), 5),
            "gru_fold0_3seed_std": round(float(np.std(gru_seed_aucs)), 5),
        }

        # Paired Bootstrap Significance Test vs strongest baselines
        best_scores = oof_store[("reference_free", best_rf_name)]
        sig_tests[model_name] = {
            "best_ref_free_model": best_rf_name,
            "vs_raw_confidence": paired_bootstrap_pvalue(imgs_all, y_all, best_scores, baseline_map["baseline_raw_confidence"]),
            "vs_static_threshold": paired_bootstrap_pvalue(imgs_all, y_all, best_scores, baseline_map["baseline_static_threshold"]),
            "gru_vs_raw_confidence": paired_bootstrap_pvalue(imgs_all, y_all, oof_gru, baseline_map["baseline_raw_confidence"]),
        }

        # Save ROC curve points for Figure 5
        for label_c, sc in (
            (f"ref_free_{best_rf_name}", best_scores),
            ("ref_free_causal_gru", oof_gru),
            ("baseline_raw_confidence", baseline_map["baseline_raw_confidence"]),
        ):
            fpr, tpr, _ = roc_curve(y_all, sc)
            step = max(1, len(fpr) // 60)
            for fp, tp in zip(fpr[::step], tpr[::step]):
                curve_rows.append({"vfm": model_name, "curve": label_c, "fpr": round(float(fp), 4), "tpr": round(float(tp), 4)})

        # ------------------------------------------------------------------
        # 2. Cross-Dataset Domain Shift (ImageNet -> COCO and COCO -> ImageNet)
        # ------------------------------------------------------------------
        print(f"  [{model_name}] Running Cross-Dataset Domain Shift (ImageNet <-> COCO)...", flush=True)
        X_rf = np.nan_to_num(df_sub[REF_FREE_FEATURES].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        for src_ds, tgt_ds in (("imagenet", "coco"), ("coco", "imagenet")):
            s_mask = (df_sub["dataset"] == src_ds).to_numpy()
            t_mask = (df_sub["dataset"] == tgt_ds).to_numpy()
            for ctype in ("elasticnet_lr", "hist_gradient_boosting", "random_forest"):
                c_ds = build_sklearn_model(ctype, seed=seed)
                c_ds.fit(X_rf[s_mask], y_all[s_mask])
                p_ds = c_ds.predict_proba(X_rf[t_mask])[:, 1]
                auc_d, lo_d, hi_d = bootstrap_auc_ci(imgs_all[t_mask], y_all[t_mask], p_ds, n_boot=100)
                cross_ds_rows.append({
                    "vfm": model_name, "train_dataset": src_ds, "test_dataset": tgt_ds,
                    "classifier": ctype, "auroc": auc_d, "ci_low": lo_d, "ci_high": hi_d,
                })
            # Raw confidence baseline on target domain
            auc_bd, lo_bd, hi_bd = bootstrap_auc_ci(imgs_all[t_mask], y_all[t_mask], baseline_map["baseline_raw_confidence"][t_mask], n_boot=100)
            cross_ds_rows.append({
                "vfm": model_name, "train_dataset": src_ds, "test_dataset": tgt_ds,
                "classifier": "baseline_raw_confidence", "auroc": auc_bd, "ci_low": lo_bd, "ci_high": hi_bd,
            })

        # ------------------------------------------------------------------
        # 3. Full Leave-One-Degradation-Out (LODO) across all ML + baseline
        # ------------------------------------------------------------------
        for held_deg in sorted(df_sub["degradation"].unique()):
            print(f"  [{model_name}] [LODO] Held-out degradation: {held_deg}", flush=True)
            tr_m = (df_sub["degradation"] != held_deg).to_numpy()
            te_m = (df_sub["degradation"] == held_deg).to_numpy()
            for ctype in ML_CLASSIFIERS:
                c_l = build_sklearn_model(ctype, seed=seed)
                c_l.fit(X_rf[tr_m], y_all[tr_m])
                p_l = c_l.predict_proba(X_rf[te_m])[:, 1]
                al, ll, hl = bootstrap_auc_ci(imgs_all[te_m], y_all[te_m], p_l, n_boot=100)
                lodo_rows.append({"vfm": model_name, "held_out_degradation": held_deg, "classifier": ctype, "auroc": al, "ci_low": ll, "ci_high": hl})

            gl, gml, gsl, gdl = train_gru_model(seq_sub[tr_m], y_all[tr_m], seed=seed)
            p_gl = predict_gru_proba(gl, seq_sub[te_m], gml, gsl, gdl)
            agl, lgl, hgl = bootstrap_auc_ci(imgs_all[te_m], y_all[te_m], p_gl, n_boot=100)
            lodo_rows.append({"vfm": model_name, "held_out_degradation": held_deg, "classifier": "causal_gru_gpu", "auroc": agl, "ci_low": lgl, "ci_high": hgl})

            ab_l, lb_l, hb_l = bootstrap_auc_ci(imgs_all[te_m], y_all[te_m], baseline_map["baseline_raw_confidence"][te_m], n_boot=100)
            lodo_rows.append({"vfm": model_name, "held_out_degradation": held_deg, "classifier": "baseline_raw_confidence", "auroc": ab_l, "ci_low": lb_l, "ci_high": hb_l})

        # ------------------------------------------------------------------
        # 4. Persistent k=2 & DINOv2 Ground-Truth Ablations + Final Refit
        # ------------------------------------------------------------------
        df_k2 = prepare_strict_prefailure_subset(df_feat, failure_mode="persistent_k2").reset_index(drop=True)
        X_k2 = np.nan_to_num(df_k2[REF_FREE_FEATURES].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        y_k2 = df_k2["target_imminent"].to_numpy()
        tr_k2, te_k2 = next(sgkf.split(df_k2, df_k2["dataset"].astype(str) + "_" + df_k2["target_imminent"].astype(str), groups=df_k2["image"]))
        clf_k2 = build_sklearn_model("hist_gradient_boosting", seed=seed)
        clf_k2.fit(X_k2[tr_k2], y_k2[tr_k2])
        p_k2 = clf_k2.predict_proba(X_k2[te_k2])[:, 1]
        ak2, lk2, hk2 = bootstrap_auc_ci(df_k2.iloc[te_k2]["image"].to_numpy(), y_k2[te_k2], p_k2, n_boot=100)
        ablation_rows.append({"vfm": model_name, "ablation": "persistent_k2", "auroc": ak2, "ci_low": lk2, "ci_high": hk2})

        if model_name == "dinov2":
            df_gt = prepare_strict_prefailure_subset(df_feat, failure_mode="gt_failure").reset_index(drop=True)
            if len(df_gt) > 0:
                X_gt = np.nan_to_num(df_gt[REF_FREE_FEATURES].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
                y_gt = df_gt["target_imminent"].to_numpy()
                tr_g, te_g = next(sgkf.split(df_gt, y_gt, groups=df_gt["image"]))
                clf_gt = build_sklearn_model("hist_gradient_boosting", seed=seed)
                clf_gt.fit(X_gt[tr_g], y_gt[tr_g])
                p_gt = clf_gt.predict_proba(X_gt[te_g])[:, 1]
                agt, lgt, hgt = bootstrap_auc_ci(df_gt.iloc[te_g]["image"].to_numpy(), y_gt[te_g], p_gt, n_boot=100)
                ablation_rows.append({"vfm": "dinov2", "ablation": "imagenet_ground_truth", "auroc": agt, "ci_low": lgt, "ci_high": hgt})

        # Refit final Reference-Free artifact on 100% of training data (after all CV is locked)
        final_clf = build_sklearn_model(best_rf_name, seed=seed)
        final_clf.fit(X_rf, y_all)
        joblib.dump(
            {"classifier": final_clf, "feature_names": REF_FREE_FEATURES, "model_name": model_name, "classifier_type": best_rf_name},
            os.path.join(models_dir, f"{model_name}_ref_free_best.joblib"),
        )
        final_gru, fg_m, fg_s, fg_dev = train_gru_model(seq_sub, y_all, seed=seed)
        torch.save({"state_dict": final_gru.state_dict(), "mean": fg_m, "std": fg_s}, os.path.join(models_dir, f"{model_name}_causal_gru.pt"))

        latency_report[model_name] = benchmark_latency(
            final_clf, np.zeros(len(REF_FREE_FEATURES), dtype=np.float64), (final_gru, fg_m, fg_s, fg_dev), seq_sub[:1]
        )

    pd.DataFrame(nested_cv_rows).to_csv(os.path.join(output_dir, "step3_nested_cv_benchmark.csv"), index=False)
    pd.DataFrame(cross_ds_rows).to_csv(os.path.join(output_dir, "step3_cross_dataset_shift.csv"), index=False)
    pd.DataFrame(lodo_rows).to_csv(os.path.join(output_dir, "step3_held_out_degradation.csv"), index=False)
    pd.DataFrame(importance_rows).to_csv(os.path.join(output_dir, "step3_feature_importance.csv"), index=False)
    pd.DataFrame(ablation_rows).to_csv(os.path.join(output_dir, "step3_ablations.csv"), index=False)
    pd.DataFrame(curve_rows).to_csv(os.path.join(output_dir, "step3_roc_curves.csv"), index=False)

    summary_payload = {
        "paired_significance_tests": sig_tests,
        "multi_seed_stability": seed_stability,
        "latency_benchmark": latency_report,
    }
    with open(os.path.join(output_dir, "step3_summary_and_latency.json"), "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("\nStep 3 research-grade training & evaluation complete! Outputs saved to:", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run research-grade Step 3 early warning training & evaluation")
    parser.add_argument("--input", default="results/full_phase2b_signals_10k.csv")
    parser.add_argument("--phase2b-dir", default="results/PHASE 2B")
    parser.add_argument("--output-dir", default="results/step3")
    parser.add_argument("--models-dir", default="src/earlywarning/models")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_step3(args.input, args.phase2b_dir, args.output_dir, args.models_dir, args.folds, args.seed)
