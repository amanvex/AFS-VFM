"""
AFS-VFM Early Warning Feature Extraction
=========================================
Extracts static latent signals and kinematic temporal features (velocity,
acceleration, rolling window statistics) from trajectory sequences or streaming frames.
"""

from typing import List, Dict, Any, Optional, Tuple
from collections import deque
import numpy as np
import pandas as pd


CORE_FEATURE_NAMES = [
    "confidence",
    "margin",
    "cosine_sim",
    "l2_distance",
    "delta_confidence",
    "delta_margin",
    "delta_cosine_sim",
    "delta_l2",
    "accel_cosine_sim",
    "rolling_mean_confidence",
    "rolling_std_confidence",
    "rolling_mean_cosine_sim",
]


class TemporalFeatureExtractor:
    """
    Extracts dynamic failure indicators from model signals.
    Supports both batch DataFrame processing and online streaming evaluation.
    """

    def __init__(self, window_size: Optional[int] = 3) -> None:
        if isinstance(window_size, bool):
            raise ValueError(f"window_size must be an integer, got bool ({window_size!r})")
        self.window_size = max(1, 3 if window_size is None else int(window_size))
        self.history: deque = deque(maxlen=max(self.window_size, 3))
        self.feature_names = list(CORE_FEATURE_NAMES)

    def reset(self) -> None:
        """Reset online stream history for a new trajectory/session."""
        self.history.clear()

    @staticmethod
    def _extract_base_signals(signals: Dict[str, Any], model_type: str = "classification") -> Dict[str, float]:
        """Normalize signal keys across classification (DINOv2/CLIP) and detection (DETR)."""
        if signals is None:
            signals = {}
        # Confidence
        if "top1_confidence" in signals and signals["top1_confidence"] is not None:
            conf = float(signals["top1_confidence"])
        elif "top_detection_confidence" in signals and signals["top_detection_confidence"] is not None:
            conf = float(signals["top_detection_confidence"])
        elif "confidence" in signals and signals["confidence"] is not None:
            conf = float(signals["confidence"])
        else:
            conf = 0.5
        if np.isnan(conf) or np.isinf(conf):
            conf = 0.5
        conf = float(np.clip(conf, 0.0, 1.0))

        # Margin / Objectness
        if "logit_margin" in signals and signals["logit_margin"] is not None and np.isfinite(signals["logit_margin"]):
            margin = float(signals["logit_margin"])
        elif "objectness" in signals and signals["objectness"] is not None and np.isfinite(signals["objectness"]):
            margin = float(signals["objectness"])
        elif "margin" in signals and signals["margin"] is not None and np.isfinite(signals["margin"]):
            margin = float(signals["margin"])
        else:
            margin = 0.0

        # Cosine similarity
        cos_sim = signals.get("cosine_sim", 1.0)
        if cos_sim is None or not np.isfinite(cos_sim):
            cos_sim = 1.0
        else:
            cos_sim = float(np.clip(float(cos_sim), -1.0, 1.0))

        # L2 distance
        l2 = signals.get("l2_distance", 0.0)
        if l2 is None or not np.isfinite(l2):
            l2 = 0.0
        else:
            l2 = max(0.0, float(l2))

        return {
            "confidence": conf,
            "margin": margin,
            "cosine_sim": cos_sim,
            "l2_distance": l2,
        }

    def update(self, signals: Dict[str, Any], model_type: str = "classification") -> np.ndarray:
        """
        Process a single streaming frame and return the extracted feature vector.

        Args:
            signals: Dictionary containing current frame signals
            model_type: 'classification' or 'detection'

        Returns:
            1D numpy array of shape (len(CORE_FEATURE_NAMES),)
        """
        eff_model_type = str(model_type or "classification").lower().strip()
        base = self._extract_base_signals(signals, model_type=eff_model_type)
        self.history.append(base)

        conf = base["confidence"]
        margin = base["margin"]
        cos_sim = base["cosine_sim"]
        l2 = base["l2_distance"]

        # 1st-order differences (velocity)
        if len(self.history) >= 2:
            prev = self.history[-2]
            d_conf = conf - prev["confidence"]
            d_margin = margin - prev["margin"]
            d_cos = cos_sim - prev["cosine_sim"]
            d_l2 = l2 - prev["l2_distance"]
        else:
            d_conf = 0.0
            d_margin = 0.0
            d_cos = 0.0
            d_l2 = 0.0

        # 2nd-order difference (acceleration of drift)
        if len(self.history) >= 3:
            prev = self.history[-2]
            prev2 = self.history[-3]
            prev_d_cos = prev["cosine_sim"] - prev2["cosine_sim"]
            accel_cos = d_cos - prev_d_cos
        else:
            accel_cos = 0.0

        # Rolling window statistics
        conf_history = [h["confidence"] for h in self.history]
        cos_history = [h["cosine_sim"] for h in self.history]

        roll_mean_conf = float(np.mean(conf_history))
        raw_std = float(np.std(conf_history)) if len(conf_history) > 1 else 0.0
        roll_std_conf = max(0.0, float(np.nan_to_num(raw_std, nan=0.0)))
        roll_mean_cos = float(np.mean(cos_history))

        features = np.array([
            conf,
            margin,
            cos_sim,
            l2,
            d_conf,
            d_margin,
            d_cos,
            d_l2,
            accel_cos,
            roll_mean_conf,
            roll_std_conf,
            roll_mean_cos,
        ], dtype=np.float32)

        return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    @classmethod
    def extract_batch(
        cls,
        df: pd.DataFrame,
        group_cols: Optional[List[str]] = None,
        sort_col: str = "frame",
    ) -> pd.DataFrame:
        """
        Extract dynamic kinematic features across an entire offline benchmark DataFrame.

        Args:
            df: DataFrame containing benchmark trajectory data
            group_cols: Columns defining an individual trajectory (default: ['image', 'degradation', 'model'])
            sort_col: Temporal sequence column (default: 'frame')

        Returns:
            DataFrame augmented with CORE_FEATURE_NAMES columns
        """
        if df is None:
            raise ValueError("Input DataFrame cannot be None")
        if df.empty:
            data = df.copy()
            for col in CORE_FEATURE_NAMES:
                data[col] = pd.Series(dtype=np.float32)
            return data

        if group_cols is None:
            available_groups = [c for c in ["image", "degradation", "model"] if c in df.columns]
            group_cols = available_groups if available_groups else ["image"]
        elif isinstance(group_cols, str):
            group_cols = [group_cols]
        group_cols = [c for c in group_cols if c in df.columns]
        if not group_cols:
            raise ValueError("DataFrame must contain at least one grouping column (e.g. 'image')")

        sort_by = [c for c in group_cols if c in df.columns]
        if sort_col in df.columns:
            sort_by.append(sort_col)
        data = df.sort_values(by=sort_by).copy() if sort_by else df.copy()

        # Extract normalized base signals
        if "top1_confidence" in data.columns:
            conf_series = data["top1_confidence"].fillna(data.get("top_detection_confidence", 0.5))
        elif "top_detection_confidence" in data.columns:
            conf_series = data["top_detection_confidence"].fillna(0.5)
        else:
            conf_series = pd.Series(0.5, index=data.index)

        if "logit_margin" in data.columns:
            margin_series = data["logit_margin"].fillna(data.get("objectness", 0.0))
        elif "objectness" in data.columns:
            margin_series = data["objectness"].fillna(0.0)
        else:
            margin_series = pd.Series(0.0, index=data.index)

        cos_series = data["cosine_sim"].fillna(1.0) if "cosine_sim" in data.columns else pd.Series(1.0, index=data.index)
        l2_series = data["l2_distance"].fillna(0.0) if "l2_distance" in data.columns else pd.Series(0.0, index=data.index)

        conf_arr = pd.to_numeric(conf_series, errors="coerce").to_numpy(dtype=np.float64)
        conf_arr = np.where(np.isfinite(conf_arr), conf_arr, 0.5)
        data["confidence"] = np.clip(conf_arr, 0.0, 1.0)

        margin_arr = pd.to_numeric(margin_series, errors="coerce").to_numpy(dtype=np.float64)
        data["margin"] = np.where(np.isfinite(margin_arr), margin_arr, 0.0)

        cos_arr = pd.to_numeric(cos_series, errors="coerce").to_numpy(dtype=np.float64)
        cos_arr = np.where(np.isfinite(cos_arr), cos_arr, 1.0)
        data["cosine_sim"] = np.clip(cos_arr, -1.0, 1.0)

        l2_arr = pd.to_numeric(l2_series, errors="coerce").to_numpy(dtype=np.float64)
        l2_arr = np.where(np.isfinite(l2_arr), l2_arr, 0.0)
        data["l2_distance"] = np.maximum(0.0, l2_arr)

        grouped = data.groupby(group_cols, sort=False)

        # 1st order velocity differences (leave NaN for true 2nd diff)
        data["delta_confidence"] = grouped["confidence"].diff()
        data["delta_margin"] = grouped["margin"].diff()
        data["delta_cosine_sim"] = grouped["cosine_sim"].diff()
        data["delta_l2"] = grouped["l2_distance"].diff()

        # 2nd order acceleration computed on un-filled velocities
        grouped_del = data.groupby(group_cols, sort=False)
        data["accel_cosine_sim"] = grouped_del["delta_cosine_sim"].diff().fillna(0.0)

        # Now fill NaN for initial boundary frames
        data["delta_confidence"] = data["delta_confidence"].fillna(0.0)
        data["delta_margin"] = data["delta_margin"].fillna(0.0)
        data["delta_cosine_sim"] = data["delta_cosine_sim"].fillna(0.0)
        data["delta_l2"] = data["delta_l2"].fillna(0.0)

        # Rolling window stats (window=3, ddof=0 to match numpy streaming std)
        data["rolling_mean_confidence"] = grouped["confidence"].rolling(window=3, min_periods=1).mean().reset_index(level=list(range(len(group_cols))), drop=True)
        data["rolling_std_confidence"] = grouped["confidence"].rolling(window=3, min_periods=1).std(ddof=0).fillna(0.0).clip(lower=0.0).reset_index(level=list(range(len(group_cols))), drop=True)
        data["rolling_mean_cosine_sim"] = grouped["cosine_sim"].rolling(window=3, min_periods=1).mean().reset_index(level=list(range(len(group_cols))), drop=True)

        return data
