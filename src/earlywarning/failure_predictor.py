"""
AFS-VFM Phase 3B — Failure Predictor
======================================
The main predictor class that assesses model health based on internal signals
and triggers warnings when failure is predicted.

Usage:
    from src.earlywarning.failure_predictor import FailurePredictor
    predictor = FailurePredictor()
    result = predictor.assess("dinov2", {"top1_confidence": 0.45, "logit_margin": 0.2})
"""

import os, json
from typing import Dict, Optional, List, Any, Union
import numpy as np


class FailurePredictor:
    """
    Monitors internal model signals during inference and predicts failure
    based on learned thresholds from Phase 2C analysis.

    Status levels:
        OK       — All signals within normal range
        WARNING  — One or more signals below warning threshold
        CRITICAL — One or more signals below critical threshold
    """

    def __init__(
        self,
        thresholds_path: Optional[str] = None,
        mode: str = "heuristic",
        models_dir: Optional[str] = None,
    ) -> None:
        self.mode = str(mode or "").lower().strip()
        if self.mode not in ("heuristic", "learned", "hybrid"):
            raise ValueError(
                f"Unknown mode '{mode}'. Expected one of: 'heuristic', 'learned', 'hybrid'"
            )
        if thresholds_path is None or not str(thresholds_path).strip():
            thresholds_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "thresholds.json"
            )
        if not os.path.exists(thresholds_path):
            raise FileNotFoundError(
                f"Thresholds file not found: {thresholds_path}\n"
                "Run: python -m src.earlywarning.learn_thresholds"
            )
        with open(thresholds_path, "r", encoding="utf-8") as f:
            self.thresholds: Dict[str, Any] = json.load(f)

        self.models_dir = models_dir or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "models"
        )
        self._learned_predictors: Dict[str, Any] = {}

    def reset(self) -> None:
        """Reset temporal feature history across all active learned predictors."""
        for predictor in self._learned_predictors.values():
            if hasattr(predictor, "reset"):
                predictor.reset()

    def _get_learned_predictor(self, model_name: str) -> Optional[Any]:
        """Lazy-load learned predictor for the specified model architecture.

        Parameters
        ----------
        model_name : str
            Canonical architecture identifier (e.g. 'dinov2', 'clip', 'detr').

        Returns
        -------
        Optional[LearnedFailurePredictor]
            Loaded predictor instance if model bundle exists on disk, else None.
        """
        model = str(model_name or "").lower().strip()
        if not model:
            return None
        if model in self._learned_predictors:
            return self._learned_predictors[model]

        model_file = os.path.join(self.models_dir, f"{model}_learned_predictor.joblib")
        if os.path.exists(model_file):
            from .learned_predictor import LearnedFailurePredictor
            predictor = LearnedFailurePredictor.load(model_file)
            self._learned_predictors[model] = predictor
            return predictor
        return None

    def assess(self, model_name: str, signals_dict: Dict[str, float]) -> Dict[str, Any]:
        """
        Assess current model health based on signal values.

        Args:
            model_name: One of 'dinov2', 'clip', 'detr'
            signals_dict: Dict mapping signal names to current values,
                          e.g. {"top1_confidence": 0.45, "logit_margin": 0.2}

        Returns:
            dict with keys:
                status: "OK" | "WARNING" | "CRITICAL"
                failure_probability: float (0-1)
                estimated_frames_to_failure: int or None
                triggering_signals: list of signal names that triggered
                signal_details: per-signal breakdown
                recommendation: str
        """
        model = str(model_name or "").lower().strip()
        if signals_dict is None:
            signals_dict = {}
        elif not isinstance(signals_dict, dict):
            raise TypeError(f"signals_dict must be a dict or None, got {type(signals_dict).__name__}")

        # If learned mode is enabled, evaluate multivariate machine learning classifier
        if self.mode in ("learned", "hybrid"):
            learned_pred = self._get_learned_predictor(model)
            if learned_pred is not None:
                model_type = "detection" if model == "detr" else "classification"
                res = learned_pred.assess(signals_dict, model_type=model_type)
                # Map imminent hazard to estimated frames to failure
                if res["status"] == "CRITICAL":
                    est_frames = 1
                elif res["status"] == "WARNING":
                    est_frames = 3
                else:
                    est_frames = None

                return {
                    "status": res["status"],
                    "failure_probability": res["failure_probability"],
                    "estimated_frames_to_failure": est_frames,
                    "triggering_signals": res["triggering_signals"],
                    "signal_details": res["signal_details"],
                    "recommendation": res["recommendation"],
                    "mode": "learned",
                    "classifier_type": res.get("classifier_type", "gradient_boosting"),
                }
            elif self.mode == "learned":
                return {
                    "status": "UNKNOWN",
                    "failure_probability": 0.0,
                    "estimated_frames_to_failure": None,
                    "triggering_signals": [],
                    "signal_details": {},
                    "recommendation": f"Learned model not found for '{model_name}' in {self.models_dir}",
                }

        if model not in self.thresholds:
            return {
                "status": "UNKNOWN",
                "failure_probability": 0.0,
                "estimated_frames_to_failure": None,
                "triggering_signals": [],
                "signal_details": {},
                "recommendation": f"No thresholds available for model '{model_name}'",
            }

        model_thresholds = self.thresholds[model]
        triggering_warning = []
        triggering_critical = []
        signal_details = {}
        probabilities = []

        for signal_name, value in signals_dict.items():
            if signal_name not in model_thresholds or value is None:
                continue
            try:
                value = float(value)
                if np.isnan(value) or np.isinf(value):
                    continue
            except (ValueError, TypeError):
                continue

            thr = model_thresholds[signal_name]
            warn_thr = thr["warning_threshold"]
            crit_thr = thr["critical_threshold"]
            opt_thr = thr["optimal_threshold"]

            # Determine signal status
            if value <= crit_thr:
                sig_status = "CRITICAL"
                triggering_critical.append(signal_name)
            elif value <= warn_thr:
                sig_status = "WARNING"
                triggering_warning.append(signal_name)
            else:
                sig_status = "OK"

            # Estimate failure probability using normalized distance from optimal threshold:
            # Maps to linear probability ramp in [0.5, 1.0] below optimal threshold,
            # and decays into [0.05, 0.5) when healthy and above optimal threshold.
            if opt_thr != 0:
                if value >= opt_thr:
                    distance_ratio = min(1.0, (value - opt_thr) / abs(opt_thr))
                    prob = max(0.05, 0.5 - distance_ratio * 0.45)
                else:
                    distance_ratio = min(1.0, (opt_thr - value) / abs(opt_thr))
                    prob = min(1.0, 0.5 + distance_ratio * 0.5)
            else:
                prob = 0.5 if value < 0 else 0.1

            probabilities.append(prob)
            signal_details[signal_name] = {
                "value": round(value, 6),
                "status": sig_status,
                "warning_threshold": round(warn_thr, 4),
                "critical_threshold": round(crit_thr, 4),
                "failure_probability": round(prob, 4),
            }

        # Overall status
        if triggering_critical:
            status = "CRITICAL"
            est_frames = 1
        elif triggering_warning:
            status = "WARNING"
            est_frames = 3
        elif len(signal_details) == 0:
            status = "UNKNOWN"
            est_frames = None
        else:
            status = "OK"
            est_frames = None

        # Overall probability
        failure_prob = max(probabilities) if probabilities else 0.0

        # Recommendation
        all_triggering = triggering_critical + triggering_warning
        if status == "CRITICAL":
            rec = (f"CRITICAL: Failure imminent. Signals {all_triggering} are below "
                   f"critical thresholds. Consider using fallback model or ensemble.")
        elif status == "WARNING":
            rec = (f"WARNING: Failure predicted in ~{est_frames} frames. "
                   f"Signals {all_triggering} are degrading. Monitor closely.")
        elif status == "UNKNOWN":
            rec = "No monitored signals matched active model thresholds."
        else:
            rec = "All signals within normal range. Prediction likely reliable."

        return {
            "status": status,
            "failure_probability": round(failure_prob, 4),
            "estimated_frames_to_failure": est_frames,
            "triggering_signals": all_triggering,
            "signal_details": signal_details,
            "recommendation": rec,
        }

    def assess_trajectory(
        self,
        model_name: str,
        signal_history: List[Dict[str, float]],
    ) -> Dict[str, Any]:
        """
        Assess a full trajectory (list of signal dicts across frames).
        Returns per-frame assessments and identifies the first warning frame.
        """
        if signal_history is None:
            signal_history = []
        elif not isinstance(signal_history, (list, tuple)):
            raise TypeError(f"signal_history must be a list or tuple, got {type(signal_history).__name__}")

        normalized_model = str(model_name or "").lower().strip()
        if self.mode in ("learned", "hybrid"):
            learned_pred = self._get_learned_predictor(normalized_model)
            if learned_pred is not None:
                learned_pred.reset()

        results = []
        first_warning = None
        first_critical = None

        for frame_idx, signals in enumerate(signal_history):
            assessment = self.assess(model_name, signals)
            assessment["frame"] = frame_idx + 1
            results.append(assessment)

            # Any alert (WARNING or CRITICAL) marks the onset of failure anticipation
            if assessment["status"] in ("WARNING", "CRITICAL") and first_warning is None:
                first_warning = frame_idx + 1
            if assessment["status"] == "CRITICAL" and first_critical is None:
                first_critical = frame_idx + 1

        return {
            "trajectory": results,
            "first_warning_frame": first_warning,
            "first_critical_frame": first_critical,
            "total_frames": len(signal_history),
        }
