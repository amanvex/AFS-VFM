"""
AFS-VFM Compound Degradation Engine
===================================

Simulates realistic compound environmental and sensor failures by composing
multiple degradation transformations simultaneously.

Supports pre-defined real-world benchmark recipes as well as custom ad-hoc
chains with independent severity weighting.

Canonical Benchmark Recipes:
----------------------------
1. ``night_motion``:
   Low-light darkness + horizontal motion blur (automotive night driving).
2. ``adverse_weather``:
   Light attenuation + translucent rain/water spot occlusion + motion blur.
3. ``sensor_stress``:
   Pixelation/downscaling + motion blur + occlusion (drone/robotics bandwidth drop).
4. ``turbulent_flight``:
   3D perspective/viewpoint shear + motion blur (high-speed camera jitter).
"""

import copy
import numpy as np
from typing import Union, Sequence, Dict, Any, List

from . import transformations
from .utils import apply_transform_safely


COMPOUND_RECIPES: Dict[str, List[Dict[str, Any]]] = {
    "night_motion": [
        {"type": "lighting", "weight": 1.0},
        {"type": "motion_blur", "weight": 0.8},
    ],
    "adverse_weather": [
        {"type": "lighting", "weight": 0.7},
        {
            "type": "occlusion",
            "weight": 0.7,
            "params": {"mode": "irregular", "texture": "semi_transparent", "alpha": 0.75},
        },
        {"type": "motion_blur", "weight": 0.5},
    ],
    "sensor_stress": [
        {"type": "scale", "weight": 1.0},
        {"type": "motion_blur", "weight": 0.6},
        {"type": "occlusion", "weight": 0.5},
    ],
    "turbulent_flight": [
        {"type": "viewpoint", "weight": 1.0},
        {"type": "motion_blur", "weight": 0.7},
    ],
}


class CompoundDegradation:
    """Orchestrates chaining multiple degradation transformations onto an image."""

    _TRANSFORMS: dict = {
        "blur": transformations.motion_blur,
        "motion_blur": transformations.motion_blur,
        "occlusion": transformations.occlusion,
        "lighting": transformations.lighting,
        "low_light": transformations.lighting,
        "scale": transformations.scale,
        "pixelate": transformations.scale,
        "viewpoint": transformations.viewpoint,
        "shear": transformations.viewpoint,
        "gaussian_noise": transformations.gaussian_noise,
        "noise": transformations.gaussian_noise,
        "fog": transformations.fog_haze,
        "fog_haze": transformations.fog_haze,
        "haze": transformations.fog_haze,
        "contrast": transformations.contrast,
        "glare": transformations.contrast,
    }

    @classmethod
    def list_recipes(cls) -> List[str]:
        """Return list of canonical compound recipe names."""
        return sorted(COMPOUND_RECIPES.keys())

    @classmethod
    def parse_components(
        cls,
        spec: Union[str, Sequence[Union[str, Dict[str, Any]]]]
    ) -> List[Dict[str, Any]]:
        """Normalize recipe names, plus-separated strings, or lists into standardized component dicts."""
        if isinstance(spec, str):
            spec_key = spec.lower().strip()
            if not spec_key:
                raise ValueError("Compound degradation specification cannot be empty")
            if spec_key in COMPOUND_RECIPES:
                return copy.deepcopy(COMPOUND_RECIPES[spec_key])
            elif "+" in spec_key:
                parts = [p.strip() for p in spec_key.split("+") if p.strip()]
                if not parts:
                    raise ValueError("Compound degradation specification cannot be empty")
                return [{"type": p, "weight": 1.0} for p in parts]
            else:
                return [{"type": spec_key, "weight": 1.0}]

        if isinstance(spec, (bytes, bytearray)) or not isinstance(spec, Sequence):
            raise TypeError(f"Invalid component specification type: {type(spec)}")
        if not spec:
            raise ValueError("Component specification sequence cannot be empty")

        components: List[Dict[str, Any]] = []
        for item in spec:
            if isinstance(item, str):
                item_key = item.lower().strip()
                if not item_key:
                    raise ValueError("Component item string in sequence cannot be empty")
                components.append({"type": item_key, "weight": 1.0})
            elif isinstance(item, dict):
                if "type" not in item or not str(item["type"]).strip():
                    raise ValueError(f"Component dict must contain a non-empty 'type' key: {item}")
                comp = copy.deepcopy(item)
                comp["type"] = str(comp["type"]).lower().strip()
                raw_params = comp.get("params")
                if raw_params is not None and not isinstance(raw_params, dict):
                    raise TypeError(f"Component 'params' must be a dict or None, got {type(raw_params).__name__}")
                comp["params"] = raw_params if raw_params is not None else {}
                try:
                    w = float(comp.get("weight", 1.0))
                except (ValueError, TypeError):
                    raise ValueError(f"Invalid component weight: {comp.get('weight')}")
                if not np.isfinite(w):
                    raise ValueError(f"Component weight must be finite, got {w}")
                comp["weight"] = max(0.0, w)
                components.append(comp)
            else:
                raise ValueError(f"Invalid component specification: {item}")
        return components

    @classmethod
    def apply(
        cls,
        image: np.ndarray,
        severity: float,
        components: Union[str, Sequence[Union[str, Dict[str, Any]]]],
        **global_params
    ) -> np.ndarray:
        """Apply a compound sequence of transformations sequentially.

        Parameters
        ----------
        image : np.ndarray
            RGB uint8 array of shape (H, W, 3).
        severity : float
            Base progression severity in [0.0, 1.0].
        components : str or sequence
            Recipe name (e.g. 'night_motion'), plus-delimited string
            (e.g. 'lighting+motion_blur'), or list of component dicts.
        **global_params :
            Additional parameter overrides.

        Returns
        -------
        np.ndarray
            Compounded RGB uint8 image.
        """
        if image is None or getattr(image, "size", 0) == 0:
            raise ValueError("Input image cannot be None or empty")
        if not np.isfinite(severity):
            raise ValueError(f"severity must be finite, got {severity}")
        if severity <= 0.0:
            return image.copy()
        severity = min(1.0, float(severity))

        parsed_components = cls.parse_components(components)
        current = image.copy()

        for comp in parsed_components:
            comp_type = comp["type"]
            weight = float(comp.get("weight", 1.0))
            comp_sev = float(np.clip(severity * weight, 0.0, 1.0))
            if comp_sev <= 0.0:
                continue

            transform_fn = cls._TRANSFORMS.get(comp_type)
            if transform_fn is None:
                raise ValueError(
                    f"Unknown degradation type '{comp_type}'. Supported: {sorted(cls._TRANSFORMS.keys())}"
                )

            # Merge per-component params with global params
            kwargs = dict(comp.get("params", {}))
            kwargs.update(global_params)

            current = apply_transform_safely(transform_fn, current, comp_sev, **kwargs)

        return current
