"""
Track 2: Runtime Scene Quality Analyzer & Bounded Adaptive Detection Parameters.
Computes lightweight per-frame scene statistics (luminance, contrast, blur, approximate object scale)
and produces strictly clamped confidence thresholds, geometric min-area bounds, and conditional
CLAHE activation flags with full per-frame parameter logging for reproducibility.
"""

from collections import deque
from dataclasses import dataclass, asdict
import logging
from typing import Dict, Any, List, Optional, Tuple, Union
import cv2
import numpy as np

logger = logging.getLogger("EviGuard.SceneAnalyzer")


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, float(val)))


@dataclass
class AdaptiveParameters:
    """Bounded per-frame detector thresholds & preprocessing decisions."""
    luminance: float
    contrast: float
    blur: float
    object_scale: float
    lighting_condition: str  # dim, normal, bright_glare
    use_clahe: bool
    adaptive_enabled: bool

    phone_conf: float
    book_conf: float
    person_conf: float
    default_conf: float
    robust_phone_conf: float
    robust_book_conf: float

    phone_min_area: float
    book_min_area_custom: float
    book_min_area_coco: float
    chit_min_area: int
    chit_max_area: int

    lab_L_min: int
    lab_ring_delta: float
    hsv_v_min: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SceneQualityAnalyzer:
    """Measures frame illumination, contrast, sharpness, and scale to adapt thresholds safely."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        base_thresholds: Optional[Dict[str, float]] = None,
    ):
        cfg = config or {}
        base = base_thresholds or {}

        self.enabled = bool(cfg.get("enabled", True))
        self.log_parameters = bool(cfg.get("log_parameters", False))

        # Scene regime thresholds
        self.low_light_thresh = float(cfg.get("low_light_threshold", 85.0))
        self.high_glare_thresh = float(cfg.get("high_glare_threshold", 215.0))
        self.low_contrast_thresh = float(cfg.get("low_contrast_threshold", 36.0))
        self.blur_thresh = float(cfg.get("blur_threshold", 45.0))

        # Safe clamp bounds
        self.max_conf_delta = float(cfg.get("max_conf_delta", 0.06))
        self.conf_floor = float(cfg.get("conf_floor", 0.20))
        self.conf_ceil = float(cfg.get("conf_ceil", 0.75))
        self.scale_min = float(cfg.get("scale_min", 0.65))
        self.scale_max = float(cfg.get("scale_max", 1.35))
        self.phone_min_area_floor = float(cfg.get("phone_min_area_floor", 450.0))

        # Baseline anchors
        self.base_phone_conf = float(base.get("phone_conf", 0.28))
        self.base_book_conf = float(base.get("book_conf", 0.28))
        self.base_person_conf = float(base.get("person_conf", 0.28))
        self.base_default_conf = float(base.get("default_conf", 0.28))
        self.base_robust_phone_conf = float(base.get("robust_phone_conf", 0.35))
        self.base_robust_book_conf = float(base.get("robust_book_conf", 0.25))
        self.base_phone_min_area = float(base.get("phone_min_area", 1200.0))

        self.last_params: Optional[AdaptiveParameters] = None
        self.param_history: deque = deque(maxlen=120)

    def measure_scene(
        self,
        frame: np.ndarray,
        person_boxes: Optional[List[List[float]]] = None,
        face_box: Optional[Union[List[float], Tuple[float, ...]]] = None,
    ) -> Tuple[float, float, float, float]:
        """Returns (luminance, contrast, blur_laplacian_var, object_scale)."""
        if frame is None or frame.size == 0:
            return 128.0, 50.0, 100.0, 1.0

        h, w = frame.shape[:2]
        frame_area = float(max(1, h * w))

        # Downsample cleanly for ~0.4ms statistics regardless of camera resolution
        small = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA) if (w > 200 or h > 160) else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        luminance = float(np.mean(gray))
        contrast = float(np.std(gray))
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        # Approximate object scale from primary person bbox or face bbox relative to 640x480 nominal desk distance
        object_scale = 1.0
        res_scale = frame_area / float(640 * 480)
        if person_boxes:
            areas = [max(0.0, (b[2] - b[0]) * (b[3] - b[1])) for b in person_boxes if len(b) >= 4]
            if areas:
                max_ratio = max(areas) / frame_area
                # Nominal candidate occupies ~0.35 of frame area
                object_scale = (max_ratio / 0.35) ** 0.5
        elif face_box is not None and len(face_box) >= 4:
            f_area = max(0.0, (face_box[2] - face_box[0]) * (face_box[3] - face_box[1]))
            if f_area > 0:
                face_ratio = f_area / frame_area
                # Nominal face occupies ~0.045 of frame area
                object_scale = (face_ratio / 0.045) ** 0.5

        combined_scale = _clamp(object_scale * (res_scale ** 0.5), self.scale_min, self.scale_max)
        return round(luminance, 2), round(contrast, 2), round(blur, 2), round(combined_scale, 3)

    def _bound_conf(self, base: float, shift: float) -> float:
        bounded_shift = _clamp(shift, -self.max_conf_delta, self.max_conf_delta)
        low = max(self.conf_floor, base - self.max_conf_delta)
        high = min(self.conf_ceil, base + self.max_conf_delta)
        return round(_clamp(base + bounded_shift, low, high), 4)

    def analyze(
        self,
        frame: np.ndarray,
        person_boxes: Optional[List[List[float]]] = None,
        face_box: Optional[Union[List[float], Tuple[float, ...]]] = None,
        force_clahe: bool = False,
    ) -> AdaptiveParameters:
        """Measures scene and computes clamped runtime thresholds and CLAHE decision."""
        lum, con, blur, scale = self.measure_scene(frame, person_boxes=person_boxes, face_box=face_box)

        if not self.enabled:
            params = AdaptiveParameters(
                luminance=lum,
                contrast=con,
                blur=blur,
                object_scale=scale,
                lighting_condition="normal",
                use_clahe=bool(force_clahe),
                adaptive_enabled=False,
                phone_conf=self.base_phone_conf,
                book_conf=self.base_book_conf,
                person_conf=self.base_person_conf,
                default_conf=self.base_default_conf,
                robust_phone_conf=self.base_robust_phone_conf,
                robust_book_conf=self.base_robust_book_conf,
                phone_min_area=self.base_phone_min_area,
                book_min_area_custom=4000.0,
                book_min_area_coco=28000.0,
                chit_min_area=110,
                chit_max_area=9000,
                lab_L_min=145,
                lab_ring_delta=22.0,
                hsv_v_min=200,
            )
            self.last_params = params
            self.param_history.append(params.to_dict())
            return params

        is_dim = lum < self.low_light_thresh
        is_glare = lum > self.high_glare_thresh
        is_low_contrast = con < self.low_contrast_thresh
        is_blurry = blur < self.blur_thresh

        if is_dim:
            lighting = "dim"
        elif is_glare:
            lighting = "bright_glare"
        else:
            lighting = "normal"

        # Conditional CLAHE: only activate when low luminance, poor contrast, or flat bright glare needs local enhancement
        use_clahe = bool(force_clahe or is_dim or is_low_contrast or (is_glare and con < 45.0))

        # Bounded confidence shift
        conf_shift = 0.0
        if is_dim:
            conf_shift -= 0.04
        if is_blurry:
            conf_shift -= 0.02
        if is_glare and not is_low_contrast:
            conf_shift += 0.04

        phone_conf = self._bound_conf(self.base_phone_conf, conf_shift)
        book_conf = self._bound_conf(self.base_book_conf, conf_shift)
        person_conf = self._bound_conf(self.base_person_conf, min(0.0, conf_shift))
        default_conf = self._bound_conf(self.base_default_conf, conf_shift)
        robust_phone_conf = self._bound_conf(self.base_robust_phone_conf, conf_shift)
        robust_book_conf = self._bound_conf(self.base_robust_book_conf, conf_shift)

        # Bounded geometric min-area adaptation
        phone_min_area = round(max(self.phone_min_area_floor, self.base_phone_min_area * scale), 1)
        book_min_custom = round(_clamp(4000.0 * scale, 2500.0, 6500.0), 1)
        book_min_coco = round(_clamp(28000.0 * scale, 16000.0, 38000.0), 1)
        chit_min_area = int(_clamp(round(110.0 * scale), 75.0, 180.0))
        chit_max_area = int(_clamp(round(9000.0 * max(1.0, scale)), 7500.0, 13000.0))

        # Adaptive LAB / HSV chit sensitivity
        lab_l_min = int(_clamp(round(145.0 + (lum - 125.0) * 0.25), 118.0, 165.0))
        lab_ring_delta = round(_clamp(22.0 + (lum - 125.0) * 0.04, 15.0, 26.0), 1)
        hsv_v_min = int(_clamp(round(200.0 + (lum - 125.0) * 0.30), 160.0, 215.0))

        params = AdaptiveParameters(
            luminance=lum,
            contrast=con,
            blur=blur,
            object_scale=scale,
            lighting_condition=lighting,
            use_clahe=use_clahe,
            adaptive_enabled=True,
            phone_conf=phone_conf,
            book_conf=book_conf,
            person_conf=person_conf,
            default_conf=default_conf,
            robust_phone_conf=robust_phone_conf,
            robust_book_conf=robust_book_conf,
            phone_min_area=phone_min_area,
            book_min_area_custom=book_min_custom,
            book_min_area_coco=book_min_coco,
            chit_min_area=chit_min_area,
            chit_max_area=chit_max_area,
            lab_L_min=lab_l_min,
            lab_ring_delta=lab_ring_delta,
            hsv_v_min=hsv_v_min,
        )

        self.last_params = params
        self.param_history.append(params.to_dict())
        if self.log_parameters:
            logger.info(
                "AdaptiveParams lighting=%s lum=%.1f con=%.1f blur=%.1f scale=%.2f clahe=%s phone_conf=%.3f min_area=%.1f",
                lighting, lum, con, blur, scale, use_clahe, phone_conf, phone_min_area,
            )
        return params
