"""
Track 4: Closed-Loop Proctor Verdict Risk Calibration Engine.
Aggregates proctor verdicts from SQLite by violation type, enforces minimum sample safeguards
and bounded adjustments (+/-30% around baseline, floored at 15.0, capped at 100.0), records
calibration snapshots, and safely hot-reloads calibrated weights into config.yaml & runtime objects.
"""

import copy
import logging
import os
from typing import Dict, Any, Optional, Tuple
import yaml

logger = logging.getLogger("EviGuard.Calibration")


CANONICAL_WEIGHT_KEYS = (
    "cell_phone",
    "unauthorized_notes",
    "smart_watch",
    "multiple_persons",
    "face_absent",
    "hand_signalling",
    "gaze_deviation",
    "head_pose_deviation",
)

DEFAULT_BASELINE_WEIGHTS: Dict[str, float] = {
    "cell_phone": 95.0,
    "unauthorized_notes": 90.0,
    "smart_watch": 85.0,
    "multiple_persons": 90.0,
    "face_absent": 85.0,
    "hand_signalling": 65.0,
    "gaze_deviation": 35.0,
    "head_pose_deviation": 35.0,
    "suspicious_downward_gaze": 65.0,
}


def normalize_violation_to_weight_key(violation_type: str) -> str:
    """Maps logged DB Incident.violation_type strings to canonical risk_engine.weights keys."""
    v = str(violation_type or "").upper().strip()
    if any(k in v for k in ("PHONE", "MOBILE")):
        return "cell_phone"
    if any(k in v for k in ("BOOK", "NOTE", "CHIT", "PAPER", "UNAUTHORIZED EXAM MATERIAL", "UNAUTHORIZED_MATERIAL")):
        return "unauthorized_notes"
    if any(k in v for k in ("WATCH", "ELECTRONIC", "LAPTOP", "HEADPHONE", "SMART_WATCH")):
        return "smart_watch"
    if "MULTIPLE_PERSONS" in v or "INTRUDER" in v:
        return "multiple_persons"
    if "ABSENT" in v:
        return "face_absent"
    if any(k in v for k in ("SIGNALLING", "GESTURE", "SUSPICIOUS_DOWNWARD")):
        return "hand_signalling"
    if "HEAD_POSE" in v:
        return "head_pose_deviation"
    if any(k in v for k in ("GAZE", "HEAD_TURN", "LOOKAWAY")):
        return "gaze_deviation"
    return v.lower()


class VerdictCalibrator:
    """Computes bounded risk weight calibrations from proctor verdict history."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        self.min_verdicts = int(cfg.get("min_verdicts", 5))
        self.max_delta_pct = float(cfg.get("max_delta_pct", 0.30))
        self.weight_floor = float(cfg.get("weight_floor", 15.0))
        self.weight_ceil = float(cfg.get("weight_ceil", 100.0))
        self.dismissed_mode = str(cfg.get("dismissed_mode", "exclude")).lower()
        self.target_fp_tolerance = float(cfg.get("target_fp_tolerance", 0.20))
        self.max_positive_boost_pct = float(cfg.get("max_positive_boost_pct", 0.10))

    def aggregate_verdicts(self, db_manager: Any, dismissed_mode: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
        """Aggregates CONFIRMED, FALSE_POSITIVE, DISMISSED, and PENDING verdicts grouped by weight key."""
        mode = (dismissed_mode or self.dismissed_mode).lower()
        return db_manager.aggregate_verdicts_by_violation(
            dismissed_mode=mode,
            normalizer=normalize_violation_to_weight_key,
        )

    def _bounds_for(self, baseline_weight: float) -> Tuple[float, float]:
        low = max(self.weight_floor, baseline_weight * (1.0 - self.max_delta_pct))
        high = min(self.weight_ceil, baseline_weight * (1.0 + self.max_delta_pct))
        if low > high:
            low = min(self.weight_ceil, self.weight_floor)
            high = self.weight_ceil
        return round(low, 2), round(high, 2)

    def propose_calibration(
        self,
        db_manager: Any,
        current_weights: Dict[str, float],
        baseline_weights: Optional[Dict[str, float]] = None,
        dismissed_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Generates bounded weight proposals from aggregated proctor verdicts.
        Enforces `min_verdicts` safeguard (excluding PENDING) and +/-30% bounds around baseline.
        """
        verdict_stats = self.aggregate_verdicts(db_manager, dismissed_mode=dismissed_mode)
        base_map = dict(DEFAULT_BASELINE_WEIGHTS)
        if baseline_weights:
            base_map.update({k: float(v) for k, v in baseline_weights.items()})

        old_weights = {k: float(current_weights.get(k, base_map.get(k, 50.0))) for k in set(base_map) | set(current_weights)}
        proposed_weights = dict(old_weights)
        per_key_report: Dict[str, Dict[str, Any]] = {}
        changed_keys = []

        all_keys = sorted(set(old_weights.keys()) | set(verdict_stats.keys()))
        for key in all_keys:
            cur_w = float(old_weights.get(key, base_map.get(key, 50.0)))
            base_w = float(base_map.get(key, cur_w))
            low_b, high_b = self._bounds_for(base_w)
            stat = verdict_stats.get(
                key,
                {
                    "violation_type": key,
                    "confirmed": 0,
                    "false_positive": 0,
                    "dismissed": 0,
                    "pending": 0,
                    "total_logged": 0,
                    "evaluable_count": 0,
                    "fp_rate": 0.0,
                },
            )

            evaluable = int(stat["evaluable_count"])
            fp_rate = float(stat["fp_rate"])

            if evaluable < self.min_verdicts:
                target_w = cur_w
                status = f"SKIPPED (< {self.min_verdicts} evaluable verdicts)"
            else:
                if fp_rate > self.target_fp_tolerance:
                    # Proportionally reduce weight toward -30% bound as FP rate rises toward 1.0
                    excess_ratio = (fp_rate - self.target_fp_tolerance) / max(1e-6, 1.0 - self.target_fp_tolerance)
                    excess_ratio = min(1.0, max(0.0, excess_ratio))
                    raw_target = base_w * (1.0 - self.max_delta_pct * excess_ratio)
                    status = "ATTENUATED (HIGH FP RATE)"
                elif fp_rate < (self.target_fp_tolerance * 0.5):
                    # Mildly reinforce high-precision cues, bounded cleanly within +10% (and +/-30% cap)
                    precision_ratio = 1.0 - (fp_rate / max(1e-6, self.target_fp_tolerance * 0.5))
                    raw_target = base_w * (1.0 + min(self.max_positive_boost_pct, self.max_delta_pct) * precision_ratio)
                    status = "REINFORCED (LOW FP RATE)"
                else:
                    raw_target = base_w
                    status = "STABLE (WITHIN TOLERANCE)"

                target_w = round(max(low_b, min(high_b, raw_target)), 2)

            proposed_weights[key] = target_w
            delta = round(target_w - cur_w, 2)
            if abs(delta) >= 0.01:
                changed_keys.append(key)

            per_key_report[key] = {
                "weight_key": key,
                "baseline_weight": round(base_w, 2),
                "current_weight": round(cur_w, 2),
                "proposed_weight": round(target_w, 2),
                "delta": delta,
                "min_allowed": low_b,
                "max_allowed": high_b,
                "evaluable_verdicts": evaluable,
                "confirmed": stat["confirmed"],
                "false_positive": stat["false_positive"],
                "dismissed": stat["dismissed"],
                "pending": stat["pending"],
                "fp_rate": fp_rate,
                "decision": status,
            }

        return {
            "old_weights": old_weights,
            "proposed_weights": proposed_weights,
            "changed_keys": changed_keys,
            "has_changes": len(changed_keys) > 0,
            "per_key_report": per_key_report,
            "verdict_stats": verdict_stats,
            "min_verdicts": self.min_verdicts,
            "dismissed_mode": (dismissed_mode or self.dismissed_mode).lower(),
        }

    def apply_calibration(
        self,
        db_manager: Any,
        proposed_weights: Dict[str, float],
        verdict_stats: Optional[Dict[str, Any]] = None,
        old_weights: Optional[Dict[str, float]] = None,
        config_path: str = "config.yaml",
        pipeline: Optional[Any] = None,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Merges calibrated weights into config.yaml, saves a snapshot, and hot-reloads the live pipeline."""
        cfg = self._load_yaml(config_path)
        risk_sec = cfg.setdefault("risk_engine", {})
        weights_sec = risk_sec.setdefault("weights", {})
        prev_weights = dict(old_weights) if old_weights is not None else {k: float(v) for k, v in weights_sec.items()}

        # Persist initial baseline weights in config once if not already recorded
        cal_sec = cfg.setdefault("calibration", {})
        if "baseline_weights" not in cal_sec:
            baseline_seed = dict(DEFAULT_BASELINE_WEIGHTS)
            baseline_seed.update({k: float(v) for k, v in prev_weights.items()})
            cal_sec["baseline_weights"] = baseline_seed

        for k, v in proposed_weights.items():
            weights_sec[k] = round(float(v), 2)

        self._save_yaml(config_path, cfg)

        snap = db_manager.save_calibration_snapshot(
            action="APPLY",
            status="APPLIED",
            verdict_stats=verdict_stats or {},
            old_weights=prev_weights,
            new_weights={k: float(v) for k, v in weights_sec.items()},
            notes=notes or "Applied verdict-based risk weight calibration.",
        )

        if pipeline is not None and hasattr(pipeline, "apply_runtime_settings"):
            pipeline.apply_runtime_settings(cfg)

        return {"config": cfg, "snapshot": snap.to_dict()}

    def reset_calibration(
        self,
        db_manager: Any,
        baseline_weights: Optional[Dict[str, float]] = None,
        config_path: str = "config.yaml",
        pipeline: Optional[Any] = None,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Restores baseline weights in config.yaml, logs a RESET snapshot, and hot-reloads live pipeline."""
        cfg = self._load_yaml(config_path)
        risk_sec = cfg.setdefault("risk_engine", {})
        weights_sec = risk_sec.setdefault("weights", {})
        prev_weights = {k: float(v) for k, v in weights_sec.items()}

        cal_sec = cfg.get("calibration", {})
        restore_map = dict(DEFAULT_BASELINE_WEIGHTS)
        if isinstance(cal_sec.get("baseline_weights"), dict):
            restore_map.update({k: float(v) for k, v in cal_sec["baseline_weights"].items()})
        if baseline_weights:
            restore_map.update({k: float(v) for k, v in baseline_weights.items()})

        for k in set(weights_sec.keys()) | set(restore_map.keys()):
            if k in restore_map:
                weights_sec[k] = round(float(restore_map[k]), 2)

        self._save_yaml(config_path, cfg)

        snap = db_manager.save_calibration_snapshot(
            action="RESET",
            status="RESET",
            verdict_stats={},
            old_weights=prev_weights,
            new_weights={k: float(v) for k, v in weights_sec.items()},
            notes=notes or "Reset risk weights to baseline configuration.",
        )

        if pipeline is not None and hasattr(pipeline, "apply_runtime_settings"):
            pipeline.apply_runtime_settings(cfg)

        return {"config": cfg, "snapshot": snap.to_dict()}

    @staticmethod
    def _load_yaml(config_path: str) -> Dict[str, Any]:
        if not config_path:
            raise ValueError("A configuration path is required for calibration.")
        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"Calibration configuration file does not exist: {config_path}")
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
        except (OSError, yaml.YAMLError) as exc:
            logger.exception("Failed to read calibration configuration from %s", config_path)
            raise ValueError(f"Invalid or unreadable calibration configuration: {config_path}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"Calibration configuration must contain a YAML mapping: {config_path}")
        return data

    @staticmethod
    def _save_yaml(config_path: str, data: Dict[str, Any]):
        if not config_path:
            return
        parent = os.path.dirname(os.path.abspath(config_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(copy.deepcopy(data), f, sort_keys=False)
