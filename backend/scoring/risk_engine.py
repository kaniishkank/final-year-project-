"""
Dynamic Risk & Threat Scoring Engine Module
Computes real-time threat scores and risk levels across standardized bands:
- Phone detected -> CRITICAL, score >= 90
- Notes detected -> CRITICAL, score >= 90
- Student writing (looking down) -> NORMAL, score <= 10
- Hand raised + signalling -> SUSPICIOUS, 60 <= score <= 70
- Gaze diversion -> MONITOR, 30 <= score <= 40
- No violations -> NORMAL, score = 0
"""

from dataclasses import dataclass, field
import time
from typing import Dict, Any, List, Optional
from ..detection.base import DetectionResult
from ..pose.pose_gaze import PoseGazeResult


@dataclass
class RiskAssessment:
    """Comprehensive risk evaluation for the current frame."""
    raw_score: float
    smoothed_score: float
    risk_level: str  # NORMAL, MONITOR, SUSPICIOUS, CRITICAL
    active_violations: List[str]
    violation_factors: Dict[str, float]
    is_incident_triggered: bool
    primary_violation: Optional[str]
    student_id: int = 1
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_score": round(self.raw_score, 1),
            "smoothed_score": round(self.smoothed_score, 1),
            "risk_level": self.risk_level,
            "active_violations": self.active_violations,
            "violation_factors": {k: round(v, 1) for k, v in self.violation_factors.items()},
            "is_incident_triggered": self.is_incident_triggered,
            "primary_violation": self.primary_violation,
            "student_id": self.student_id,
            "timestamp": self.timestamp,
        }


class RiskEngine:
    """Computes dynamic threat scores and classifies incidents into NORMAL, MONITOR, SUSPICIOUS, and CRITICAL."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        
        # Calibrated Threat Weights
        weights_cfg = self.config.get("weights", {})
        self.w_phone = float(weights_cfg.get("cell_phone", 95.0))             # 95 CRITICAL (70-95 range)
        self.w_notes = float(weights_cfg.get("unauthorized_notes", 90.0))      # 90 CRITICAL (70-95 range)
        self.w_watch = float(weights_cfg.get("smart_watch", 85.0))             # 85 CRITICAL (70-95 range)
        self.w_laptop = float(weights_cfg.get("laptop", 90.0))                 # 90 CRITICAL (70-95 range)
        self.w_multiple_persons = float(weights_cfg.get("multiple_persons", 90.0))
        self.w_face_absent = float(weights_cfg.get("face_absent", 85.0))
        self.w_hand_signalling = float(weights_cfg.get("hand_signalling", 65.0)) # 60-70 SUSPICIOUS
        self.w_gaze = float(weights_cfg.get("gaze_deviation", 35.0))           # 35 MONITOR (strictly below 40)
        self.w_head_pose = float(weights_cfg.get("head_pose_deviation", 35.0))

        # Preserve initial baseline weights for bounded calibration / reset
        self._baseline_weights: Dict[str, float] = self.get_weights()

        # Temporal Parameters
        self.decay_rate = float(self.config.get("decay_rate", 0.88))
        self.accumulation_rate = float(self.config.get("accumulation_rate", 0.55))

        # Thresholds
        thresholds_cfg = self.config.get("thresholds", {})
        self.normal_max = float(thresholds_cfg.get("normal_max", 25.0))
        self.monitor_max = float(thresholds_cfg.get("monitor_max", 50.0))
        self.suspicious_max = float(thresholds_cfg.get("suspicious_max", 75.0))
        self.critical_min = float(thresholds_cfg.get("critical_min", 75.0))

        # Multi-Student Independent Risk Histories
        self.student_histories: Dict[int, float] = {}
        self.student_last_incidents: Dict[int, float] = {}
        self.current_smoothed_score: float = 0.0
        self.last_incident_time: float = 0.0
        self.incident_cooldown_seconds: float = 8.0

        # Temporal Confirmation Buffer (2-Frame Persistence for Critical Dossier Logging)
        self.phone_consecutive_frames: int = 0
        self.notes_consecutive_frames: int = 0

    def get_weights(self) -> Dict[str, float]:
        """Returns current active risk weights per violation category."""
        return {
            "cell_phone": float(self.w_phone),
            "unauthorized_notes": float(self.w_notes),
            "smart_watch": float(self.w_watch),
            "laptop": float(self.w_laptop),
            "multiple_persons": float(self.w_multiple_persons),
            "face_absent": float(self.w_face_absent),
            "hand_signalling": float(self.w_hand_signalling),
            "gaze_deviation": float(self.w_gaze),
            "head_pose_deviation": float(self.w_head_pose),
        }

    def update_weights(self, weights_cfg: Dict[str, Any]):
        """Hot-reloads risk weights cleanly without recreating the engine or losing student history."""
        if not weights_cfg:
            return
        if "cell_phone" in weights_cfg:
            self.w_phone = float(weights_cfg["cell_phone"])
        if "unauthorized_notes" in weights_cfg:
            self.w_notes = float(weights_cfg["unauthorized_notes"])
        if "smart_watch" in weights_cfg:
            self.w_watch = float(weights_cfg["smart_watch"])
        if "laptop" in weights_cfg:
            self.w_laptop = float(weights_cfg["laptop"])
        if "multiple_persons" in weights_cfg:
            self.w_multiple_persons = float(weights_cfg["multiple_persons"])
        if "face_absent" in weights_cfg:
            self.w_face_absent = float(weights_cfg["face_absent"])
        if "hand_signalling" in weights_cfg:
            self.w_hand_signalling = float(weights_cfg["hand_signalling"])
        if "gaze_deviation" in weights_cfg:
            self.w_gaze = float(weights_cfg["gaze_deviation"])
        if "head_pose_deviation" in weights_cfg:
            self.w_head_pose = float(weights_cfg["head_pose_deviation"])
        weights_section = self.config.setdefault("weights", {})
        for k, v in weights_cfg.items():
            weights_section[k] = float(v)

    def reset_weights(self):
        """Restores the initial baseline weights loaded at initialization."""
        self.update_weights(self._baseline_weights)

    def evaluate(
        self,
        detections: List[DetectionResult],
        pose_gaze: PoseGazeResult,
        person_count: int,
        student_id: int = 1,
        repeat_context: Optional[Dict[str, Any]] = None,
        track_candidate_presence: bool = True,
    ) -> RiskAssessment:
        """Evaluates proctoring signals against the threat scoring rubric."""
        active_violations: List[str] = []
        factors: Dict[str, float] = {}
        is_critical_direct_trigger = False

        # 0. Unified Malpractice Detection (honors configured/calibrated factor weights by category)
        unauth_material_dets = [
            d for d in detections
            if d.class_name in ("unauthorized_exam_material", "unauthorized exam material")
            or getattr(d, "class_name", "").lower() == "unauthorized_exam_material"
        ]
        if unauth_material_dets:
            active_violations.append("VIOLATION: UNAUTHORIZED EXAM MATERIAL DETECTED")
            for ud in unauth_material_dets:
                sec_tag = str(getattr(ud, "secondary_tag", "") or "").lower()
                if "phone" in sec_tag or getattr(ud, "class_id", -1) in (1, 4, 67):
                    factors["cell_phone"] = max(factors.get("cell_phone", 0.0), self.w_phone)
                elif sec_tag in ("book", "notes", "material") or "chit" in sec_tag or "paper" in sec_tag or getattr(ud, "class_id", -1) == 73:
                    factors["unauthorized_notes"] = max(factors.get("unauthorized_notes", 0.0), self.w_notes)
                elif sec_tag in ("headphone", "device", "watch") or getattr(ud, "class_id", -1) in (2, 63):
                    factors["smart_watch"] = max(factors.get("smart_watch", 0.0), self.w_watch)
                else:
                    factors["unauthorized_exam_material"] = max(
                        factors.get("unauthorized_exam_material", 0.0),
                        max(self.w_phone, self.w_notes),
                    )
            is_critical_direct_trigger = True

        # 1. Phone Detection (score 70-95 range -> CRITICAL, requiring 2-frame persistence)
        raw_phone_detections = [
            d for d in detections 
            if (d.class_name.lower() in ("cell phone", "phone") or getattr(d, "class_id", -1) in (1, 4, 67))
            and d.class_name.lower() not in ("book", "unauthorized paper/notes", "notes", "paper", "exam chit in hand")
            and d.confidence >= 0.42
        ]
        # Validate phone aspect ratio (between 1.3 and 2.6)
        phone_detections = []
        for pd in raw_phone_detections:
            bx1, by1, bx2, by2 = pd.box
            bw = abs(bx2 - bx1)
            bh = abs(by2 - by1)
            ar = max(bw, bh) / (min(bw, bh) + 1e-6)
            if 1.3 <= ar <= 2.6:
                phone_detections.append(pd)

        if phone_detections:
            self.phone_consecutive_frames += 1
            active_violations.append("VIOLATION: MOBILE_PHONE_DETECTED")
            active_violations.append("PHONE_DETECTED")
            factors["cell_phone"] = max(factors.get("cell_phone", 0.0), self.w_phone)
            is_critical_direct_trigger = True
        else:
            self.phone_consecutive_frames = 0

        # 2. Smart Watch & Electronic Gadgets (score 70-95 range -> CRITICAL)
        watch_detections = [
            d for d in detections 
            if d.class_name in ("smart watch", "smartwatch", "watch", "remote", "laptop", "headphone", "headphones", "tv") and d.confidence >= 0.35
        ]
        if watch_detections:
            active_violations.append("ELECTRONIC_DEVICE_DETECTED")
            factors["smart_watch"] = self.w_watch
            is_critical_direct_trigger = True

        # 3. Unauthorized Notes / Book Detection (score 70-95 range -> CRITICAL, requiring 2-frame persistence)
        notes_detections = [
            d for d in detections 
            if d.class_name in ("book", "notes", "unauthorized paper/notes", "paper", "exam chit in hand") and d.confidence >= 0.28
        ]
        if notes_detections:
            self.notes_consecutive_frames += 1
            active_violations.append("UNAUTHORIZED_NOTES")
            factors["unauthorized_notes"] = self.w_notes
            is_critical_direct_trigger = True
        else:
            self.notes_consecutive_frames = 0

        # 4. Secondary Person Detection (Intruder -> CRITICAL)
        if person_count > 1 or getattr(pose_gaze, "face_count", 1) > 1:
            active_violations.append("MULTIPLE_PERSONS")
            factors["multiple_persons"] = self.w_multiple_persons
            is_critical_direct_trigger = True

        # 5. Candidate Absence (>15 frames -> CRITICAL)
        if track_candidate_presence and (
            pose_gaze.is_absent or (person_count == 0 and not pose_gaze.face_detected)
        ):
            active_violations.append("FACE_ABSENT")
            factors["face_absent"] = self.w_face_absent
            if getattr(pose_gaze, "absence_frames", 0) >= 15:
                is_critical_direct_trigger = True

        # 6. Hand Raised + Signalling (60 <= score <= 70 -> SUSPICIOUS, suppressed if phone is detected)
        if not phone_detections:
            if getattr(pose_gaze, "hand_signalling", False) or getattr(pose_gaze, "hand_gesture_label", ""):
                label = getattr(pose_gaze, "hand_gesture_label", "FINGER SIGNALLING") or "FINGER SIGNALLING"
                active_violations.append(f"FLAG: {label}")
                factors["hand_signalling"] = self.w_hand_signalling

        # 7. Pose & Gaze Classification (Fair Rubric):
        # - Desk Writing (looking down): NORMAL, Score = 0 (unless accompanied by suspicious hand gestures)
        # - Lateral Gaze / Sideways / Up: MONITOR, Score = 35.0 (Strictly below 40)
        # - Direct Screen View: NORMAL, Score = 0
        if pose_gaze.face_detected and not is_critical_direct_trigger:
            gaze_dir = (pose_gaze.gaze_direction or "CENTER (FOCUSED)").upper()
            has_suspicious_hands = bool(factors.get("hand_signalling") or getattr(pose_gaze, "hand_signalling", False))

            if "prolonged_gaze_malpractice" in self.config.get("weights", {}) and getattr(pose_gaze, "is_prolonged_lookaway", False) and getattr(pose_gaze, "gaze_violation_seconds", 0.0) >= 2.0:
                seconds = round(getattr(pose_gaze, "gaze_violation_seconds", 2.0), 1)
                malpractice_label = f"CRITICAL_MALPRACTICE: Sustained Gaze Deviation ({gaze_dir}) for {seconds}s"
                active_violations.append(malpractice_label)
                factors["prolonged_gaze_malpractice"] = float(self.config["weights"]["prolonged_gaze_malpractice"])
                is_critical_direct_trigger = True

            elif "LOOKING DOWN" in gaze_dir or pose_gaze.pitch > 20.0:
                if has_suspicious_hands:
                    # Looking down with suspicious/unusual hand movements: Alert triggered (65-70 range)
                    active_violations.append("SUSPICIOUS_DOWNWARD_SCRUTINY")
                    factors["suspicious_downward_gaze"] = 65.0
                else:
                    # Student looking down and writing normally: Score <= 10 (0.0), Normal (Optimal Integrity)
                    factors["student_writing"] = 0.0
            elif pose_gaze.is_looking_away or ("CENTER" not in gaze_dir):
                # Lateral gaze diversion (looking left, looking right, looking up) -> Threat meter strictly below 40
                if "LEFT" in gaze_dir:
                    active_violations.append("HEAD_TURN (LEFT)")
                elif "RIGHT" in gaze_dir:
                    active_violations.append("HEAD_TURN (RIGHT)")
                elif "UP" in gaze_dir:
                    active_violations.append("GAZE_AWAY (UP)")
                else:
                    active_violations.append("GAZE_DEVIATION")
                factors["gaze_deviation"] = self.w_gaze

        # Compute raw instantaneous score
        raw_score = min(100.0, float(sum(factors.values())))

        # Track 3: Bounded Repeat-Event & Co-Occurrence Escalation (optional repeat_context)
        if repeat_context and active_violations:
            esc_bonus = float(repeat_context.get("escalation_bonus", 0.0))
            if esc_bonus > 0.0:
                factors["repeat_event_escalation"] = round(esc_bonus, 2)
                raw_score = min(100.0, raw_score + esc_bonus)

        # Retrieve student specific temporal history
        student_smoothed = self.student_histories.get(student_id, 0.0)

        # Apply Instant Trigger for High Severity or Smooth Normal Transition
        if is_critical_direct_trigger:
            student_smoothed = max(student_smoothed, raw_score)
        elif factors.get("hand_signalling") or factors.get("suspicious_downward_gaze"):
            student_smoothed = max(student_smoothed, factors.get("suspicious_downward_gaze", self.w_hand_signalling))
        elif factors.get("gaze_deviation"):
            student_smoothed = min(100.0, float(self.w_gaze) + float(factors.get("repeat_event_escalation", 0.0)))
        elif not factors or factors.get("student_writing", -1) == 0.0:
            student_smoothed = 0.0
        else:
            if raw_score > student_smoothed:
                student_smoothed = (1.0 - self.accumulation_rate) * student_smoothed + self.accumulation_rate * raw_score
            else:
                student_smoothed = student_smoothed * self.decay_rate
                if student_smoothed < 1.0:
                    student_smoothed = 0.0

        if not active_violations:
            student_smoothed = 0.0

        self.student_histories[student_id] = student_smoothed
        self.current_smoothed_score = student_smoothed
        smoothed_score = round(student_smoothed, 1)

        # Map to Threat Level: NORMAL (<=25), MONITOR (26-50), SUSPICIOUS (51-75), CRITICAL (>=76)
        if smoothed_score <= self.normal_max:
            risk_level = "NORMAL"
        elif smoothed_score <= self.monitor_max:
            risk_level = "MONITOR"
        elif smoothed_score <= self.suspicious_max:
            risk_level = "SUSPICIOUS"
        else:
            risk_level = "CRITICAL"

        # Incident Trigger evaluation
        now = time.time()
        last_incident = self.student_last_incidents.get(student_id, 0.0)
        is_incident_triggered = False
        primary_violation = None

        if active_violations:
            if unauth_material_dets:
                primary_violation = "VIOLATION: UNAUTHORIZED EXAM MATERIAL DETECTED"
            elif phone_detections:
                primary_violation = "VIOLATION: MOBILE_PHONE_DETECTED"
            else:
                primary_violation = max(factors.keys(), key=lambda k: factors[k], default=active_violations[0])
            should_trigger = is_critical_direct_trigger or (smoothed_score >= self.critical_min)
            if should_trigger and (now - last_incident) >= self.incident_cooldown_seconds:
                is_incident_triggered = True
                self.student_last_incidents[student_id] = now
                self.last_incident_time = now
        else:
            primary_violation = "NORMAL"
            smoothed_score = 0.0
            risk_level = "NORMAL"

        return RiskAssessment(
            raw_score=raw_score,
            smoothed_score=smoothed_score,
            risk_level=risk_level,
            active_violations=active_violations,
            violation_factors=factors,
            is_incident_triggered=is_incident_triggered,
            primary_violation=primary_violation,
            student_id=student_id,
            timestamp=now
        )
