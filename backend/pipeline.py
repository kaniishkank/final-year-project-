"""
EviGuard Main Processing Pipeline
Integrates Detection, CustomTracker, Pose/Gaze Estimation, Risk Scoring, XAI, Evidence Recording, and DB logging.
Optimized with parallel multi-threading for YOLOv8 & MediaPipe, temporal voting buffers, and zero-latency triggers.
"""

from collections import deque
import concurrent.futures
from dataclasses import dataclass
from datetime import datetime
import json
import logging
import math
import os
import queue
import sys
import threading
import time
from typing import Dict, Any, List, Optional, Tuple, Union
import cv2
import numpy as np
import yaml

# Ensure project root is present on sys.path
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from backend.db.models import DatabaseManager, Incident
from backend.detection.base import DetectionResult
from backend.detection.factory import DetectorFactory
from backend.explainability.reason_generator import ReasonGenerator, IncidentExplanation
from backend.pose.pose_gaze import PoseGazeEstimator, PoseGazeResult
from backend.scoring.calibration import VerdictCalibrator
from backend.scoring.risk_engine import RiskEngine, RiskAssessment
from backend.scoring.temporal_analyzer import TemporalBehaviourAnalyzer, normalize_signal_to_event_type
from backend.tracking.tracker import CustomTracker, PersonTracker, TrackedObject
from robust_detector import EviGuardRobustEngine

logger = logging.getLogger("EviGuard.Pipeline")


@dataclass
class PipelineOutput:
    """Consolidated output from a single frame processing pass."""
    annotated_frame: np.ndarray
    raw_frame: np.ndarray
    detections: List[DetectionResult]
    pose_gaze: PoseGazeResult
    risk: RiskAssessment
    incident_logged: Optional[Dict[str, Any]]
    frame_index: int
    fps: float


class FreshFrameReader:
    """Bufferless real-time video capture reader.
    Runs a dedicated background thread calling cap.grab() to always maintain ONLY
    the single latest camera frame, preventing OpenCV buffer lag.
    """

    def __init__(self, src: Any = 0, width: int = 640, height: int = 480):
        self.src = src
        self.width = width
        self.height = height
        self.cap = None
        self.running = False
        self.thread = None
        self.latest_frame = None
        self.lock = threading.Lock()

    def start(self, src: Optional[Any] = None):
        if src is not None:
            self.src = src
        if self.running and self.cap is not None and self.cap.isOpened():
            return
        self.stop()
        self.running = True
        
        try:
            camera_idx = int(self.src) if isinstance(self.src, (int, str)) and str(self.src).isdigit() else self.src
            if isinstance(camera_idx, int) and sys.platform == "win32":
                self.cap = cv2.VideoCapture(camera_idx, cv2.CAP_DSHOW)
                if not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(camera_idx)
            else:
                self.cap = cv2.VideoCapture(camera_idx)

            if self.cap is not None and self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            self.cap = None

        self.thread = threading.Thread(target=self._grab_worker, daemon=True)
        self.thread.start()

    def _grab_worker(self):
        """Continuously grabs newest frames from camera to flush hardware buffer."""
        while self.running:
            if self.cap is not None and self.cap.isOpened():
                grabbed = self.cap.grab()
                if grabbed:
                    ret, frame = self.cap.retrieve()
                    if ret and frame is not None:
                        if frame.shape[1] != self.width or frame.shape[0] != self.height:
                            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
                        with self.lock:
                            self.latest_frame = frame
                else:
                    time.sleep(0.005)
            else:
                time.sleep(0.02)

    def read(self) -> Optional[np.ndarray]:
        """Returns the single freshest frame, dropping all stale buffered frames."""
        with self.lock:
            return self.latest_frame.copy() if self.latest_frame is not None else None

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=0.5)
            self.thread = None
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        with self.lock:
            self.latest_frame = None


class EviGuardPipeline:
    """Master pipeline orchestrating all EviGuard AI components."""

    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.config = self._load_config(config_path)

        # Initialize Modules — COCO YOLOv8n for person/gadget tracking + custom 30-epoch best.pt for malpractice items
        det_cfg = dict(self.config.get("detection", {}))
        robust_model_path = det_cfg.get("model_path", "best.pt")
        det_cfg["model_path"] = det_cfg.get("person_model_path", "yolov8n.pt")
        det_cfg["imgsz"] = int(det_cfg.get("imgsz", 416))
        det_cfg["iou_threshold"] = float(det_cfg.get("iou_threshold", 0.28))
        det_cfg["augment"] = bool(det_cfg.get("augment", False))
        det_cfg["enable_clahe"] = bool(det_cfg.get("enable_clahe", False))
        det_cfg["enable_paper_heuristic"] = bool(det_cfg.get("enable_paper_heuristic", False))
        det_cfg["confidence_threshold"] = float(self.config.get("detection", {}).get("confidence_threshold", 0.28))
        det_cfg["phone_confidence_threshold"] = float(self.config.get("detection", {}).get("phone_confidence_threshold", 0.28))
        det_cfg["book_confidence_threshold"] = float(self.config.get("detection", {}).get("book_confidence_threshold", 0.28))
        det_cfg["person_confidence_threshold"] = float(self.config.get("detection", {}).get("person_confidence_threshold", 0.28))
        det_cfg["adaptive_detection"] = dict(self.config.get("adaptive_detection", {}))
        self.phone_conf_threshold = det_cfg["phone_confidence_threshold"]
        self.book_conf_threshold = det_cfg["book_confidence_threshold"]
        model_type = det_cfg.get("model_type", "yolov8")
        self.detector = DetectorFactory.create_detector(model_type, det_cfg)
        
        self.tracker = CustomTracker(self.config.get("tracking", {}))
        self.robust_engine = EviGuardRobustEngine(
            model_path=robust_model_path,
            adaptive_config=det_cfg["adaptive_detection"],
        )
        self.last_scene_params: Optional[Dict[str, Any]] = None
        self.pose_gaze = PoseGazeEstimator(self.config.get("pose_gaze", {}))
        self.risk_engine = RiskEngine(self.config.get("risk_engine", {}))
        explain_cfg = dict(self.config.get("explainability", {}))
        explain_cfg.setdefault("weights", self.risk_engine.get_weights())
        self.reason_gen = ReasonGenerator(explain_cfg)
        self.temporal_analyzer = TemporalBehaviourAnalyzer(self.config.get("temporal_analysis", {}))
        self.calibrator = VerdictCalibrator(self.config.get("calibration", {}))
        self._session_candidate_cache: Dict[str, str] = {}
        
        db_url = self.config.get("database", {}).get("db_url", "sqlite:///data/eviguard.db")
        self.db = DatabaseManager.get_instance(db_url)

        # Parallel ThreadPoolExecutor for overlapping YOLO and MediaPipe execution
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)

        # Evidence Recorder Settings
        rec_cfg = self.config.get("evidence_recorder", {})
        self.evidence_dir = rec_cfg.get("output_dir", "data/evidence_clips")
        os.makedirs(self.evidence_dir, exist_ok=True)
        self.pre_roll_sec = rec_cfg.get("pre_roll_seconds", 3)
        self.post_roll_sec = rec_cfg.get("post_roll_seconds", 3)
        self.fps_target = self.config.get("video", {}).get("fps", 30)
        self.buffer_size = int((self.pre_roll_sec + self.post_roll_sec + 1) * self.fps_target)
        
        # Circular Rolling Frame Buffer
        self.frame_buffer = deque(maxlen=self.buffer_size)

        # Performance & State Tracking
        self.frame_index = 0
        self.last_time = time.time()
        self.current_fps = 30.0
        self.last_forensic_log_time: float = 0.0
        
        # Violation Deduplication Cooldown & State-Transition Tracking
        self._last_logged_violation: Dict[str, float] = {}
        self._compliant_since: Optional[float] = time.time()
        
        # Multi-Student Round-Robin State
        self.active_student_ids: List[int] = [1]
        self.student_round_robin_idx = 0
        
        # Temporal Inference Stride - In decoupled background worker, run full inference on every frame (stride=1)
        self.inference_stride = 1
        self.target_w = self.config.get("video", {}).get("width", 640)
        self.target_h = self.config.get("video", {}).get("height", 480)
        self.last_tracked_detections: List[DetectionResult] = []
        self.last_pose_gaze_result: Optional[PoseGazeResult] = None
        self.last_person_count: int = 1

        # Dedicated background video writer worker queue (serializes video encoding to prevent CPU spikes)
        self._clip_queue: queue.Queue = queue.Queue(maxsize=1)
        self._clip_worker_running = True
        self._clip_worker_thread = threading.Thread(target=self._clip_writer_worker, daemon=True)
        self._clip_worker_thread.start()

        # Model warmup pass on a dummy frame to eliminate first-frame JIT initialization latency
        try:
            dummy_img = np.zeros((self.target_h, self.target_w, 3), dtype=np.uint8)
            self.detector.detect(dummy_img)
            self.pose_gaze.estimate(dummy_img)
        except Exception:
            pass

    def _log_forensic_entry(self, secondary_tag: str, box: List[float], pose_gaze: Any, threat_score: float = 95.0):
        """Append lightweight forensic audit log to violations_log.json."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "head_pose": {
                "yaw": round(float(pose_gaze.yaw), 2) if (pose_gaze and pose_gaze.face_detected) else 0.0,
                "pitch": round(float(pose_gaze.pitch), 2) if (pose_gaze and pose_gaze.face_detected) else 0.0
            },
            "gaze": str(pose_gaze.gaze_direction) if (pose_gaze and pose_gaze.face_detected) else "UNKNOWN",
            "secondary_tag": str(secondary_tag),
            "box": [round(float(c), 1) for c in box],
            "threat_score": float(threat_score)
        }

        try:
            log_file = os.path.join(_PROJECT_ROOT, "violations_log.json")
            entries = []
            if os.path.exists(log_file):
                try:
                    with open(log_file, "r", encoding="utf-8") as f:
                        entries = json.load(f)
                        if not isinstance(entries, list):
                            entries = []
                except Exception:
                    entries = []
            entries.append(entry)
            if len(entries) > 500:
                entries = entries[-500:]
            with open(log_file, "w", encoding="utf-8") as f:
                json.dump(entries, f, indent=2)
        except Exception:
            pass

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Loads configuration and surfaces malformed or missing runtime configuration."""
        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"EviGuard configuration file does not exist: {config_path}")
        try:
            with open(config_path, "r", encoding="utf-8") as config_file:
                config = yaml.safe_load(config_file)
        except (OSError, yaml.YAMLError) as exc:
            logger.exception("Failed to load EviGuard configuration from %s", config_path)
            raise ValueError(f"Invalid or unreadable EviGuard configuration: {config_path}") from exc
        if not isinstance(config, dict):
            raise ValueError(f"EviGuard configuration must contain a YAML mapping: {config_path}")
        return config

    def apply_runtime_settings(self, updated_cfg: Dict[str, Any]):
        """Hot-updates runtime thresholds and risk weights from config without restarting pipeline."""
        if not updated_cfg:
            return
        self.config = updated_cfg

        det_cfg = updated_cfg.get("detection", {})
        if det_cfg:
            if "phone_confidence_threshold" in det_cfg:
                self.phone_conf_threshold = float(det_cfg["phone_confidence_threshold"])
                if hasattr(self.detector, "phone_conf_threshold"):
                    self.detector.phone_conf_threshold = self.phone_conf_threshold
            if "book_confidence_threshold" in det_cfg:
                self.book_conf_threshold = float(det_cfg["book_confidence_threshold"])
                if hasattr(self.detector, "book_conf_threshold"):
                    self.detector.book_conf_threshold = self.book_conf_threshold
            if "confidence_threshold" in det_cfg and hasattr(self.detector, "default_conf_threshold"):
                self.detector.default_conf_threshold = float(det_cfg["confidence_threshold"])

        head_cfg = updated_cfg.get("pose_gaze", {}).get("head_pose", {})
        if head_cfg:
            if "max_yaw_angle" in head_cfg or "yaw_limit_right" in head_cfg:
                self.pose_gaze.max_yaw_angle = abs(float(head_cfg.get("max_yaw_angle", head_cfg.get("yaw_limit_right", self.pose_gaze.max_yaw_angle))))
            if "max_pitch_angle" in head_cfg or "pitch_limit_down" in head_cfg:
                self.pose_gaze.max_pitch_angle = abs(float(head_cfg.get("max_pitch_angle", head_cfg.get("pitch_limit_down", self.pose_gaze.max_pitch_angle))))

        weights_cfg = updated_cfg.get("risk_engine", {}).get("weights", {})
        if weights_cfg:
            self.risk_engine.update_weights(weights_cfg)
            explain_cfg = dict(updated_cfg.get("explainability", {}))
            explain_cfg["weights"] = self.risk_engine.get_weights()
            if hasattr(self.reason_gen, "update_config"):
                self.reason_gen.update_config(explain_cfg)

        if "calibration" in updated_cfg:
            self.calibrator = VerdictCalibrator(updated_cfg.get("calibration", {}))

    def _resolve_candidate_id(self, session_id: str, candidate_id: Optional[str], candidate_name: str) -> str:
        if candidate_id:
            self._session_candidate_cache[session_id] = str(candidate_id)
            return str(candidate_id)
        if session_id in self._session_candidate_cache:
            return self._session_candidate_cache[session_id]
        try:
            sess = self.db.get_session_by_id(session_id)
            if sess and sess.get("candidate_id"):
                self._session_candidate_cache[session_id] = str(sess["candidate_id"])
                return self._session_candidate_cache[session_id]
        except Exception:
            pass
        return str(candidate_name or "CAND-001")

    def _extract_canonical_signals(
        self,
        tracked_detections: List[DetectionResult],
        pose_gaze: Optional[PoseGazeResult],
        person_count: int,
        track_candidate_presence: bool = True,
    ) -> Dict[str, Dict[str, Any]]:
        signals: Dict[str, Dict[str, Any]] = {}
        weights = self.risk_engine.get_weights()

        def _add_sig(ev_type: Optional[str], conf: float, contrib: float):
            if not ev_type:
                return
            cur = signals.get(ev_type)
            if cur is None:
                signals[ev_type] = {"confidence": float(conf), "risk_contribution": float(contrib)}
            else:
                cur["confidence"] = max(cur["confidence"], float(conf))
                cur["risk_contribution"] = max(cur["risk_contribution"], float(contrib))

        for det in tracked_detections:
            sec_tag = getattr(det, "secondary_tag", None)
            ev_t = normalize_signal_to_event_type(det.class_name, secondary_tag=sec_tag)
            if ev_t == "PHONE_DETECTED":
                _add_sig(ev_t, det.confidence, weights.get("cell_phone", 95.0))
            elif ev_t == "UNAUTHORIZED_NOTES":
                _add_sig(ev_t, det.confidence, weights.get("unauthorized_notes", 90.0))
            elif ev_t == "SMART_WATCH":
                _add_sig(ev_t, det.confidence, weights.get("smart_watch", 85.0))

        if person_count > 1 or (pose_gaze and getattr(pose_gaze, "face_count", 1) > 1):
            _add_sig("MULTIPLE_PERSONS", 0.90, weights.get("multiple_persons", 90.0))

        if track_candidate_presence and pose_gaze and (
            pose_gaze.is_absent or (person_count == 0 and not pose_gaze.face_detected)
        ):
            _add_sig("FACE_ABSENT", 0.90, weights.get("face_absent", 85.0))

        if "PHONE_DETECTED" not in signals and pose_gaze and (getattr(pose_gaze, "hand_signalling", False) or getattr(pose_gaze, "hand_gesture_label", "")):
            _add_sig("HAND_SIGNALLING", 0.85, weights.get("hand_signalling", 65.0))

        if pose_gaze and pose_gaze.face_detected:
            gaze_dir = (pose_gaze.gaze_direction or "CENTER (FOCUSED)").upper()
            is_normal_writing = ("LOOKING DOWN" in gaze_dir or pose_gaze.pitch > 20.0) and ("HAND_SIGNALLING" not in signals) and not getattr(pose_gaze, "is_prolonged_lookaway", False)
            if not is_normal_writing and (pose_gaze.is_looking_away or "CENTER" not in gaze_dir):
                _add_sig("GAZE_DEVIATION", 0.85, weights.get("gaze_deviation", 35.0))

        return signals

    def flush_candidate_events(self, student_id: Optional[str] = None, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Flushes open debounced episodes to SQLite (e.g., when a session finishes)."""
        emitted = self.temporal_analyzer.flush(student_id=student_id, session_id=session_id)
        for ep in emitted:
            try:
                self.db.log_behavioural_event(
                    student_id=ep["student_id"],
                    session_id=ep["session_id"],
                    event_type=ep["event_type"],
                    start_ts=ep["start_ts"],
                    end_ts=ep["end_ts"],
                    duration=ep["duration"],
                    track_id=ep["track_id"],
                    confidence=ep["confidence"],
                    risk_contribution=ep["risk_contribution"],
                    evidence_ref=ep.get("evidence_ref"),
                    repeat_count=ep.get("repeat_count", 1),
                    co_occurring_events=ep.get("co_occurring_events", []),
                )
            except Exception:
                logger.exception(
                    "Failed to flush behavioural event for candidate %s, session %s",
                    ep.get("student_id"),
                    ep.get("session_id"),
                )
        return emitted

    @staticmethod
    def is_invalid_head_overlap(
        phone_box: List[float],
        face_box: Union[List[float], Tuple[float, ...]],
        hand_boxes: Optional[List[Any]] = None
    ) -> bool:
        """Determines if a candidate phone bounding box falsely covers candidate's head, face, or hair."""
        return EviGuardRobustEngine.is_invalid_head_overlap(phone_box, face_box, hand_boxes)

    def process_frame(
        self,
        frame: np.ndarray,
        session_id: str = "default_session",
        candidate_name: str = "Candidate",
        candidate_id: Optional[str] = None,
        track_candidate_presence: bool = True,
    ) -> PipelineOutput:
        """Executes full analysis pipeline with parallel threads, custom tracker, and temporal voting buffers."""
        self.frame_index += 1
        now = time.time()
        dt = now - self.last_time
        self.last_time = now
        if dt > 0:
            self.current_fps = 0.9 * self.current_fps + 0.1 * (1.0 / dt)

        # Preserve raw full-resolution input frame before any downscaling
        orig_h, orig_w = frame.shape[:2]
        raw_full_res_frame = frame.copy()

        # 1. Downscale frame to target resolution if needed
        h, w = frame.shape[:2]
        if w != self.target_w or h != self.target_h:
            frame = cv2.resize(frame, (self.target_w, self.target_h), interpolation=cv2.INTER_LINEAR)
            h, w = frame.shape[:2]

        raw_frame = frame.copy()
        
        # 2. Store frame in circular rolling buffer
        self.frame_buffer.append((frame.copy(), self.frame_index, now))

        # 3. Object Detection & Pose/Gaze with Parallel Multi-Threading (100% of frames run full inference immediately)
        is_inference_frame = True

        if is_inference_frame:
            # Run YOLOv8 detection and MediaPipe Pose/Gaze in parallel threads
            future_det = self.executor.submit(self.detector.detect, frame)
            future_pose = self.executor.submit(self.pose_gaze.estimate, frame)

            raw_detections = future_det.result()
            pose_gaze_result = future_pose.result()

            # Filter generic detections: keep person, laptop, headphone, etc.
            # Raw unverified phones, papers, and books are purged from the generic detector;
            # Malpractice materials (phone, book) are strictly delegated to EviGuardRobustEngine.
            detections = []
            for d in raw_detections:
                c_lower = d.class_name.lower()
                if c_lower in ("cell phone", "phone", "cell_phone", "book", "unauthorized paper/notes", "notes", "paper", "exam chit in hand") or "chit" in c_lower:
                    continue
                bw = abs(d.box[2] - d.box[0])
                bh = abs(d.box[3] - d.box[1])
                if (bw * bh > 0.65 * w * h) or (bw > 0.75 * w and bh > 0.75 * h):
                    continue
                detections.append(d)

            # High-FPS Unified Malpractice Verification via EviGuardRobustEngine
            s_bbox = getattr(pose_gaze_result, "face_box", None) if pose_gaze_result else None
            h_boxes = getattr(pose_gaze_result, "hand_boxes", None) if pose_gaze_result else None
            verified_viols, _ = self.robust_engine.process(frame, student_face_box=s_bbox, hand_boxes=h_boxes)
            self.last_scene_params = (
                getattr(self.detector, "last_scene_params", None)
                or getattr(self.robust_engine, "last_scene_params", None)
            )
            for v in verified_viols:
                sec_tag = v.get("secondary_tag", v.get("category", "material"))
                c_id = 67 if sec_tag == "phone" else (2 if sec_tag == "headphone" else (63 if sec_tag == "device" else 73))
                c_name = "unauthorized_exam_material"
                v_box = [float(x) for x in v["box"]]
                det_res = DetectionResult(
                    box=v_box,
                    confidence=float(v.get("conf", 0.95)),
                    class_id=c_id,
                    class_name=c_name
                )
                setattr(det_res, "secondary_tag", sec_tag)
                detections.append(det_res)

            # Suppress hand gesture signalling flags whenever unauthorized exam material is active
            has_unauthorized_material = len(verified_viols) > 0 or any(
                (d.class_name.lower() in ("unauthorized_exam_material", "cell phone", "phone", "book", "notes", "unauthorized notes")
                 or "unauthorized" in d.class_name.lower())
                and d.confidence >= 0.35
                for d in detections
            )
            if has_unauthorized_material:
                detections = [
                    d for d in detections
                    if d.class_name.lower() not in ("hand_signalling", "hand-gestures", "hand_gestures")
                    and getattr(d, "class_id", -1) not in (2, 99)
                ]
                if pose_gaze_result:
                    pose_gaze_result.hand_signalling = False
                    pose_gaze_result.extended_fingers = 0
                    if hasattr(pose_gaze_result, "hand_gesture_label"):
                        pose_gaze_result.hand_gesture_label = ""

            tracked_detections = self.tracker.update(detections)

            # Multi-student tracking & Count-Based Verification
            person_dets = [d for d in tracked_detections if d.class_name == "person"]
            if person_dets:
                person_dets.sort(key=lambda d: d.area, reverse=True)
                primary_person = person_dets[0]
                
                valid_secondaries = []
                for p in person_dets[1:]:
                    dist = math.sqrt(
                        ((p.box[0] + p.box[2]) / 2.0 - (primary_person.box[0] + primary_person.box[2]) / 2.0) ** 2 +
                        ((p.box[1] + p.box[3]) / 2.0 - (primary_person.box[1] + primary_person.box[3]) / 2.0) ** 2
                    )
                    if dist > 120.0:
                        valid_secondaries.append(p)

                person_count = 1 + len(valid_secondaries)
                self.active_student_ids = [d.track_id for d in person_dets if d.track_id is not None] or [1]
            else:
                face_cnt = getattr(pose_gaze_result, "face_count", 0) if pose_gaze_result else 0
                person_count = max(1, face_cnt) if (pose_gaze_result and pose_gaze_result.face_detected) else 0
                self.active_student_ids = [1]

            # 5.1 & 5.2: Update temporal voting buffers on each tracked student
            has_unauth_material = any(
                d.class_name.lower() in ("unauthorized_exam_material", "cell phone", "phone", "book", "notes", "unauthorized notes", "secondary device", "headphone")
                or "unauthorized" in d.class_name.lower()
                for d in tracked_detections
            )
            has_phone = any(
                (d.class_name.lower() in ("cell phone", "phone") or getattr(d, "class_id", -1) in (1, 67) or "phone" in d.class_name.lower())
                and d.class_name.lower() not in ("book", "unauthorized paper/notes", "notes", "paper")
                and d.confidence >= self.phone_conf_threshold
                for d in tracked_detections
            )
            has_notes = any(d.class_name in ("book", "unauthorized paper/notes", "notes", "cheating", "paper", "unauthorized_exam_material") for d in tracked_detections)
            if has_unauth_material or has_phone or has_notes:
                has_gesture = False
                if pose_gaze_result:
                    pose_gaze_result.hand_signalling = False
                    pose_gaze_result.extended_fingers = 0
                    if hasattr(pose_gaze_result, "hand_gesture_label"):
                        pose_gaze_result.hand_gesture_label = ""
            else:
                has_gesture = getattr(pose_gaze_result, "hand_signalling", False) or any(d.class_name == "hand_signalling" for d in tracked_detections)
                if any(d.class_name == "hand_signalling" for d in tracked_detections) and pose_gaze_result:
                    pose_gaze_result.hand_signalling = True

            for t_id in self.active_student_ids:
                track = self.tracker.get_track(t_id)
                if track:
                    track.record_evidence_frame(has_phone=has_phone or has_unauth_material, has_notes=has_notes, has_gesture=has_gesture)

            # Cache results for intervening frames
            self.last_tracked_detections = tracked_detections
            self.last_pose_gaze_result = pose_gaze_result
            self.last_person_count = person_count
        else:
            # Intermediate non-inference frames: propagate tracks forward smoothly
            tracked_detections = self.tracker.propagate_tracks() or self.last_tracked_detections
            pose_gaze_result = self.last_pose_gaze_result or self.pose_gaze.estimate(frame)
            person_count = self.last_person_count

            has_unauth_material = any(
                d.class_name.lower() in ("unauthorized_exam_material", "cell phone", "phone", "book", "notes", "unauthorized notes", "secondary device", "headphone")
                or "unauthorized" in d.class_name.lower()
                for d in tracked_detections
            )
            if has_unauth_material:
                tracked_detections = [
                    d for d in tracked_detections
                    if d.class_name.lower() not in ("hand_signalling", "hand-gestures", "hand_gestures")
                    and getattr(d, "class_id", -1) not in (2, 99)
                ]
                if pose_gaze_result:
                    pose_gaze_result.hand_signalling = False
                    pose_gaze_result.extended_fingers = 0
                    if hasattr(pose_gaze_result, "hand_gesture_label"):
                        pose_gaze_result.hand_gesture_label = ""

        # 4. Track 3 Temporal Episode Debounce + Repeat/Co-occurrence Analysis + Risk Scoring
        primary_student_id = self.active_student_ids[0] if self.active_student_ids else 1
        resolved_candidate_id = self._resolve_candidate_id(session_id, candidate_id, candidate_name)
        frame_signals = self._extract_canonical_signals(
            tracked_detections,
            pose_gaze_result,
            person_count,
            track_candidate_presence=track_candidate_presence,
        )
        temporal_state = self.temporal_analyzer.update(
            student_id=resolved_candidate_id,
            session_id=session_id,
            track_id=primary_student_id,
            signals=frame_signals,
            timestamp=now,
        )

        # Persist any completed debounced episodes to BehaviouralEvent table
        for ep in temporal_state.get("closed_episodes", []):
            try:
                self.db.log_behavioural_event(
                    student_id=ep["student_id"],
                    session_id=ep["session_id"],
                    event_type=ep["event_type"],
                    start_ts=ep["start_ts"],
                    end_ts=ep["end_ts"],
                    duration=ep["duration"],
                    track_id=ep["track_id"],
                    confidence=ep["confidence"],
                    risk_contribution=ep["risk_contribution"],
                    evidence_ref=ep.get("evidence_ref"),
                    repeat_count=ep.get("repeat_count", 1),
                    co_occurring_events=ep.get("co_occurring_events", []),
                )
            except Exception:
                logger.exception(
                    "Failed to persist behavioural event for candidate %s, session %s",
                    ep.get("student_id"),
                    ep.get("session_id"),
                )

        risk_result = self.risk_engine.evaluate(
            detections=tracked_detections,
            pose_gaze=pose_gaze_result,
            person_count=person_count,
            student_id=primary_student_id,
            repeat_context=temporal_state,
            track_candidate_presence=track_candidate_presence,
        )

        # Ensure incident logging only fires for SUSPICIOUS/CRITICAL events (>= 60 or direct trigger),
        # so transient MONITOR gaze cues remain visible in RiskAssessment for Track 3 timelines without snapshot spam.
        # 5. Database Telemetry Logging (throttled every 3 frames)
        if self.frame_index % 3 == 0:
            try:
                self.db.log_metric(
                    session_id=session_id,
                    frame_index=self.frame_index,
                    risk_score=risk_result.smoothed_score,
                    person_count=person_count,
                    phone_detected="PHONE_DETECTED" in risk_result.active_violations,
                    yaw=pose_gaze_result.yaw,
                    pitch=pose_gaze_result.pitch,
                    active_violations=risk_result.active_violations
                )
            except Exception:
                logger.exception("Failed to persist telemetry for session %s frame %s", session_id, self.frame_index)

        # 6. Incident Handling & Evidence Recording with Cooldown & State-Transition Deduplication
        logged_incident_dict = None
        current_threat = float(risk_result.smoothed_score)

        # State-transition tracking: monitor continuous normal/compliant duration (threat_score < 50.0)
        if current_threat < 50.0:
            if self._compliant_since is None:
                self._compliant_since = now
            returned_to_compliant_2s = False
        else:
            compliant_duration = (now - self._compliant_since) if self._compliant_since is not None else 0.0
            returned_to_compliant_2s = (compliant_duration >= 2.0)
            self._compliant_since = None

        has_active_violation = bool(
            risk_result.is_incident_triggered or
            current_threat >= 60.0
        )

        if has_active_violation and risk_result.primary_violation and risk_result.primary_violation != "NORMAL":
            primary_v = risk_result.primary_violation
            v_key = str(primary_v).upper().replace("VIOLATION: ", "").replace(" DETECTED", "").replace(" ", "_").strip()

            last_logged = self._last_logged_violation.get(v_key, 0.0)
            time_since_last = now - last_logged

            # Cooldown check:
            # (1) >= 10.0s elapsed for this violation type, OR
            # (2) returned to compliant/normal state (threat_score < 50) for at least 2.0s
            should_log_incident = (time_since_last >= 10.0) or returned_to_compliant_2s

            if should_log_incident:
                self._last_logged_violation[v_key] = now

                explanation = self.reason_gen.generate_explanation(
                    risk=risk_result,
                    detections=tracked_detections,
                    pose_gaze=pose_gaze_result,
                    candidate_name=candidate_name,
                    timestamp_str=datetime.now().strftime("%H:%M:%S")
                )

                snapshot_filename = f"{session_id}_f{self.frame_index}_{int(now)}.jpg"
                snapshot_path = os.path.join(self.evidence_dir, snapshot_filename)
                try:
                    cv2.imwrite(snapshot_path, frame)
                except Exception:
                    snapshot_path = None

                clip_filename = f"{session_id}_f{self.frame_index}_{int(now)}.mp4"
                clip_path = os.path.join(self.evidence_dir, clip_filename)
                self._save_evidence_clip_async(clip_path)

                details = {
                    "active_violations": risk_result.active_violations,
                    "violation_factors": risk_result.violation_factors,
                    "factor_attribution": explanation.factor_attribution,
                    "pose_gaze": {
                        "yaw": pose_gaze_result.yaw,
                        "pitch": pose_gaze_result.pitch,
                        "roll": pose_gaze_result.roll,
                        "gaze_direction": pose_gaze_result.gaze_direction
                    },
                    "detections": [d.to_dict() for d in tracked_detections],
                    "recommended_action": explanation.recommended_action
                }

                try:
                    inc_obj = self.db.log_incident(
                        session_id=session_id,
                        frame_index=self.frame_index,
                        violation_type=primary_v.upper(),
                        severity=explanation.severity,
                        risk_score=risk_result.smoothed_score,
                        confidence=explanation.confidence_score,
                        reason_summary=explanation.summary_headline,
                        reason_narrative=explanation.narrative_report,
                        evidence_clip_path=clip_path,
                        evidence_snapshot_path=snapshot_path,
                        details=details
                    )
                    logged_incident_dict = inc_obj.to_dict()
                    if snapshot_path or clip_path:
                        self.temporal_analyzer.attach_evidence_to_open_episodes(
                            resolved_candidate_id,
                            list(frame_signals.keys()),
                            snapshot_path or clip_path,
                        )
                except Exception:
                    logger.exception("Failed to persist incident for session %s frame %s", session_id, self.frame_index)
                    logged_incident_dict = None

                # Also log deduplicated forensic entry to violations_log.json
                v_box = [0.0, 0.0, 0.0, 0.0]
                sec_tag = "unauthorized_material"
                for d in tracked_detections:
                    if getattr(d, "secondary_tag", None):
                        sec_tag = d.secondary_tag
                        v_box = [float(c) for c in d.box]
                        break
                    elif "unauthorized" in d.class_name.lower() or d.class_name.lower() in ("cell phone", "phone", "book"):
                        sec_tag = d.class_name.lower()
                        v_box = [float(c) for c in d.box]
                        break
                self._log_forensic_entry(sec_tag, v_box, pose_gaze_result, threat_score=risk_result.smoothed_score)

        # 7. Render Visual Annotations and HUD Overlay
        annotated_frame = self._render_hud(
            frame=frame.copy(),
            detections=tracked_detections,
            pose_gaze=pose_gaze_result,
            risk=risk_result,
            person_count=person_count
        )

        return PipelineOutput(
            annotated_frame=annotated_frame,
            raw_frame=raw_frame,
            detections=tracked_detections,
            pose_gaze=pose_gaze_result,
            risk=risk_result,
            incident_logged=logged_incident_dict,
            frame_index=self.frame_index,
            fps=self.current_fps
        )

    def _clip_writer_worker(self):
        """Dedicated background daemon worker that serializes video encoding to prevent CPU spikes."""
        while self._clip_worker_running:
            try:
                item = self._clip_queue.get(timeout=0.5)
                if item is None:
                    break
                frames, path, fps = item
                if frames and len(frames) > 0:
                    h, w = frames[0].shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(path, fourcc, max(8.0, float(fps)), (w, h))
                    for f in frames:
                        writer.write(f)
                    writer.release()
            except queue.Empty:
                continue
            except Exception:
                pass

    def _save_evidence_clip_async(self, output_path: str):
        """Queues downsampled evidence frames to the dedicated background video writer."""
        frames_list = list(self.frame_buffer)
        if not frames_list:
            return
        # Sample every 2nd frame to cut CPU and video encoding time by 50%
        sampled_frames = [f[0].copy() for f in frames_list[::2]]
        if not sampled_frames:
            return
        try:
            self._clip_queue.put_nowait((sampled_frames, output_path, max(8.0, self.current_fps / 2.0)))
        except queue.Full:
            pass  # Drop extra video tasks if worker is busy to keep streaming silky smooth

    def _render_hud(
        self,
        frame: np.ndarray,
        detections: List[DetectionResult],
        pose_gaze: PoseGazeResult,
        risk: RiskAssessment,
        person_count: int
    ) -> np.ndarray:
        """Draws HUD overlays, bounding boxes, gaze vectors, and status cards."""
        h, w = frame.shape[:2]

        person_dets = [d for d in detections if d.class_name == "person"]
        primary_person = max(person_dets, key=lambda d: d.area) if person_dets else None

        # 1. Draw Object Detection Bounding Boxes
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.box]
            cls_name = det.class_name.lower()

            if cls_name in ("unauthorized_exam_material", "unauthorized exam material") or "unauthorized" in cls_name:
                color = (0, 0, 255)
                sec_tag = getattr(det, "secondary_tag", "").upper()
                tag_str = f" [{sec_tag}]" if sec_tag else ""
                label = f"VIOLATION: UNAUTHORIZED_EXAM_MATERIAL{tag_str} ({det.confidence*100:.0f}%)"
            elif "phone" in cls_name or "cell" in cls_name or getattr(det, "class_id", -1) in (4, 67):
                color = (0, 0, 255)
                label = f"VIOLATION: UNAUTHORIZED_EXAM_MATERIAL [PHONE] ({det.confidence*100:.0f}%)"
            elif "chit in hand" in cls_name or "paper" in cls_name or "chit" in cls_name or "notes" in cls_name or cls_name == "unauthorized paper/notes":
                color = (0, 0, 255)
                label = f"VIOLATION: UNAUTHORIZED_EXAM_MATERIAL [NOTES] ({det.confidence*100:.0f}%)"
            elif "book" in cls_name or "notebook" in cls_name:
                color = (0, 0, 255)
                label = f"VIOLATION: UNAUTHORIZED_EXAM_MATERIAL [BOOK] ({det.confidence*100:.0f}%)"
            elif "laptop" in cls_name:
                color = (0, 0, 255)
                label = f"VIOLATION: UNAUTHORIZED_EXAM_MATERIAL [LAPTOP] ({det.confidence*100:.0f}%)"
            elif "cheating" in cls_name:
                color = (0, 0, 255)
                label = f"VIOLATION: UNAUTHORIZED_EXAM_MATERIAL ({det.confidence*100:.0f}%)"
            elif "hand_signalling" in cls_name:
                color = (0, 165, 255)
                label = f"ALERT: Hand Gesture ({det.confidence*100:.0f}%)"
            elif "headphone" in cls_name or "earphone" in cls_name:
                color = (0, 0, 255)
                label = f"VIOLATION: UNAUTHORIZED_EXAM_MATERIAL [HEADPHONE] ({det.confidence*100:.0f}%)"
            elif "tv" in cls_name or "monitor" in cls_name:
                color = (0, 0, 255)
                label = f"VIOLATION: UNAUTHORIZED_EXAM_MATERIAL [DISPLAY] ({det.confidence*100:.0f}%)"
            elif "person" in cls_name:
                t_id_str = f" [ID:{det.track_id}]" if det.track_id is not None else ""
                if det is primary_person or len(person_dets) == 1:
                    color = (255, 200, 0)
                    label = f"Student{t_id_str} ({det.confidence*100:.0f}%)"
                else:
                    dist = 0.0
                    if primary_person:
                        dist = math.sqrt(
                            ((det.box[0] + det.box[2]) / 2.0 - (primary_person.box[0] + primary_person.box[2]) / 2.0) ** 2 +
                            ((det.box[1] + det.box[3]) / 2.0 - (primary_person.box[1] + primary_person.box[3]) / 2.0) ** 2
                        )
                    if len(person_dets) > 1 and dist > 120.0:
                        color = (0, 0, 255)
                        label = f"ALERT: Secondary Person{t_id_str} ({det.confidence*100:.0f}%)"
                    else:
                        color = (255, 200, 0)
                        label = f"Student{t_id_str} ({det.confidence*100:.0f}%)"
            else:
                color = (0, 255, 0)
                label = f"{det.class_name.upper()} ({det.confidence*100:.0f}%)"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, max(0, y1 - 20)), (x1 + lw + 8, max(0, y1)), color, -1)
            cv2.putText(frame, label, (x1 + 4, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        # Draw candidate box from face detection if detector is an object-only model
        if not person_dets and pose_gaze.face_box:
            fx1, fy1, fx2, fy2 = [int(v) for v in pose_gaze.face_box]
            bx1 = max(0, fx1 - int((fx2 - fx1) * 0.7))
            by1 = max(0, fy1 - int((fy2 - fy1) * 0.25))
            bx2 = min(w, fx2 + int((fx2 - fx1) * 0.7))
            by2 = min(h, fy2 + int((fy2 - fy1) * 2.6))
            color = (255, 200, 0)
            label = "Student [ID:1] (Face Verified)"
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, 2)
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (bx1, max(0, by1 - 20)), (bx1 + lw + 8, max(0, by1)), color, -1)
            cv2.putText(frame, label, (bx1 + 4, max(0, by1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        # 2. Draw Hand Signalling Bounding Boxes (suppressed when phone detected)
        phone_or_chit_in_frame = any(
            (("phone" in d.class_name.lower() or "cell" in d.class_name.lower() or getattr(d, "class_id", -1) in (4, 67)) and d.confidence >= self.phone_conf_threshold)
            or ("chit in hand" in d.class_name.lower())
            for d in detections
        )
        if getattr(pose_gaze, "hand_boxes", None) and not phone_or_chit_in_frame:
            for h_box in pose_gaze.hand_boxes:
                hx1, hy1, hx2, hy2 = [int(v) for v in h_box]
                is_signalling = getattr(pose_gaze, "hand_signalling", False)
                fingers = getattr(pose_gaze, "extended_fingers", 0)
                if is_signalling or fingers >= 1:
                    h_color = (0, 0, 255)
                    if fingers <= 4:
                        h_label = f"SUSPICIOUS: FINGER SIGNALLING ({fingers} Fingers)"
                    else:
                        h_label = f"HAND RAISED ({fingers} Fingers)"
                else:
                    h_color = (0, 215, 255)
                    h_label = "HAND DETECTED (Resting)"

                cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), h_color, 2)
                (hw, hh), _ = cv2.getTextSize(h_label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                cv2.rectangle(frame, (hx1, max(0, hy1 - 20)), (hx1 + hw + 8, max(0, hy1)), h_color, -1)
                cv2.putText(frame, h_label, (hx1 + 4, max(0, hy1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        # 3. Draw 3D Gaze / Head Pose Vector
        if pose_gaze.face_detected and pose_gaze.landmarks_2d:
            nose_pt = pose_gaze.landmarks_2d[0]
            p1 = (int(nose_pt[0]), int(nose_pt[1]))

            if pose_gaze.nose_projection_2d:
                p2 = (int(pose_gaze.nose_projection_2d[0]), int(pose_gaze.nose_projection_2d[1]))
                arrow_color = (0, 0, 255) if pose_gaze.is_looking_away else (0, 255, 0)
                cv2.arrowedLine(frame, p1, p2, arrow_color, 2, tipLength=0.25)

            for pt in pose_gaze.landmarks_2d:
                cv2.circle(frame, (int(pt[0]), int(pt[1])), 2, (0, 255, 255), -1)

        # 4. Render Top HUD Banner
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 55), (20, 20, 25), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        if risk.risk_level == "CRITICAL":
            risk_color = (0, 0, 255)
        elif risk.risk_level == "SUSPICIOUS":
            risk_color = (0, 165, 255)
        elif risk.risk_level == "MONITOR":
            risk_color = (0, 215, 255)
        else:
            risk_color = (0, 255, 100)

        cv2.putText(frame, "EVIGUARD PROCTOR", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        risk_text = f"THREAT: {risk.smoothed_score:.0f}/100 [{risk.risk_level}]"
        cv2.putText(frame, risk_text, (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, risk_color, 2, cv2.LINE_AA)

        pose_text = f"Yaw:{pose_gaze.yaw:+.1f} Pitch:{pose_gaze.pitch:+.1f}" if pose_gaze.face_detected else "NO FACE"
        cv2.putText(frame, pose_text, (w - 240, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

        gaze_str = f"Gaze: {pose_gaze.gaze_direction}" if pose_gaze.face_detected else "CANDIDATE ABSENT"
        gaze_col = (0, 0, 255) if (pose_gaze.is_looking_away or not pose_gaze.face_detected) else (0, 255, 120)
        cv2.putText(frame, gaze_str, (w - 280, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, gaze_col, 2 if gaze_col == (0, 0, 255) else 1, cv2.LINE_AA)

        # 5. Critical Warning Strip if Active Violations
        if risk.active_violations:
            banner_overlay = frame.copy()
            cv2.rectangle(banner_overlay, (0, h - 35), (w, h), (0, 0, 180), -1)
            cv2.addWeighted(banner_overlay, 0.8, frame, 0.2, 0, frame)
            has_unauth_active = any(
                "UNAUTHORIZED" in v.upper() or "PHONE" in v.upper() or "BOOK" in v.upper() or "NOTES" in v.upper() or "CHIT" in v.upper() or "PAPER" in v.upper()
                for v in risk.active_violations
            )
            if has_unauth_active:
                warning_text = "VIOLATION: UNAUTHORIZED EXAM MATERIAL DETECTED"
            else:
                clean_v = [v[11:] if v.startswith("VIOLATION: ") else (v[7:] if v.startswith("ALERT: ") else v) for v in risk.active_violations]
                warning_text = f"VIOLATION: {' | '.join(clean_v)}"
            cv2.putText(frame, warning_text, (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

        return frame
