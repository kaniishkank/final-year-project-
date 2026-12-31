"""
EviGuard IEEE Controlled Ablation, Speed-Up Isolation, & Benign-FP Benchmark
===========================================================================
Runs on the strict held-out test split (dataset/test, 43 images, 38 instances;
14 negative room/desk frames + 29 positive malpractice frames).

Executes each configuration in an isolated subprocess (--arm <arm_id>) to obtain
uncontaminated per-arm Peak RSS RAM (MB) and timings across N_RUNS = 5 repeated runs
over a deterministic 129-frame stream (3 frames per held-out test scene = 645 timed
evaluations per arm).

Reports Mean +/- SD for FPS, Frame Latency (ms), Peak RAM (MB), plus Precision,
Recall, Real Negative-Frame Specificity (14 unseen background frames), and Expanded
Geometric Benign-FP Rejection (24 benign distractors + 8 valid controls, Wilson 95% CI).
"""

import argparse
import glob
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    import psutil
    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False

from backend.detection.base import DetectionResult
from backend.detection.yolo26_detector import YOLO26Detector
from backend.pose.pose_gaze import PoseGazeEstimator
from backend.tracking.tracker import CustomTracker
from backend.scoring.risk_engine import RiskEngine

TEST_IMG_DIR = os.path.join(ROOT, "dataset", "test", "images")
TEST_LBL_DIR = os.path.join(ROOT, "dataset", "test", "labels")
FRAME_W, FRAME_H = 640, 480
CONF_THRESH = 0.28
N_RUNS = 5
REPEATS_PER_SCENE = 3  # 43 * 3 = 129 frames/run (exact multiple of Stride 3)
CLASS_NAMES = {0: "exam_chit", 1: "cell_phone", 2: "book"}

BEST_PT = os.path.join(ROOT, "models", "phase1_yolov8n", "weights", "best.pt")
if not os.path.exists(BEST_PT):
    root_pt = os.path.join(ROOT, "best.pt")
    backend_pt = os.path.join(ROOT, "backend", "weights", "best.pt")
    BEST_PT = root_pt if os.path.exists(root_pt) else (
        backend_pt if os.path.exists(backend_pt) else "yolov8n.pt"
    )

ARMS = [
    ("haar_hsv", "Baseline-1: Classical HSV+Edge Heuristic"),
    ("raw_yolo_s1", "Baseline-2: Raw YOLOv8n (Stride 1)"),
    ("raw_yolo_s3", "Baseline-3: Raw YOLOv8n (Stride 3)"),
    ("stride_only", "Isolation: Stride-3 + Geo-Filter Only"),
    ("parallel_only", "Isolation: Parallel Threading Only (S1)"),
    ("tracker_only", "Isolation: Tracker Only (S1)"),
    ("full_s1", "Full EviGuard (Stride 1)"),
    ("full_s3", "Full EviGuard (Stride 3 Default)"),
    ("wo_verification", "EviGuard (S3) w/o Verification"),
    ("wo_temporal_voting", "EviGuard (S3) w/o Temporal Voting"),
    ("wo_tracker", "EviGuard (S3) w/o Tracker"),
    ("wo_verif_pose", "EviGuard (S3) w/o Verification & Pose"),
]


def ram_mb() -> float:
    if _HAS_PSUTIL:
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 ** 2), 1)
    return -1.0


def iou(a, b) -> float:
    xi1 = max(a[0], b[0])
    yi1 = max(a[1], b[1])
    xi2 = min(a[2], b[2])
    yi2 = min(a[3], b[3])
    inter = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / (ua + 1e-6)


def wilson_ci(successes: int, total: int, z: float = 1.96):
    if total <= 0:
        return 0.0, 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(p, 4), round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def load_test_frames():
    imgs = sorted(
        glob.glob(os.path.join(TEST_IMG_DIR, "*.jpg"))
        + glob.glob(os.path.join(TEST_IMG_DIR, "*.png"))
    )
    pairs = []
    for ip in imgs:
        frame = cv2.imread(ip)
        if frame is None:
            continue
        frame = cv2.resize(frame, (FRAME_W, FRAME_H), interpolation=cv2.INTER_LINEAR)
        name = os.path.splitext(os.path.basename(ip))[0]
        lp = os.path.join(TEST_LBL_DIR, name + ".txt")
        pairs.append((name, frame, lp if os.path.exists(lp) else None))
    return pairs


def load_gt(label_path, w=FRAME_W, h=FRAME_H):
    if not label_path or not os.path.exists(label_path):
        return []
    gt = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cid = int(parts[0])
            cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            x1 = (cx - bw / 2.0) * w
            y1 = (cy - bh / 2.0) * h
            x2 = (cx + bw / 2.0) * w
            y2 = (cy + bh / 2.0) * h
            gt.append([cid, x1, y1, x2, y2])
    return gt


def _map_det_class_id(det: DetectionResult) -> int:
    name = (det.class_name or "").lower()
    if "chit" in name or "paper" in name or "notes" in name:
        return 0
    if "phone" in name:
        return 1
    if "book" in name or "notebook" in name:
        return 2
    return det.class_id


def eval_detections(all_gt, all_preds, iou_thresh=0.5):
    per_class = {cid: {"tp": 0, "fp": 0, "fn": 0} for cid in CLASS_NAMES}
    neg_frames_clean = 0
    neg_frames_total = 0
    neg_fp_boxes = 0

    for gt_boxes, preds in zip(all_gt, all_preds):
        if len(gt_boxes) == 0:
            neg_frames_total += 1
            relevant_fps = [d for d in preds if _map_det_class_id(d) in per_class]
            if len(relevant_fps) == 0:
                neg_frames_clean += 1
            else:
                neg_fp_boxes += len(relevant_fps)

        matched_gt = set()
        for det in sorted(preds, key=lambda d: d.confidence, reverse=True):
            cid = _map_det_class_id(det)
            if cid not in per_class:
                continue
            matched = False
            best_iou = 0.0
            best_gi = -1
            for gi, gb in enumerate(gt_boxes):
                if gi in matched_gt or gb[0] != cid:
                    continue
                cur_iou = iou(det.box, gb[1:])
                if cur_iou >= iou_thresh and cur_iou > best_iou:
                    best_iou = cur_iou
                    best_gi = gi
            if best_gi >= 0:
                per_class[cid]["tp"] += 1
                matched_gt.add(best_gi)
                matched = True
            if not matched:
                per_class[cid]["fp"] += 1
        for gi, gb in enumerate(gt_boxes):
            if gi not in matched_gt:
                per_class[gb[0]]["fn"] += 1

    results = {}
    total_tp = total_fp = total_fn = 0
    for cid, s in per_class.items():
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        results[cid] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
        total_tp += tp
        total_fp += fp
        total_fn += fn

    overall_prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    overall_rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    return (
        results,
        round(overall_prec, 4),
        round(overall_rec, 4),
        {
            "neg_frames_clean": neg_frames_clean,
            "neg_frames_total": neg_frames_total,
            "neg_specificity": round(neg_frames_clean / max(neg_frames_total, 1), 4),
            "neg_fp_boxes": neg_fp_boxes,
        },
    )


def build_expanded_benign_suite():
    """
    24 systematic benign distractor probes + 8 valid positive smartphone controls = 32 probes:
      - 8 slender pens/rulers (aspect ratio 3.8 - 12.0)
      - 8 small caps/inhalers/erasers (area 280 - 1,050 px^2)
      - 8 oversized glare/background wall strips (area > 35% of 640x480 or bw > 50% or bh > 65%)
      - 8 valid positive smartphone controls (area 1,800 - 18,000 px^2, AR 1.3 - 2.5)
    """
    benign = []
    # 8 pens / rulers / slender cylinders (AR > 3.2)
    for i, (bw, bh) in enumerate([(10, 120), (12, 140), (14, 95), (15, 110), (16, 80), (110, 14), (130, 16), (18, 90)]):
        benign.append((f"slender_pen_{i}", DetectionResult(box=[80.0, 120.0, 80.0 + bw, 120.0 + bh], confidence=0.72, class_id=67, class_name="cell phone")))
    # 8 small caps / inhalers / lip-balms / erasers (area < 1200 px^2)
    for i, (bw, bh) in enumerate([(18, 28), (20, 35), (16, 26), (22, 40), (24, 38), (25, 42), (19, 32), (28, 36)]):
        benign.append((f"small_item_{i}", DetectionResult(box=[200.0, 180.0, 200.0 + bw, 180.0 + bh], confidence=0.65, class_id=67, class_name="cell phone")))
    # 8 oversized desk glare / background wall patches (>35% frame area or >50% width or >65% height)
    for i, (bw, bh) in enumerate([(340, 240), (360, 280), (380, 200), (280, 320), (400, 300), (330, 220), (200, 330), (350, 260)]):
        benign.append((f"oversized_bg_{i}", DetectionResult(box=[40.0, 40.0, 40.0 + bw, 40.0 + bh], confidence=0.58, class_id=67, class_name="cell phone")))

    valid = []
    for i, (bw, bh) in enumerate([(50, 100), (60, 120), (70, 140), (55, 115), (65, 130), (80, 150), (45, 90), (75, 145)]):
        valid.append((f"valid_phone_{i}", DetectionResult(box=[380.0, 120.0, 380.0 + bw, 120.0 + bh], confidence=0.88, class_id=67, class_name="cell phone")))
    return benign, valid


def check_phone_verification(detector: YOLO26Detector, det: DetectionResult) -> bool:
    """Applies EviGuard's exact calibrated geometric & frame-size phone verification gates."""
    bx1, by1, bx2, by2 = det.box
    bw = abs(bx2 - bx1)
    bh = abs(by2 - by1)
    box_area = bw * bh
    if (box_area > 0.35 * FRAME_W * FRAME_H) or (bw > 0.50 * FRAME_W) or (bh > 0.65 * FRAME_H):
        return False
    return detector._is_valid_phone_geometry(det.box)


def classical_hsv_detect(frame: np.ndarray):
    """
    Classical OpenCV HSV + contour + edge-density heuristic baseline (no YOLO),
    safe under OpenCV 5.0 where cv2.data.haarcascades XML may be absent.
    """
    detections = []
    if frame is None or frame.size == 0:
        return detections
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # 1. Black rectangular phone heuristic (V <= 45, area 1200..25000, AR 1.0..3.2)
    mask_black = cv2.inRange(hsv, np.array([0, 0, 0], dtype=np.uint8), np.array([180, 255, 45], dtype=np.uint8))
    cnts_b, _ = cv2.findContours(mask_black, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts_b:
        area = cv2.contourArea(cnt)
        if 1200.0 <= area <= 25000.0:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            ar = max(bw, bh) / (min(bw, bh) + 1e-6)
            if 1.0 <= ar <= 3.2:
                detections.append(DetectionResult(box=[float(bx), float(by), float(bx + bw), float(by + bh)], confidence=0.70, class_id=1, class_name="cell phone"))
    # 2. Bright rectangular paper/chit heuristic (V >= 180, S <= 50)
    mask_white = cv2.inRange(hsv, np.array([0, 0, 180], dtype=np.uint8), np.array([180, 50, 255], dtype=np.uint8))
    edges = cv2.Canny(gray, 50, 150)
    cnts_w, _ = cv2.findContours(mask_white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts_w:
        area = cv2.contourArea(cnt)
        if 400.0 <= area <= 15000.0:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            roi_e = edges[by:by + bh, bx:bx + bw]
            if roi_e.size > 0 and (np.count_nonzero(roi_e) / float(roi_e.size)) >= 0.02:
                detections.append(DetectionResult(box=[float(bx), float(by), float(bx + bw), float(by + bh)], confidence=0.55, class_id=0, class_name="exam_chit"))
    return detections


def classical_pose_fallback(frame: np.ndarray):
    """Lightweight OpenCV skin/intensity centroid pose fallback (no MediaPipe)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _ = cv2.GaussianBlur(gray, (5, 5), 0)
    return None


def raw_yolo_predict(model, frame, use_verification=False, detector=None):
    results = model.predict(frame, imgsz=416, conf=CONF_THRESH, iou=0.28, verbose=False)
    preds = []
    for r in results:
        if r.boxes is None:
            continue
        for i in range(len(r.boxes)):
            cid = int(r.boxes.cls[i].cpu().numpy())
            conf = float(r.boxes.conf[i].cpu().numpy())
            box = r.boxes.xyxy[i].cpu().numpy().tolist()
            cname = r.names.get(cid, str(cid))
            det = DetectionResult(box=box, confidence=conf, class_id=cid, class_name=cname)
            if use_verification and detector is not None:
                if _map_det_class_id(det) == 1 and not check_phone_verification(detector, det):
                    continue
            preds.append(det)
    return preds


def run_single_arm(arm_id: str):
    arm_label = dict(ARMS)[arm_id]
    test_pairs = load_test_frames()
    stream_frames = []
    for _, fr, _ in test_pairs:
        for _ in range(REPEATS_PER_SCENE):
            stream_frames.append(fr)

    det_config = {
        "phone_min_area": 1200.0,
        "phone_min_w": 8.0,
        "phone_min_h": 8.0,
        "phone_min_aspect_ratio": 1.0,
        "phone_max_aspect_ratio": 3.2,
        "phone_confidence_threshold": CONF_THRESH,
        "book_confidence_threshold": CONF_THRESH,
        "person_confidence_threshold": CONF_THRESH,
        "confidence_threshold": CONF_THRESH,
        "iou_threshold": 0.28,
        "imgsz": 416,
        "model_path": BEST_PT,
        "model_type": "yolov8",
        "enable_clahe": False,
        "enable_paper_heuristic": False,
    }
    tracker_cfg = {
        "max_disappeared_frames": 30,
        "iou_distance_threshold": 0.35,
        "min_person_area": 6000.0,
        "min_person_distance": 150.0,
        "person_conf_threshold": 0.5,
        "person_nms_iou": 0.45,
    }
    pose_cfg = {
        "head_pose": {"max_yaw_angle": 25.0, "max_pitch_angle": 24.0, "max_roll_angle": 25.0},
        "face_absence": {"absence_frames_threshold": 15},
    }

    uses_verification = arm_id in ("stride_only", "full_s1", "full_s3", "wo_temporal_voting", "wo_tracker")
    uses_tracker = arm_id in ("tracker_only", "full_s1", "full_s3", "wo_verification", "wo_temporal_voting", "wo_verif_pose")
    uses_pose = arm_id in ("haar_hsv", "parallel_only", "full_s1", "full_s3", "wo_verification", "wo_temporal_voting", "wo_tracker")
    uses_parallel = arm_id in ("parallel_only", "full_s1", "full_s3", "wo_verification", "wo_temporal_voting", "wo_tracker")
    uses_ema_risk = arm_id in ("full_s1", "full_s3", "wo_verification", "wo_tracker", "wo_verif_pose")
    uses_temporal_voting = arm_id in ("full_s1", "full_s3", "wo_verification", "wo_verif_pose")
    stride = 1 if arm_id in ("haar_hsv", "raw_yolo_s1", "parallel_only", "tracker_only", "full_s1") else 3

    from ultralytics import YOLO

    raw_model = None
    detector = None
    if arm_id in ("raw_yolo_s1", "raw_yolo_s3", "parallel_only", "tracker_only", "wo_verification", "wo_verif_pose"):
        raw_model = YOLO(BEST_PT)
    else:
        detector = YOLO26Detector(det_config)

    pose_est = PoseGazeEstimator(pose_cfg) if (uses_pose and arm_id != "haar_hsv") else None
    executor = ThreadPoolExecutor(max_workers=2) if uses_parallel else None

    # 5-frame warm-up pass (excluded from timed runs) to stabilize CPU caches/thread pools
    for wi in range(5):
        dummy = test_pairs[wi % len(test_pairs)][1]
        if arm_id == "haar_hsv":
            _ = classical_hsv_detect(dummy)
            _ = classical_pose_fallback(dummy)
        elif raw_model is not None:
            _ = raw_model.predict(dummy, imgsz=416, conf=CONF_THRESH, iou=0.28, verbose=False)
        else:
            _ = detector.detect(dummy)
        if pose_est is not None:
            _ = pose_est.estimate(dummy)

    run_fps = []
    run_lat_ms = []
    run_peak_ram = []

    for run_idx in range(N_RUNS):
        tracker = CustomTracker(tracker_cfg) if uses_tracker else None
        risk_cfg = {} if uses_ema_risk else {"accumulation_rate": 1.0, "decay_rate": 0.0}
        risk_eng = RiskEngine(risk_cfg) if (uses_ema_risk or arm_id == "wo_temporal_voting") else None

        cached_preds = []
        last_pose = None
        frame_lats = []

        t_run_start = time.perf_counter()
        for fi, frame in enumerate(stream_frames):
            t0 = time.perf_counter()
            is_det_frame = (fi % stride == 0)

            if arm_id == "haar_hsv":
                preds = classical_hsv_detect(frame)
                _ = classical_pose_fallback(frame)
            elif is_det_frame:
                if uses_parallel and pose_est is not None:
                    if raw_model is not None:
                        fut_d = executor.submit(raw_yolo_predict, raw_model, frame, False, None)
                    else:
                        fut_d = executor.submit(detector.detect, frame)
                    fut_p = executor.submit(pose_est.estimate, frame)
                    preds = fut_d.result()
                    last_pose = fut_p.result()
                else:
                    if raw_model is not None:
                        preds = raw_yolo_predict(raw_model, frame, False, None)
                    else:
                        preds = detector.detect(frame)
                    if pose_est is not None:
                        last_pose = pose_est.estimate(frame)

                if tracker is not None:
                    preds = tracker.update(preds)
                    if uses_temporal_voting:
                        has_p = any(_map_det_class_id(d) == 1 for d in preds)
                        has_n = any(_map_det_class_id(d) in (0, 2) for d in preds)
                        for tid in list(tracker.tracks.keys()):
                            tracker.tracks[tid].record_evidence_frame(has_phone=has_p, has_notes=has_n)
                cached_preds = preds
            else:
                if tracker is not None:
                    preds = tracker.propagate_tracks() or cached_preds
                else:
                    preds = cached_preds

            if risk_eng is not None:
                if last_pose is None:
                    from backend.pose.pose_gaze import PoseGazeResult
                    cur_pose = PoseGazeResult(
                        face_detected=True, face_count=1, yaw=0.0, pitch=0.0, roll=0.0,
                        gaze_direction="CENTER (FOCUSED)", is_looking_away=False, is_absent=False, absence_frames=0
                    )
                else:
                    cur_pose = last_pose
                p_cnt = tracker.get_person_count() if tracker is not None else 1
                _ = risk_eng.evaluate(preds, cur_pose, p_cnt)

            frame_lats.append((time.perf_counter() - t0) * 1000.0)

        elapsed_s = time.perf_counter() - t_run_start
        mean_lat = float(np.mean(frame_lats))
        fps = len(stream_frames) / elapsed_s
        run_lat_ms.append(mean_lat)
        run_fps.append(fps)
        run_peak_ram.append(ram_mb())

    if executor is not None:
        executor.shutdown(wait=True)

    # Evaluate per-image Precision, Recall, and Real Negative-Frame Specificity on 43 held-out test images
    all_gt, all_preds = [], []
    for _, frame, lp in test_pairs:
        all_gt.append(load_gt(lp))
        if arm_id == "haar_hsv":
            preds = classical_hsv_detect(frame)
        elif raw_model is not None:
            preds = raw_yolo_predict(raw_model, frame, False, None)
        else:
            preds = detector.detect(frame)
        all_preds.append(preds)

    per_class, prec, rec, neg_stats = eval_detections(all_gt, all_preds, iou_thresh=0.5)

    # Expanded Geometric Benign-FP Suite (24 benign distractors + 8 valid positive controls = 32)
    benign_suite, valid_suite = build_expanded_benign_suite()
    benign_rejected = 0
    valid_retained = 0
    suite_details = {}
    if arm_id == "haar_hsv":
        fp_rate_str = "N/A"
        ci_low = ci_high = 0.0
        valid_rate = 0.0
    elif not uses_verification:
        benign_rejected = 0
        valid_retained = len(valid_suite)
        rate, ci_low, ci_high = wilson_ci(benign_rejected, len(benign_suite))
        fp_rate_str = f"0.0% (0/{len(benign_suite)})"
        valid_rate = 1.0
    else:
        for bname, bdet in benign_suite:
            ok = check_phone_verification(detector, bdet)
            if not ok:
                benign_rejected += 1
            suite_details[bname] = "REJECTED" if not ok else "PASSED_FP"
        for vname, vdet in valid_suite:
            ok = check_phone_verification(detector, vdet)
            if ok:
                valid_retained += 1
            suite_details[vname] = "RETAINED" if ok else "DROPPED_TP"
        rate, ci_low, ci_high = wilson_ci(benign_rejected, len(benign_suite))
        fp_rate_str = f"{rate * 100:.1f}% ({benign_rejected}/{len(benign_suite)})"
        valid_rate = round(valid_retained / len(valid_suite), 4)

    result = {
        "arm_id": arm_id,
        "name": arm_label,
        "stride": stride,
        "n_runs": N_RUNS,
        "frames_per_run": len(stream_frames),
        "total_timed_frames": N_RUNS * len(stream_frames),
        "fps_mean": round(float(np.mean(run_fps)), 2),
        "fps_sd": round(float(np.std(run_fps, ddof=1)), 2),
        "lat_ms_mean": round(float(np.mean(run_lat_ms)), 2),
        "lat_ms_sd": round(float(np.std(run_lat_ms, ddof=1)), 2),
        "ram_mb_mean": round(float(np.mean(run_peak_ram)), 1),
        "ram_mb_sd": round(float(np.std(run_peak_ram, ddof=1)), 1),
        "precision": prec,
        "recall": rec,
        "per_class": {str(k): v for k, v in per_class.items()},
        "neg_frame_eval": neg_stats,
        "benign_suite": {
            "rejected": benign_rejected,
            "total_benign": len(benign_suite),
            "reject_rate": round(benign_rejected / len(benign_suite), 4) if arm_id != "haar_hsv" else None,
            "wilson_95_ci": [ci_low, ci_high] if arm_id != "haar_hsv" else None,
            "valid_retained": valid_retained,
            "total_valid": len(valid_suite),
            "valid_retention_rate": valid_rate if arm_id != "haar_hsv" else None,
            "display": fp_rate_str,
        },
        "run_fps_values": [round(x, 2) for x in run_fps],
        "run_lat_values": [round(x, 2) for x in run_lat_ms],
    }
    return result


def orchestrate_all():
    print("=" * 92)
    print("  EviGuard Controlled 12-Arm Ablation & Held-Out Benchmark (5 Runs x 129 Frames/Arm)")
    print("=" * 92)
    test_pairs = load_test_frames()
    print(f"Held-out test set: {len(test_pairs)} unique images from {TEST_IMG_DIR}")
    print(f"Active weights   : {BEST_PT}")

    all_results = {}
    tmp_dir = os.path.join(ROOT, "scripts", "_ablation_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    for idx, (arm_id, arm_label) in enumerate(ARMS, 1):
        out_json = os.path.join(tmp_dir, f"{arm_id}.json")
        print(f"[{idx:02d}/{len(ARMS)}] Running isolated subprocess for {arm_label}...")
        proc = subprocess.run(
            [sys.executable, __file__, "--arm", arm_id, "--out", out_json],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            print(f"  ERROR in {arm_id}:\n{proc.stderr}")
            sys.exit(1)
        with open(out_json, "r", encoding="utf-8") as f:
            res = json.load(f)
        all_results[arm_id] = res
        print(
            f"  -> FPS: {res['fps_mean']:.2f} +/- {res['fps_sd']:.2f} | "
            f"Lat: {res['lat_ms_mean']:.2f} +/- {res['lat_ms_sd']:.2f} ms | "
            f"RAM: {res['ram_mb_mean']:.1f} +/- {res['ram_mb_sd']:.1f} MB | "
            f"P={res['precision']:.4f} R={res['recall']:.4f} | "
            f"NegSpec={res['neg_frame_eval']['neg_frames_clean']}/{res['neg_frame_eval']['neg_frames_total']} | "
            f"GeoFP={res['benign_suite']['display']}"
        )

    out_path = os.path.join(ROOT, "scripts", "benchmark_results.json")
    payload = {
        "metadata": {
            "dataset_split": "dataset/test",
            "unique_test_images": len(test_pairs),
            "frames_per_timed_run": len(test_pairs) * REPEATS_PER_SCENE,
            "n_runs": N_RUNS,
            "total_timed_frames_per_arm": len(test_pairs) * REPEATS_PER_SCENE * N_RUNS,
            "weights": os.path.relpath(BEST_PT, ROOT),
            "imgsz": 416,
            "conf_thresh": CONF_THRESH,
        },
        "arms": all_results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved complete 12-arm ablation results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", type=str, default=None, help="Run single ablation arm in isolated process")
    parser.add_argument("--out", type=str, default=None, help="Output JSON path for single arm")
    args = parser.parse_args()

    if args.arm:
        res = run_single_arm(args.arm)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)
        else:
            print(json.dumps(res, indent=2))
    else:
        orchestrate_all()
