"""
Track 3: Video Behavioural Event Timeline Validator.
Evaluates discrete BehaviouralEvent episodes (either predicted from video via EviGuardPipeline
or supplied via precomputed episodes) against manually annotated ground-truth event intervals,
reporting per-event-type and overall Precision, Recall, and F1 plus sample-size caveats.
"""

import argparse
import json
import os
import sys
import tempfile
from typing import Dict, Any, List, Optional, Tuple
import cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend.db.models import DatabaseManager  # noqa: E402
from backend.detection.base import DetectionResult  # noqa: E402
from backend.pipeline import EviGuardPipeline  # noqa: E402
from backend.scoring.temporal_analyzer import normalize_signal_to_event_type  # noqa: E402


def compute_interval_iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = max(a_end, b_end) - min(a_start, b_start)
    if union <= 0.0:
        return 1.0 if a_start == b_start else 0.0
    return inter / union


def normalize_annotations(
    raw_items: List[Dict[str, Any]],
    fps: float = 30.0,
) -> List[Dict[str, Any]]:
    """Normalizes ground-truth annotations supporting either timestamp seconds or frame numbers."""
    out = []
    for item in raw_items:
        ev_type = normalize_signal_to_event_type(item.get("event_type", "")) or str(item.get("event_type", "")).upper()
        if "start_time" in item and "end_time" in item:
            s_t = float(item["start_time"])
            e_t = float(item["end_time"])
        elif "start_frame" in item and "end_frame" in item:
            s_t = float(item["start_frame"]) / max(1.0, fps)
            e_t = float(item["end_frame"]) / max(1.0, fps)
        else:
            continue
        out.append({"event_type": ev_type, "start_ts": s_t, "end_ts": max(s_t, e_t)})
    return out


def evaluate_event_timeline(
    predicted_events: List[Dict[str, Any]],
    ground_truth_events: List[Dict[str, Any]],
    iou_threshold: float = 0.25,
    tolerance_sec: float = 1.0,
) -> Dict[str, Any]:
    """Computes greedy 1-to-1 event-level TP, FP, FN, Precision, Recall, and F1 per event_type."""
    preds = [
        {
            "event_type": normalize_signal_to_event_type(p.get("event_type", "")) or str(p.get("event_type", "")).upper(),
            "start_ts": float(p.get("start_ts", p.get("start_time", 0.0))),
            "end_ts": float(p.get("end_ts", p.get("end_time", 0.0))),
        }
        for p in predicted_events
    ]
    gts = [
        {
            "event_type": normalize_signal_to_event_type(g.get("event_type", "")) or str(g.get("event_type", "")).upper(),
            "start_ts": float(g.get("start_ts", g.get("start_time", 0.0))),
            "end_ts": float(g.get("end_ts", g.get("end_time", 0.0))),
        }
        for g in ground_truth_events
    ]

    all_types = sorted({e["event_type"] for e in preds} | {e["event_type"] for e in gts})
    per_class: Dict[str, Dict[str, Any]] = {}
    tot_tp = tot_fp = tot_fn = 0

    for ev_t in all_types:
        p_cls = [p for p in preds if p["event_type"] == ev_t]
        g_cls = [g for g in gts if g["event_type"] == ev_t]
        matched_gt = set()
        tp = 0

        for p in p_cls:
            best_idx = -1
            best_iou = -1.0
            for idx, g in enumerate(g_cls):
                if idx in matched_gt:
                    continue
                iou = compute_interval_iou(p["start_ts"], p["end_ts"], g["start_ts"], g["end_ts"])
                center_dist = abs(((p["start_ts"] + p["end_ts"]) / 2.0) - ((g["start_ts"] + g["end_ts"]) / 2.0))
                if (iou >= iou_threshold or center_dist <= tolerance_sec) and iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx >= 0:
                matched_gt.add(best_idx)
                tp += 1

        fp = len(p_cls) - tp
        fn = len(g_cls) - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[ev_t] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn

    overall_p = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    overall_r = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    overall_f1 = (2 * overall_p * overall_r / (overall_p + overall_r)) if (overall_p + overall_r) > 0 else 0.0

    limitation_note = None
    if len(gts) < 10:
        limitation_note = (
            f"Small-sample caveat: only {len(gts)} ground-truth behavioural event(s) evaluated; "
            "report metrics as preliminary proof-of-concept rather than population estimates."
        )

    return {
        "total_ground_truth": len(gts),
        "total_predicted": len(preds),
        "tp": tot_tp,
        "fp": tot_fp,
        "fn": tot_fn,
        "precision": round(overall_p, 4),
        "recall": round(overall_r, 4),
        "f1": round(overall_f1, 4),
        "per_class": per_class,
        "limitation_note": limitation_note,
    }


def run_video_clip_validation(
    video_path: str,
    annotations_json_path: str,
    config_path: str = "config.yaml",
    iou_threshold: float = 0.25,
) -> Dict[str, Any]:
    """Runs EviGuardPipeline on an annotated clip using video timestamps and validates BehaviouralEvents."""
    with open(annotations_json_path, "r", encoding="utf-8") as f:
        raw_gt = json.load(f)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0:
        fps = 30.0
    gt_events = normalize_annotations(raw_gt if isinstance(raw_gt, list) else raw_gt.get("events", []), fps=fps)

    tmp_dir = tempfile.mkdtemp(prefix="eviguard_vidval_")
    pipeline = EviGuardPipeline(config_path)
    pipeline.db = DatabaseManager(f"sqlite:///{os.path.join(tmp_dir, 'val.db')}")
    pipeline.evidence_dir = tmp_dir
    pipeline._log_forensic_entry = lambda *a, **kw: None

    pipeline.db.create_session("VAL_VID_01", "CAND-VAL", "Validation Candidate", os.path.basename(video_path))
    predicted_rel = []
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            vid_ts = frame_idx / fps
            frame_idx += 1

            det_res = pipeline.detector.detect(frame)
            pose_res = pipeline.pose_gaze.estimate(frame)

            # Merge custom Phase II malpractice detections from robust_engine alongside generic detections
            s_bbox = getattr(pose_res, "face_box", None) if pose_res else None
            h_boxes = getattr(pose_res, "hand_boxes", None) if pose_res else None
            verified_viols, _ = pipeline.robust_engine.process(frame, student_face_box=s_bbox, hand_boxes=h_boxes)
            merged_dets = [
                d for d in det_res
                if d.class_name.lower() not in ("cell phone", "phone", "book", "unauthorized paper/notes", "notes", "paper")
            ]
            for v in verified_viols:
                sec_tag = v.get("secondary_tag", v.get("category", "material"))
                c_id = 67 if sec_tag == "phone" else (2 if sec_tag == "headphone" else (63 if sec_tag == "device" else 73))
                dr = DetectionResult(
                    box=[float(x) for x in v["box"]],
                    confidence=float(v.get("conf", 0.90)),
                    class_id=c_id,
                    class_name="unauthorized_exam_material",
                )
                setattr(dr, "secondary_tag", sec_tag)
                merged_dets.append(dr)

            tracked = pipeline.tracker.update(merged_dets)
            p_cnt = max(1, len([d for d in tracked if d.class_name == "person"])) if tracked else 0
            sigs = pipeline._extract_canonical_signals(tracked, pose_res, p_cnt)
            out = pipeline.temporal_analyzer.update(
                student_id="CAND-VAL",
                session_id="VAL_VID_01",
                track_id=1,
                signals=sigs,
                timestamp=vid_ts,
            )
            predicted_rel.extend(out.get("closed_episodes", []))
        predicted_rel.extend(pipeline.temporal_analyzer.flush(student_id="CAND-VAL", session_id="VAL_VID_01"))
    finally:
        cap.release()

    report = evaluate_event_timeline(predicted_rel, gt_events, iou_threshold=iou_threshold)
    # Also compute object-material-only subset so close-up over-desk clips without a face are scored fairly on object events
    obj_types = {"PHONE_DETECTED", "UNAUTHORIZED_NOTES", "SMART_WATCH"}
    obj_preds = [e for e in predicted_rel if e.get("event_type") in obj_types]
    obj_gts = [e for e in gt_events if e.get("event_type") in obj_types]
    report["object_events_only"] = evaluate_event_timeline(obj_preds, obj_gts, iou_threshold=iou_threshold)
    report["predicted_events"] = [
        {"event_type": e["event_type"], "start_ts": round(e["start_ts"], 2), "end_ts": round(e["end_ts"], 2), "duration": e["duration"]}
        for e in predicted_rel
    ]
    report["video_path"] = video_path
    report["frames_processed"] = frame_idx
    report["fps"] = round(fps, 2)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate Track 3 behavioural event timeline against labelled video clips.")
    parser.add_argument("--video", required=True, help="Path to annotated exam-style video file.")
    parser.add_argument("--annotations", required=True, help="Path to JSON file with ground-truth event intervals.")
    parser.add_argument("--config", default="config.yaml", help="Config YAML path.")
    parser.add_argument("--iou", type=float, default=0.25, help="Temporal IoU threshold for event matching.")
    args = parser.parse_args()

    res = run_video_clip_validation(args.video, args.annotations, args.config, iou_threshold=args.iou)
    print(json.dumps(res, indent=2))
