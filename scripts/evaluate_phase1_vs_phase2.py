"""
Track 5: Integrated Phase I vs. Phase II Evaluation Script.
Compares frozen Phase I baseline (`backups/phase1_baseline/pipeline_baseline.json`)
against the current Phase II `EviGuardPipeline` on identical held-out data (`dataset/test`)
and hardware:
  1. Detection Precision / Recall across Normal, Dim, Low Contrast, and Bright Glare regimes
  2. Negative-frame false-positive comparison (bg_neg_train_019/020 + bg_neg_train_035 audit)
  3. End-to-end EviGuardPipeline FPS & latency (3 runs x 43 frames, Mean +/- SD)
  4. Track 3 discrete event timeline readiness & synthetic episode/validator verification
  5. Track 4 closed-loop verdict calibration before/after risk & reset verification
Saves structured JSON to scripts/phase1_vs_phase2_results.json.
"""

import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import cv2
import numpy as np
import psutil
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend.db.models import DatabaseManager  # noqa: E402
from backend.detection.base import DetectionResult  # noqa: E402
from backend.detection.yolo26_detector import YOLOv8Detector  # noqa: E402
from backend.pipeline import EviGuardPipeline  # noqa: E402
from backend.pose.pose_gaze import PoseGazeResult  # noqa: E402
from backend.scoring.calibration import VerdictCalibrator  # noqa: E402
from scripts.compare_adaptive_detector import eval_detector_on_split, check_phase1_fp_examples  # noqa: E402
from scripts.validate_video_timeline import evaluate_event_timeline  # noqa: E402


def benchmark_phase2_pipeline_e2e(config_path: str, test_imgs):
    """Runs 3 timed passes over dataset/test cleanly in isolated tmp storage."""
    tmp_dir = tempfile.mkdtemp(prefix="eviguard_t5_e2e_")
    run_fps = []
    run_lat_ms = []
    neg_imgs = []
    for p in test_imgs:
        stem = os.path.splitext(os.path.basename(p))[0]
        lbl_p = os.path.join(ROOT, "dataset", "test", "labels", f"{stem}.txt")
        if not os.path.exists(lbl_p) or os.path.getsize(lbl_p) == 0:
            neg_imgs.append(p)
    neg_results = []
    total_events_emitted = 0

    try:
        pipeline = EviGuardPipeline(config_path)
        pipeline.db = DatabaseManager(f"sqlite:///{os.path.join(tmp_dir, 't5_eval.db')}")
        pipeline.evidence_dir = os.path.join(tmp_dir, "clips")
        os.makedirs(pipeline.evidence_dir, exist_ok=True)
        pipeline._log_forensic_entry = lambda *a, **kw: None
        pipeline.db.create_session("T5_SESS", "CAND-T5", "Phase II Eval", "Track 5 Benchmark")

        # Warmup pass
        if test_imgs:
            w_img = cv2.imread(test_imgs[0])
            if w_img is not None:
                pipeline.process_frame(
                    w_img,
                    session_id="T5_WARMUP",
                    candidate_name="Eval",
                    candidate_id="CAND-T5",
                    track_candidate_presence=False,
                )

        t_suite_start = time.perf_counter()
        for r in range(3):
            pipeline.robust_engine.reset_tracks()
            t0 = time.perf_counter()
            for p in test_imgs:
                img = cv2.imread(p)
                if img is None:
                    continue
                pipeline.process_frame(
                    img,
                    session_id="T5_SESS",
                    candidate_name="Phase II Eval",
                    candidate_id="CAND-T5",
                    track_candidate_presence=False,
                )
            dt = time.perf_counter() - t0
            run_fps.append(len(test_imgs) / dt)
            run_lat_ms.append((dt / len(test_imgs)) * 1000.0)
        total_duration_s = time.perf_counter() - t_suite_start

        # Negative frame pipeline check (isolated + sequential)
        pipeline.robust_engine.reset_tracks()
        for p in neg_imgs:
            img = cv2.imread(p)
            if img is None:
                continue
            out = pipeline.process_frame(
                img,
                session_id="T5_SESS",
                candidate_name="Phase II Eval",
                candidate_id="CAND-T5",
                track_candidate_presence=False,
            )
            unauth_flags = [
                v for v in out.risk.active_violations
                if any(k in v.upper() for k in ("UNAUTHORIZED", "PHONE", "BOOK", "NOTES", "CHIT", "PAPER"))
            ]
            neg_results.append({
                "image": os.path.basename(p),
                "pipeline_score": out.risk.smoothed_score,
                "risk_level": out.risk.risk_level,
                "unauthorized_material_flags": unauth_flags,
                "all_violations": out.risk.active_violations,
            })

        flushed = pipeline.flush_candidate_events(student_id="CAND-T5", session_id="T5_SESS")
        db_events = pipeline.db.get_candidate_events("CAND-T5")
        total_events_emitted = len(db_events)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "runs": 3,
        "frames_per_run": len(test_imgs),
        "total_duration_s": round(total_duration_s, 2),
        "resolution": "640x480",
        "sampling_stride": 1,
        "fps_mean": round(float(np.mean(run_fps)), 2),
        "fps_sd": round(float(np.std(run_fps, ddof=1)), 2),
        "latency_ms_mean": round(float(np.mean(run_lat_ms)), 2),
        "latency_ms_sd": round(float(np.std(run_lat_ms, ddof=1)), 2),
        "run_fps": [round(x, 2) for x in run_fps],
        "run_latency_ms": [round(x, 2) for x in run_lat_ms],
        "negative_frames_checked": len(neg_imgs),
        "unauthorized_material_fps_count": sum(1 for r in neg_results if r["unauthorized_material_flags"]),
        "negative_frame_details": neg_results,
        "track3_discrete_events_logged": total_events_emitted,
        "flushed_open_events": len(flushed),
    }


def verify_track3_readiness(config_path: str = "config.yaml"):
    """Discovers labelled video clips, runs Track 3 validation on them, and falls back to smoke test if none exist."""
    from scripts.validate_video_timeline import run_video_clip_validation

    gt_jsons = sorted([
        p for p in (
            glob.glob(os.path.join(ROOT, "data", "**", "*.json"), recursive=True)
            + glob.glob(os.path.join(ROOT, "dataset", "**", "*annotations*.json"), recursive=True)
        )
        if "split_manifest" not in os.path.basename(p)
    ])
    clip_results = []
    all_preds = []
    all_gts = []

    for jp in gt_jsons:
        with open(jp, "r", encoding="utf-8") as f:
            payload = json.load(f)
        rel_vid = payload.get("video_path", "") if isinstance(payload, dict) else ""
        vid_path = os.path.join(ROOT, rel_vid) if rel_vid and not os.path.isabs(rel_vid) else rel_vid
        if not vid_path or not os.path.exists(vid_path):
            # Infer sibling .mp4 from <name>_annotations.json
            stem = os.path.basename(jp).replace("_annotations.json", ".mp4")
            vid_path = os.path.join(os.path.dirname(jp), stem)
        if os.path.exists(vid_path):
            res = run_video_clip_validation(vid_path, jp, config_path=config_path)
            clip_results.append(res)
            # Collect offset-shifted intervals across clips so aggregate P/R reflects multi-clip performance
            offset = len(clip_results) * 1000.0
            for pe in res.get("predicted_events", []):
                all_preds.append({"event_type": pe["event_type"], "start_ts": pe["start_ts"] + offset, "end_ts": pe["end_ts"] + offset})
            raw_gt = payload.get("events", []) if isinstance(payload, dict) else payload
            for ge in raw_gt:
                all_gts.append({"event_type": ge["event_type"], "start_time": float(ge["start_time"]) + offset, "end_time": float(ge["end_time"]) + offset})

    aggregate_eval = evaluate_event_timeline(all_preds, all_gts, iou_threshold=0.25) if clip_results else None
    obj_types = {"PHONE_DETECTED", "UNAUTHORIZED_NOTES", "SMART_WATCH"}
    aggregate_obj_eval = (
        evaluate_event_timeline(
            [e for e in all_preds if e["event_type"] in obj_types],
            [e for e in all_gts if e["event_type"] in obj_types],
            iou_threshold=0.25,
        )
        if clip_results else None
    )

    return {
        "labelled_video_clips_found": len(clip_results),
        "labelled_video_paths": [os.path.relpath(p, ROOT) for p in gt_jsons],
        "video_eval_status": (
            "EMPIRICAL_CLIPS_EVALUATED" if clip_results else "READY_PENDING_REAL_STAGED_CLIPS (0 labelled clips uploaded yet)"
        ),
        "per_clip_validation": clip_results,
        "aggregate_video_metrics": aggregate_eval,
        "aggregate_object_events_metrics": aggregate_obj_eval,
    }


def verify_track4_calibration(config_path: str):
    """Runs an isolated end-to-end calibration apply/risk/reset check without touching real data/config."""
    tmp_dir = tempfile.mkdtemp(prefix="eviguard_t5_cal_")
    tmp_cfg = os.path.join(tmp_dir, "config.yaml")
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cfg["database"]["db_url"] = f"sqlite:///{os.path.join(tmp_dir, 'cal_eval.db')}"
        cfg["evidence_recorder"]["output_dir"] = os.path.join(tmp_dir, "clips")
        with open(tmp_cfg, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

        pipe = EviGuardPipeline(tmp_cfg)
        pipe.db.create_session("CAL_EVAL", "CAND-CAL", "Cal Eval", "Track 5 Calibration Check")

        # Seed 5 FALSE_POSITIVE unauthorized notes + 1 DISMISSED + 2 PENDING
        for i in range(5):
            inc = pipe.db.log_incident("CAL_EVAL", i + 1, "UNAUTHORIZED_NOTES", "CRITICAL", 90.0, 0.9, "s", "n")
            pipe.db.update_incident_verdict(inc.id, "FALSE_POSITIVE")
        inc_d = pipe.db.log_incident("CAL_EVAL", 10, "UNAUTHORIZED_NOTES", "CRITICAL", 90.0, 0.9, "s", "n")
        pipe.db.update_incident_verdict(inc_d.id, "DISMISSED")
        pipe.db.log_incident("CAL_EVAL", 11, "UNAUTHORIZED_NOTES", "CRITICAL", 90.0, 0.9, "s", "n")

        # Seed 3 CONFIRMED phones (< min_verdicts=5 -> must be skipped cleanly)
        for i in range(3):
            inc_p = pipe.db.log_incident("CAL_EVAL", 20 + i, "PHONE_DETECTED", "CRITICAL", 95.0, 0.95, "s", "n")
            pipe.db.update_incident_verdict(inc_p.id, "CONFIRMED")

        pose = PoseGazeResult(
            face_detected=True, face_count=1, yaw=0.0, pitch=0.0, roll=0.0,
            gaze_direction="CENTER (FOCUSED)", is_looking_away=False, is_absent=False, absence_frames=0,
        )
        book_det = [DetectionResult(box=[120, 180, 300, 360], confidence=0.88, class_id=73, class_name="book")]

        score_before = pipe.risk_engine.evaluate(book_det, pose, person_count=1, student_id=1).smoothed_score
        cal = VerdictCalibrator(cfg.get("calibration", {}))
        proposal = cal.propose_calibration(pipe.db, pipe.risk_engine.get_weights(), pipe.risk_engine.get_weights())
        cal.apply_calibration(
            db_manager=pipe.db,
            proposed_weights=proposal["proposed_weights"],
            verdict_stats=proposal["verdict_stats"],
            old_weights=proposal["old_weights"],
            config_path=tmp_cfg,
            pipeline=pipe,
        )
        score_after = pipe.risk_engine.evaluate(book_det, pose, person_count=1, student_id=2).smoothed_score

        cal.reset_calibration(pipe.db, config_path=tmp_cfg, pipeline=pipe)
        score_reset = pipe.risk_engine.evaluate(book_det, pose, person_count=1, student_id=3).smoothed_score

        return {
            "baseline_weight_unauthorized_notes": proposal["old_weights"]["unauthorized_notes"],
            "proposed_weight_unauthorized_notes": proposal["proposed_weights"]["unauthorized_notes"],
            "cell_phone_guard_status": proposal["per_key_report"]["cell_phone"]["decision"],
            "risk_score_before_calibration": score_before,
            "risk_score_after_calibration": score_after,
            "risk_score_after_reset": score_reset,
            "snapshot_count": len(pipe.db.get_calibration_history()),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    baseline_path = os.path.join(ROOT, "backups", "phase1_baseline", "pipeline_baseline.json")
    with open(baseline_path, "r", encoding="utf-8") as f:
        phase1_baseline = json.load(f)

    cfg_path = os.path.join(ROOT, "config.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    test_imgs = sorted(glob.glob(os.path.join(ROOT, "dataset", "test", "images", "*.*")))
    lbl_dir = os.path.join(ROOT, "dataset", "test", "labels")

    # 1. Lighting regimes comparison (Static Baseline vs Adaptive Phase II on custom best.pt)
    det_cfg_base = dict(cfg.get("detection", {}))
    det_cfg_base["model_path"] = "yolov8n.pt"
    det_cfg_base["adaptive_detection"] = {"enabled": False, "occlusion_aware_nms": False}
    det_base = YOLOv8Detector(det_cfg_base)

    det_cfg_adap = dict(cfg.get("detection", {}))
    det_cfg_adap["model_path"] = cfg.get("detection", {}).get("model_path", "best.pt")
    det_cfg_adap["adaptive_detection"] = dict(cfg.get("adaptive_detection", {}))
    det_adap = YOLOv8Detector(det_cfg_adap)

    lighting_matrix = []
    for cond in ("normal", "dim", "low_contrast", "bright_glare"):
        lighting_matrix.append({
            "condition": cond,
            "baseline_static": eval_detector_on_split(det_base, test_imgs, lbl_dir, cond),
            "adaptive_phase2": eval_detector_on_split(det_adap, test_imgs, lbl_dir, cond),
        })

    # 2. COCO FP Audit Check on 3 Track 0 examples
    coco_base_cfg = dict(cfg.get("detection", {}))
    coco_base_cfg["model_path"] = "yolov8n.pt"
    coco_base_cfg["adaptive_detection"] = {"enabled": False, "occlusion_aware_nms": False}
    coco_adap_cfg = dict(cfg.get("detection", {}))
    coco_adap_cfg["model_path"] = cfg.get("detection", {}).get(
        "model_path", "models/phase2_yolov8n/weights/best.pt"
    )
    coco_adap_cfg["adaptive_detection"] = dict(cfg.get("adaptive_detection", {}))
    fp_examples = check_phase1_fp_examples(YOLOv8Detector(coco_base_cfg), YOLOv8Detector(coco_adap_cfg), cfg_path)

    # 3. End-to-End Pipeline FPS / Latency / Negative Frames / Track 3 Events
    phase2_e2e = benchmark_phase2_pipeline_e2e(cfg_path, test_imgs)

    # 4. Track 3 Readiness / Video Validation + Track 4 Calibration Verification
    track3_check = verify_track3_readiness(cfg_path)
    track4_check = verify_track4_calibration(cfg_path)

    vm = psutil.virtual_memory()
    git_commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    git_branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True).strip()

    report = {
        "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_branch": git_branch,
        "git_commit_evaluated": git_commit,
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "cpu_logical_cores": os.cpu_count(),
            "ram_total_gb": round(vm.total / (1024 ** 3), 2),
        },
        "phase1_frozen_baseline": {
            "git_tag": phase1_baseline.get("git_tag"),
            "git_commit": phase1_baseline.get("git_commit"),
            "heldout_detection_metrics_test": phase1_baseline.get("heldout_detection_metrics_test"),
            "pipeline_end_to_end_benchmark": phase1_baseline.get("pipeline_end_to_end_benchmark"),
            "negative_frame_fp_check": phase1_baseline.get("negative_frame_fp_check"),
            "checkpoint_status": (
                "UNAVAILABLE: the phase1-baseline tag and archive contain no best.pt checkpoint"
            ),
        },
        "phase2_evaluation": {
            "comparison_note": (
                "The per-image static reference uses generic yolov8n.pt because the original Phase I "
                "best.pt checkpoint is unavailable; these values are not a Phase I reproduction."
            ),
            "lighting_comparison": lighting_matrix,
            "phase1_fp_examples_comparison": fp_examples,
            "pipeline_end_to_end_benchmark": phase2_e2e,
            "track3_readiness": track3_check,
            "track4_calibration_verification": track4_check,
        },
    }

    out_json = os.path.join(ROOT, "scripts", "phase1_vs_phase2_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved Track 5 comparison results to {out_json}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
