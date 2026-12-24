"""
Track 0: Archive Phase I Baseline Bundle & Record Reproducible EviGuardPipeline Metrics.
Runs BEFORE Phase II code edits so exact Phase I end-to-end FPS, latency, and FP examples are preserved.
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

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from backend.pipeline import EviGuardPipeline  # noqa: E402
from backend.db.models import DatabaseManager  # noqa: E402


def main():
    backup_dir = os.path.join(ROOT, "backups", "phase1_baseline")
    os.makedirs(backup_dir, exist_ok=True)

    # 1. Copy exact baseline configs, manifests, weights, and paper benchmark artifacts
    files_to_copy = [
        "config.yaml",
        "requirements.txt",
        os.path.join("dataset", "data.yaml"),
        os.path.join("dataset", "split_manifest.json"),
        os.path.join("scripts", "heldout_eval_results.json"),
        os.path.join("scripts", "benchmark_results.json"),
        "best.pt",
        "yolov8n.pt",
    ]
    copied = []
    for rel in files_to_copy:
        src = os.path.join(ROOT, rel)
        if os.path.exists(src):
            dst = os.path.join(backup_dir, os.path.basename(rel))
            shutil.copy2(src, dst)
            copied.append(rel)

    # 2. Save pip freeze
    freeze_path = os.path.join(backup_dir, "requirements_freeze.txt")
    freeze_out = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    with open(freeze_path, "w", encoding="utf-8") as f:
        f.write(freeze_out)

    # 3. Record git & hardware provenance
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    git_branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True).strip()
    vm = psutil.virtual_memory()

    # 4. Run end-to-end EviGuardPipeline on dataset/test in isolated temp DB/evidence dir
    test_imgs = sorted(glob.glob(os.path.join(ROOT, "dataset", "test", "images", "*.*")))
    neg_imgs = [p for p in test_imgs if os.path.basename(p).startswith("bg_neg_")]

    tmp_dir = tempfile.mkdtemp(prefix="eviguard_t0_")
    try:
        pipeline = EviGuardPipeline(os.path.join(ROOT, "config.yaml"))
        pipeline.db = DatabaseManager(f"sqlite:///{os.path.join(tmp_dir, 'baseline.db')}")
        pipeline.evidence_dir = os.path.join(tmp_dir, "clips")
        os.makedirs(pipeline.evidence_dir, exist_ok=True)
        pipeline._log_forensic_entry = lambda *args, **kwargs: None

        # Warmup
        if test_imgs:
            w_img = cv2.imread(test_imgs[0])
            pipeline.process_frame(w_img, session_id="T0_WARMUP", candidate_name="Baseline")

        # Measure 3 full passes across dataset/test (43 x 3 = 129 frames)
        run_fps = []
        run_lat_ms = []
        for r in range(3):
            pipeline.robust_engine.reset_tracks()
            t0 = time.perf_counter()
            for p in test_imgs:
                img = cv2.imread(p)
                if img is None:
                    continue
                pipeline.process_frame(img, session_id=f"T0_RUN_{r}", candidate_name="Baseline")
            dt = time.perf_counter() - t0
            run_fps.append(len(test_imgs) / dt)
            run_lat_ms.append((dt / len(test_imgs)) * 1000.0)

        # Inspect negative frames for any raw detector / pipeline false-positive examples
        pipeline.robust_engine.reset_tracks()
        fp_examples = []
        for p in neg_imgs:
            img = cv2.imread(p)
            if img is None:
                continue
            # Single-frame raw detector check + pipeline check
            raw_dets = pipeline.detector.detect(img)
            out = pipeline.process_frame(img, session_id="T0_NEG", candidate_name="Baseline")
            prohibited_raw = [
                {"class_name": d.class_name, "conf": round(float(d.confidence), 3), "box": [round(float(x), 1) for x in d.box]}
                for d in raw_dets
                if d.class_name.lower() != "person"
            ]
            if prohibited_raw or out.risk.active_violations or out.risk.smoothed_score > 0:
                fp_examples.append({
                    "image": os.path.basename(p),
                    "raw_non_person_dets": prohibited_raw,
                    "pipeline_score": out.risk.smoothed_score,
                    "pipeline_violations": out.risk.active_violations,
                })
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    with open(os.path.join(ROOT, "scripts", "heldout_eval_results.json"), "r", encoding="utf-8") as f:
        heldout = json.load(f)

    baseline_summary = {
        "phase": "Phase I Baseline (Track 0 Freeze)",
        "git_tag": "phase1-baseline",
        "git_commit": git_commit,
        "git_branch_when_recorded": git_branch,
        "detector_architecture": "YOLOv8n (yolov8n.pt COCO + best.pt 30-epoch custom weights, dual-detector pipeline)",
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "cpu_logical_cores": os.cpu_count(),
            "ram_total_gb": round(vm.total / (1024 ** 3), 2),
        },
        "copied_files": copied,
        "dataset_test_count": len(test_imgs),
        "dataset_test_negative_count": len(neg_imgs),
        "heldout_detection_metrics_test": heldout.get("test", {}),
        "pipeline_end_to_end_benchmark": {
            "runs": 3,
            "frames_per_run": len(test_imgs),
            "fps_mean": round(float(np.mean(run_fps)), 2),
            "fps_sd": round(float(np.std(run_fps, ddof=1)), 2),
            "latency_ms_mean": round(float(np.mean(run_lat_ms)), 2),
            "latency_ms_sd": round(float(np.std(run_lat_ms, ddof=1)), 2),
            "run_fps": [round(x, 2) for x in run_fps],
            "run_latency_ms": [round(x, 2) for x in run_lat_ms],
        },
        "negative_frame_fp_check": {
            "total_negative_frames": len(neg_imgs),
            "fp_example_count": len(fp_examples),
            "fp_examples": fp_examples[:10],
        },
    }

    out_json = os.path.join(backup_dir, "pipeline_baseline.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(baseline_summary, f, indent=2)

    print(json.dumps(baseline_summary, indent=2))


if __name__ == "__main__":
    main()
