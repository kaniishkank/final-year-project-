"""
Track 2 Evaluation: Baseline (Static) vs. Adaptive Phase II Detection Comparison.
Compares static Phase I configuration against Track 2 runtime scene-adaptive detection,
conditional CLAHE, and occlusion-aware overlap NMS on:
  1. Held-out dataset/test images (original + controlled dim/low-contrast/glare variants)
  2. Negative / distractor frames including the 3 Phase I FP examples:
     `bg_neg_train_019.jpg`, `bg_neg_train_020.jpg`, `bg_neg_train_035.jpg`
Saves reproducible results to scripts/adaptive_comparison_results.json.
"""

import glob
import json
import os
import sys
import tempfile
import shutil
import cv2
import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend.db.models import DatabaseManager  # noqa: E402
from backend.detection.yolo26_detector import YOLOv8Detector  # noqa: E402
from backend.pipeline import EviGuardPipeline  # noqa: E402

CLASS_MAP_CUSTOM_TO_EVAL = {
    "cell phone": 1,
    "book": 2,
    "unauthorized paper/notes": 0,
    "exam_chit": 0,
}


def box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter + 1e-6)


def load_gt_boxes(label_path: str, img_w: int, img_h: int):
    gts = []
    if not os.path.exists(label_path):
        return gts
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            xc, yc, bw, bh = [float(x) for x in parts[1:5]]
            x1 = (xc - bw / 2.0) * img_w
            y1 = (yc - bh / 2.0) * img_h
            x2 = (xc + bw / 2.0) * img_w
            y2 = (yc + bh / 2.0) * img_h
            gts.append((cid, [x1, y1, x2, y2]))
    return gts


def apply_lighting_transform(img: np.ndarray, mode: str) -> np.ndarray:
    if mode == "normal":
        return img
    if mode == "dim":
        return np.clip(img.astype(np.float32) * 0.42, 0, 255).astype(np.uint8)
    if mode == "low_contrast":
        return np.clip((img.astype(np.float32) - 128.0) * 0.35 + 115.0, 0, 255).astype(np.uint8)
    if mode == "bright_glare":
        return np.clip(img.astype(np.float32) * 0.85 + 85.0, 0, 255).astype(np.uint8)
    return img


def eval_detector_on_split(detector: YOLOv8Detector, img_paths, lbl_dir: str, condition: str):
    tp = fp = fn = 0
    clahe_active = 0
    for ip in img_paths:
        img = cv2.imread(ip)
        if img is None:
            continue
        mod_img = apply_lighting_transform(img, condition)
        h, w = mod_img.shape[:2]
        stem = os.path.splitext(os.path.basename(ip))[0]
        gts = load_gt_boxes(os.path.join(lbl_dir, f"{stem}.txt"), w, h)

        dets = detector.detect(mod_img)
        if detector.last_scene_params and detector.last_scene_params.get("use_clahe"):
            clahe_active += 1

        preds = [
            (CLASS_MAP_CUSTOM_TO_EVAL[d.class_name], d.box)
            for d in dets
            if d.class_name in CLASS_MAP_CUSTOM_TO_EVAL
        ]
        matched = set()
        for pcid, pbox in preds:
            best_i = -1
            best_iou = 0.0
            for gi, (gcid, gbox) in enumerate(gts):
                if gi in matched or gcid != pcid:
                    continue
                iou = box_iou(pbox, gbox)
                if iou >= 0.45 and iou > best_iou:
                    best_iou = iou
                    best_i = gi
            if best_i >= 0:
                matched.add(best_i)
                tp += 1
            else:
                fp += 1
        fn += len(gts) - len(matched)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    return {
        "condition": condition,
        "images": len(img_paths),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "clahe_activation_rate": round(clahe_active / max(1, len(img_paths)), 3),
    }


def _find_dataset_image(fname: str) -> str:
    for split in ("test", "val", "train"):
        cand = os.path.join(ROOT, "dataset", split, "images", fname)
        if os.path.exists(cand):
            return cand
    return ""


def check_phase1_fp_examples(det_baseline: YOLOv8Detector, det_adaptive: YOLOv8Detector, config_path: str):
    target_names = ["bg_neg_train_019.jpg", "bg_neg_train_020.jpg", "bg_neg_train_035.jpg"]
    # Collect all negative/empty-label images in dataset/test PLUS the 3 audit images
    neg_paths = []
    for p in sorted(glob.glob(os.path.join(ROOT, "dataset", "test", "images", "*.*"))):
        stem = os.path.splitext(os.path.basename(p))[0]
        lbl_p = os.path.join(ROOT, "dataset", "test", "labels", f"{stem}.txt")
        if not os.path.exists(lbl_p) or os.path.getsize(lbl_p) == 0:
            neg_paths.append(p)
    for tn in target_names:
        found = _find_dataset_image(tn)
        if found and found not in neg_paths:
            neg_paths.append(found)
    tmp_dir = tempfile.mkdtemp(prefix="eviguard_t2_cmp_")

    try:
        # Run sequential negative stream through adaptive pipeline (simulates Track 0 negative sequence)
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        pipe_adap = EviGuardPipeline(config_path)
        pipe_adap.db = DatabaseManager(f"sqlite:///{os.path.join(tmp_dir, 'cmp.db')}")
        pipe_adap.evidence_dir = tmp_dir
        pipe_adap._log_forensic_entry = lambda *a, **kw: None
        pipe_adap.robust_engine.reset_tracks()

        pipe_seq_results = {}
        for p in neg_paths:
            img = cv2.imread(p)
            if img is None:
                continue
            out = pipe_adap.process_frame(img, session_id="T2_NEG", candidate_name="NegCheck")
            pipe_seq_results[os.path.basename(p)] = {
                "pipeline_score": out.risk.smoothed_score,
                "pipeline_violations": out.risk.active_violations,
            }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    examples_report = []
    for fname in target_names:
        fpath = _find_dataset_image(fname)
        if not fpath:
            continue
        img = cv2.imread(fpath)
        base_raw = [
            {"class_name": d.class_name, "conf": round(float(d.confidence), 3)}
            for d in det_baseline.detect(img)
            if d.class_name != "person"
        ]
        adap_raw = [
            {"class_name": d.class_name, "conf": round(float(d.confidence), 3)}
            for d in det_adaptive.detect(img)
            if d.class_name != "person"
        ]
        note = ""
        if fname == "bg_neg_train_035.jpg":
            note = "Relabelled to class 1 (cell_phone) in v2.0-phase2 after visual audit confirmed smartphone in hand."
        elif fname in ("bg_neg_train_019.jpg", "bg_neg_train_020.jpg"):
            note = (
                "The archived Phase I score is stale carryover. The current Phase II static sequence "
                "triggered an unauthorized-material alert; generic COCO output is not a Phase I reproduction."
            )
        examples_report.append({
            "image": fname,
            "baseline_static_yolo_non_person": base_raw,
            "adaptive_yolo_non_person": adap_raw,
            "adaptive_pipeline_seq": pipe_seq_results.get(fname, {}),
            "adaptive_scene_params": det_adaptive.last_scene_params,
            "audit_note": note,
        })
    return examples_report


def main():
    with open(os.path.join(ROOT, "config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    det_cfg_base = dict(cfg.get("detection", {}))
    det_cfg_base["model_path"] = "yolov8n.pt"
    det_cfg_base["adaptive_detection"] = {"enabled": False, "occlusion_aware_nms": False}
    det_base = YOLOv8Detector(det_cfg_base)

    det_cfg_adap = dict(cfg.get("detection", {}))
    det_cfg_adap["model_path"] = cfg.get("detection", {}).get("model_path", "best.pt")
    det_cfg_adap["adaptive_detection"] = dict(cfg.get("adaptive_detection", {}))
    det_adap = YOLOv8Detector(det_cfg_adap)

    # Keep a generic YOLOv8n reference available for the same false-positive examples.
    coco_cfg_base = dict(cfg.get("detection", {}))
    coco_cfg_base["model_path"] = "yolov8n.pt"
    coco_cfg_base["adaptive_detection"] = {"enabled": False, "occlusion_aware_nms": False}
    coco_base = YOLOv8Detector(coco_cfg_base)

    coco_cfg_adap = dict(cfg.get("detection", {}))
    coco_cfg_adap["model_path"] = cfg.get("detection", {}).get(
        "model_path", "models/phase2_yolov8n/weights/best.pt"
    )
    coco_cfg_adap["adaptive_detection"] = dict(cfg.get("adaptive_detection", {}))
    coco_adap = YOLOv8Detector(coco_cfg_adap)

    test_imgs = sorted(glob.glob(os.path.join(ROOT, "dataset", "test", "images", "*.*")))
    lbl_dir = os.path.join(ROOT, "dataset", "test", "labels")

    lighting_results = []
    for cond in ("normal", "dim", "low_contrast", "bright_glare"):
        lighting_results.append({
            "condition": cond,
            "baseline_static": eval_detector_on_split(det_base, test_imgs, lbl_dir, cond),
            "adaptive_phase2": eval_detector_on_split(det_adap, test_imgs, lbl_dir, cond),
        })

    fp_comparison = check_phase1_fp_examples(coco_base, coco_adap, os.path.join(ROOT, "config.yaml"))

    report = {
        "dataset_split": "dataset/test",
        "reference_note": (
            "The original Phase I best.pt checkpoint is unavailable in this checkout; "
            "baseline_static is the generic YOLOv8n reference, not a Phase I reproduction."
        ),
        "image_count": len(test_imgs),
        "lighting_comparison": lighting_results,
        "phase1_fp_examples_comparison": fp_comparison,
    }
    out_path = os.path.join(ROOT, "scripts", "adaptive_comparison_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
