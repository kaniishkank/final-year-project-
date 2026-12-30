"""Reproducible YOLOv8n evaluation on the fixed v2 held-out test split."""

import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time

import cv2
import numpy as np
import psutil
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.detection.yolo26_detector import YOLOv8Detector
from scripts.compare_adaptive_detector import (
    CLASS_MAP_CUSTOM_TO_EVAL,
    apply_lighting_transform,
    box_iou,
    load_gt_boxes,
)

MANIFEST_PATH = ROOT / "dataset" / "split_manifest_v2.json"
DATA_YAML = ROOT / "dataset" / "data.yaml"
PHASE2_WEIGHTS = ROOT / "models" / "phase2_yolov8n" / "weights" / "best.pt"
REFERENCE_WEIGHTS = ROOT / "yolov8n.pt"
CONDITIONS = ("normal", "dim", "low_contrast", "bright_glare", "synthetic_occlusion_25pct")
EVAL_IMAGE_SIZE = 416


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _apply_condition(image: np.ndarray, label_path: Path, condition: str) -> np.ndarray:
    if condition != "synthetic_occlusion_25pct":
        return apply_lighting_transform(image, condition)

    output = image.copy()
    height, width = output.shape[:2]
    if label_path.is_file():
        with label_path.open("r", encoding="utf-8") as labels:
            for line in labels:
                parts = line.split()
                if len(parts) != 5:
                    continue
                _, x_center, y_center, box_width, box_height = map(float, parts)
                x1 = int((x_center - box_width / 2) * width)
                x2 = int((x_center + box_width / 2) * width)
                y1 = int((y_center - box_height / 2) * height)
                y2 = int((y_center + box_height / 2) * height)
                patch_width = max(1, int((x2 - x1) * 0.25))
                patch_x1 = max(0, min(width - 1, x1 + ((x2 - x1 - patch_width) // 2)))
                patch_x2 = min(width, patch_x1 + patch_width)
                cv2.rectangle(output, (patch_x1, max(0, y1)), (patch_x2, min(height - 1, y2)), (0, 0, 0), -1)
    return output


def _evaluate_detector(detector: YOLOv8Detector, files, condition: str) -> dict:
    tp = fp = fn = 0
    for image_path in files:
        label_path = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read held-out image: {image_path}")
        transformed = _apply_condition(image, label_path, condition)
        height, width = transformed.shape[:2]
        ground_truth = load_gt_boxes(str(label_path), width, height)
        predictions = [
            (CLASS_MAP_CUSTOM_TO_EVAL[d.class_name], d.box)
            for d in detector.detect(transformed)
            if d.class_name in CLASS_MAP_CUSTOM_TO_EVAL
        ]
        matched = set()
        for predicted_class, predicted_box in predictions:
            candidates = [
                (idx, box_iou(predicted_box, truth_box))
                for idx, (truth_class, truth_box) in enumerate(ground_truth)
                if truth_class == predicted_class and idx not in matched
            ]
            best = max(candidates, key=lambda item: item[1], default=(-1, 0.0))
            if best[1] >= 0.45:
                matched.add(best[0])
                tp += 1
            else:
                fp += 1
        fn += len(ground_truth) - len(matched)

    return {
        "images": len(files),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision_iou_0_45": round(tp / (tp + fp), 4) if tp + fp else 1.0,
        "recall_iou_0_45": round(tp / (tp + fn), 4) if tp + fn else 1.0,
    }


def _materialize_condition(files, condition: str, temp_root: Path) -> Path:
    image_dir = temp_root / condition / "images"
    label_dir = temp_root / condition / "labels"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    for image_path in files:
        label_path = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read held-out image: {image_path}")
        converted = _apply_condition(image, label_path, condition)
        if not cv2.imwrite(str(image_dir / image_path.name), converted):
            raise OSError(f"Could not write evaluation image: {image_dir / image_path.name}")
        if label_path.is_file():
            shutil.copy2(label_path, label_dir / label_path.name)
        else:
            (label_dir / f"{image_path.stem}.txt").write_text("", encoding="utf-8")

    with DATA_YAML.open("r", encoding="utf-8") as source:
        dataset_cfg = yaml.safe_load(source)
    temporary_cfg = {
        "path": str((temp_root / condition).resolve()),
        "train": "images",
        "val": "images",
        "test": "images",
        "nc": dataset_cfg["nc"],
        "names": dataset_cfg["names"],
    }
    config_path = temp_root / condition / "data.yaml"
    with config_path.open("w", encoding="utf-8") as output:
        yaml.safe_dump(temporary_cfg, output, sort_keys=False)
    return config_path


def _map_metrics(model: YOLO, data_yaml: Path) -> dict:
    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=EVAL_IMAGE_SIZE,
        batch=16,
        device="cpu",
        workers=0,
        plots=False,
        save_json=False,
        verbose=False,
    )
    return {
        "precision": round(float(metrics.box.mp), 6),
        "recall": round(float(metrics.box.mr), 6),
        "map50": round(float(metrics.box.map50), 6),
        "map50_95": round(float(metrics.box.map), 6),
    }


def _benchmark_inference(model: YOLO, files) -> dict:
    first = cv2.imread(str(files[0]))
    if first is None:
        raise ValueError(f"Could not read benchmark image: {files[0]}")
    model.predict(first, imgsz=EVAL_IMAGE_SIZE, device="cpu", verbose=False)
    run_fps = []
    run_latency = []
    for _ in range(3):
        started = time.perf_counter()
        for image_path in files:
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not read benchmark image: {image_path}")
            model.predict(image, imgsz=EVAL_IMAGE_SIZE, device="cpu", verbose=False)
        elapsed = time.perf_counter() - started
        run_fps.append(len(files) / elapsed)
        run_latency.append(elapsed * 1000 / len(files))
    return {
        "runs": 3,
        "images_per_run": len(files),
        "resolution": "640x480 source images",
        "imgsz": EVAL_IMAGE_SIZE,
        "device": "CPU",
        "fps_mean": round(float(np.mean(run_fps)), 4),
        "fps_sd": round(float(np.std(run_fps, ddof=1)), 4),
        "latency_ms_mean": round(float(np.mean(run_latency)), 4),
        "latency_ms_sd": round(float(np.std(run_latency, ddof=1)), 4),
    }


def main():
    if not PHASE2_WEIGHTS.is_file():
        raise FileNotFoundError(f"Required trained Phase II checkpoint is missing: {PHASE2_WEIGHTS}")
    with MANIFEST_PATH.open("r", encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    test_files = [
        ROOT / "dataset" / "test" / "images" / filename
        for filename in manifest["splits"]["test"]["files"]
    ]
    missing = [str(path) for path in test_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Manifest test images are missing: {missing[:5]}")
    if len(test_files) != 45:
        raise ValueError(f"Expected the fixed 45-image v2 test split; found {len(test_files)}.")

    runtime_cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    phase2_cfg = dict(runtime_cfg["detection"])
    phase2_cfg["model_path"] = str(PHASE2_WEIGHTS)
    phase2_cfg["imgsz"] = EVAL_IMAGE_SIZE
    phase2_cfg["adaptive_detection"] = dict(runtime_cfg.get("adaptive_detection", {}))
    phase2_detector = YOLOv8Detector(phase2_cfg)
    static_cfg = dict(phase2_cfg)
    static_cfg["adaptive_detection"] = {"enabled": False, "occlusion_aware_nms": False}
    static_detector = YOLOv8Detector(static_cfg)
    reference_cfg = dict(phase2_cfg)
    reference_cfg["model_path"] = str(REFERENCE_WEIGHTS)
    reference_cfg["adaptive_detection"] = {"enabled": False, "occlusion_aware_nms": False}
    reference_detector = YOLOv8Detector(reference_cfg)
    phase2_model = YOLO(str(PHASE2_WEIGHTS))

    metrics_by_condition = {}
    with tempfile.TemporaryDirectory(prefix="eviguard_phase2_eval_") as temporary:
        temp_root = Path(temporary)
        for condition in CONDITIONS:
            print(f"Evaluating Phase II YOLOv8n: {condition}")
            transformed_yaml = _materialize_condition(test_files, condition, temp_root)
            metrics_by_condition[condition] = {
                "yolo_validation_metrics": _map_metrics(phase2_model, transformed_yaml),
                "phase2_static_confusion": _evaluate_detector(static_detector, test_files, condition),
                "phase2_adaptive_confusion": _evaluate_detector(phase2_detector, test_files, condition),
            }

    reference_normal = _evaluate_detector(reference_detector, test_files, "normal")
    phase2_normal = metrics_by_condition["normal"]["phase2_adaptive_confusion"]
    fp_reduction = None
    if reference_normal["fp"] > 0:
        fp_reduction = round(100.0 * (reference_normal["fp"] - phase2_normal["fp"]) / reference_normal["fp"], 2)

    report = {
        "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_version": manifest["dataset_version"],
        "dataset_digest": manifest["dataset_digest"],
        "test_images": len(test_files),
        "classes": manifest["classes"],
        "phase1_checkpoint_status": (
            "UNAVAILABLE: no Phase I best.pt is present in the phase1-baseline tag or backup directory"
        ),
        "reference_comparison_note": "Generic COCO-pretrained yolov8n.pt is a reference only, not a Phase I baseline.",
        "phase2_checkpoint": str(PHASE2_WEIGHTS.relative_to(ROOT)),
        "phase2_checkpoint_sha256": _sha256(PHASE2_WEIGHTS),
        "phase2_metrics_by_condition": metrics_by_condition,
        "generic_yolov8n_reference_normal_confusion": reference_normal,
        "phase2_vs_generic_reference_fp_change_percent": fp_reduction,
        "phase2_cpu_inference_benchmark": _benchmark_inference(phase2_model, test_files),
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        },
        "condition_definitions": {
            "dim": "synthetic pixel intensity scaling by 0.42",
            "low_contrast": "synthetic contrast scaling by 0.35 around intensity 115",
            "bright_glare": "synthetic intensity scaling by 0.85 plus offset 85",
            "synthetic_occlusion_25pct": (
                "black rectangle covering 25% of each annotated object's bounding-box area; "
                "labels retained, so this is a controlled partial-occlusion stress test"
            ),
        },
    }
    output = ROOT / "scripts" / "phase2_detector_evaluation.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved detector evaluation to {output}")


if __name__ == "__main__":
    main()
