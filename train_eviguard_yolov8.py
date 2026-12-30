import csv
import json
import os
import shutil
from pathlib import Path
import torch
from ultralytics import YOLO
import yaml


ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_YAML = os.path.join(ROOT, "dataset", "data.yaml")
MANIFEST_PATH = os.path.join(ROOT, "dataset", "split_manifest_v2.json")
PHASE2_PROJECT = os.path.join(ROOT, "runs")
PHASE2_RUN_NAME = "phase2_yolov8n"
TRAINED_WEIGHTS = os.path.join(PHASE2_PROJECT, PHASE2_RUN_NAME, "weights", "best.pt")
LAST_WEIGHTS = os.path.join(PHASE2_PROJECT, PHASE2_RUN_NAME, "weights", "last.pt")
RUN_RESULTS = os.path.join(PHASE2_PROJECT, PHASE2_RUN_NAME, "results.csv")
PHASE2_WEIGHTS = os.path.join(ROOT, "models", "phase2_yolov8n", "weights", "best.pt")
EPOCHS = 40
IMAGE_SIZE = 416
BATCH_SIZE = 32
CACHE_IMAGES = False


def main():
    if not os.path.isfile(DATA_YAML):
        raise FileNotFoundError(f"Phase II dataset YAML is missing: {DATA_YAML}")
    if not os.path.isfile(MANIFEST_PATH):
        raise FileNotFoundError(f"Versioned Phase II dataset manifest is missing: {MANIFEST_PATH}")

    with open(MANIFEST_PATH, "r", encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    with open(DATA_YAML, "r", encoding="utf-8") as yaml_file:
        dataset_cfg = yaml.safe_load(yaml_file)
    if manifest.get("dataset_version") != "v2.0-phase2":
        raise ValueError(f"Unexpected dataset version: {manifest.get('dataset_version')}")
    if dataset_cfg.get("names") != manifest.get("classes"):
        raise ValueError("Dataset YAML classes do not match split_manifest_v2.json.")
    for split_name in ("train", "val", "test"):
        split_cfg = manifest["splits"][split_name]
        image_dir = Path(ROOT) / "dataset" / split_name / "images"
        actual_files = {path.name for path in image_dir.iterdir() if path.is_file()}
        expected_files = set(split_cfg["files"])
        if actual_files != expected_files:
            raise ValueError(
                f"Dataset split '{split_name}' differs from split_manifest_v2.json: "
                f"{len(actual_files)} present, {len(expected_files)} expected."
            )

    device = 0 if torch.cuda.is_available() else "cpu"
    completed_epochs = 0
    if os.path.isfile(LAST_WEIGHTS) and os.path.isfile(RUN_RESULTS):
        with open(RUN_RESULTS, "r", encoding="utf-8", newline="") as result_file:
            completed_epochs = sum(1 for _ in csv.DictReader(result_file))
    resume_training = 0 < completed_epochs < EPOCHS
    start_weights = LAST_WEIGHTS if resume_training else "yolov8n.pt"

    print(f"[EviGuard Engine] Training initialized on device: {device}")
    print(
        f"[EviGuard Engine] Weights: {start_weights}; epochs: {EPOCHS}; "
        f"image size: {IMAGE_SIZE}; batch: {BATCH_SIZE}; cache: {CACHE_IMAGES}; "
        f"resume: {resume_training}"
    )
    model = YOLO(start_weights)

    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        cache=CACHE_IMAGES,
        device=device,
        workers=8,
        optimizer="AdamW",
        lr0=0.001429,
        lrf=0.01,
        patience=100,
        seed=0,
        deterministic=True,
        augment=False,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
        close_mosaic=10,
        project=PHASE2_PROJECT,
        name=PHASE2_RUN_NAME,
        resume=resume_training,
        save=True,
        verbose=True,
        exist_ok=False,
    )

    if not os.path.isfile(TRAINED_WEIGHTS):
        raise FileNotFoundError(
            f"YOLOv8n training completed without producing a best checkpoint: {TRAINED_WEIGHTS}"
        )
    os.makedirs(os.path.dirname(PHASE2_WEIGHTS), exist_ok=True)
    shutil.copy2(TRAINED_WEIGHTS, PHASE2_WEIGHTS)
    trained_results = os.path.join(os.path.dirname(os.path.dirname(TRAINED_WEIGHTS)), "results.csv")
    if os.path.isfile(trained_results):
        shutil.copy2(trained_results, os.path.join(ROOT, "models", "phase2_yolov8n", "results.csv"))
    print(f"[EviGuard Engine] Phase II checkpoint saved: {PHASE2_WEIGHTS}")
    print(f"[EviGuard Engine] Training results: {getattr(results, 'save_dir', PHASE2_PROJECT)}")

if __name__ == "__main__":
    main()
