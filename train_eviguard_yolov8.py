import os
import glob
import shutil
import torch
from ultralytics import YOLO

def main():
    # Detect compute device
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"[EviGuard Engine] Training initialized on device: {device}")

    data_yaml = os.path.abspath("dataset/data.yaml")
    if not os.path.exists(data_yaml):
        yaml_files = glob.glob("dataset/**/data.yaml", recursive=True)
        data_yaml = yaml_files[0] if yaml_files else "dataset/data.yaml"

    # Load YOLOv8 Small for GPU, Nano for CPU
    base_weights = "yolov8s.pt" if torch.cuda.is_available() else "yolov8n.pt"
    print(f"[EviGuard Engine] Base weights loaded: {base_weights}")
    model = YOLO(base_weights)

    # Calibrated training loop for convergence & small-object recall
    epochs = 30 if device == "cpu" else 120
    imgsz = 416 if device == "cpu" else 640
    workers = 0 if device == "cpu" else 8
    patience = 12 if device == "cpu" else 25

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=8 if device == "cpu" else 16,
        device=device,
        optimizer="AdamW",
        lr0=0.003,
        lrf=0.01,
        patience=patience,
        seed=42,
        deterministic=True,
        augment=True,
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.1,
        close_mosaic=10 if device == "cpu" else 15,
        project="eviguard_checkpoints",
        name="yolov8_clean_split",
        save=True,
        verbose=True,
        exist_ok=True,
        workers=workers
    )

    # Copy final best weights to project root and backend/weights
    save_dir = getattr(results, "save_dir", None)
    best_path = os.path.join(str(save_dir), "weights", "best.pt") if save_dir else os.path.join("runs", "detect", "eviguard_checkpoints", "yolov8_clean_split", "weights", "best.pt")
    if not os.path.exists(best_path):
        best_path = os.path.join("eviguard_checkpoints", "yolov8_clean_split", "weights", "best.pt")
    if os.path.exists(best_path):
        shutil.copy(best_path, "best.pt")
        os.makedirs("backend/weights", exist_ok=True)
        shutil.copy(best_path, "backend/weights/best.pt")
        print(f"\n>>> Deep-trained weights '{best_path}' successfully placed in root and backend/weights/best.pt! <<<")
    else:
        print(f"\nWarning: Expected checkpoint not found at {best_path}")

if __name__ == "__main__":
    main()
