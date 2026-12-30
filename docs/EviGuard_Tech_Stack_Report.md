# EviGuard AI Proctoring & Evidence Analysis System — Complete Technical Stack & Architecture Report

**Project Root:** `final-year-project-`  
**Active Detection Model:** Custom 30-Epoch **YOLOv8 Nano (`yolov8n.pt` → `best.pt`)** + Dual-Model Runtime (`yolov8n.pt` for COCO person/gadget tracking + `best.pt` for malpractice materials)  
**Target Domain:** Real-Time Online Exam Proctoring, Multi-Modal Malpractice Detection, Evidence Vaulting, and Explainable AI (XAI) Audit Reporting

---

## 1. Core Software & ML Environment Stack (Verified Installed Versions)

| Layer | Technology / Library | Verified Version | Role in EviGuard |
|---|---|---|---|
| **Language & Deep Learning** | Python / PyTorch (`torch`) | Python 3.12.2 / `2.14.0+cpu` | Neural network execution & checkpoint serialization |
| **Object Detection Framework** | Ultralytics (`ultralytics`) | `8.4.138` | YOLOv8 Nano training, validation, and inference |
| **Computer Vision** | OpenCV (`cv2`) & NumPy | `4.10.0` / `numpy>=1.24.0` | Video I/O, CLAHE, HSV/CIE LAB paper heuristics, `solvePnP`, MP4 encoding |
| **Pose, Face & Hand Landmarks** | MediaPipe (`mediapipe`) | `0.10.18` (Tasks API) | `face_landmarker.task` & `hand_landmarker.task` for 3D gaze & finger counting |
| **Multi-Object Tracking** | Custom `CustomTracker` & `PersonTracker` | In-house (`backend/tracking/tracker.py`) | IoU + centroid tracking, EMA box smoothing, length-5 temporal voting |
| **Risk Scoring & XAI** | `RiskEngine` & `ReasonGenerator` | In-house (`backend/scoring/`, `backend/explainability/`) | 4-tier EMA risk engine & factor-attributed natural language explanations |
| **Database & Persistence** | SQLAlchemy & SQLite | `2.0.52` / `sqlite:///data/eviguard.db` | Exam sessions, incident logs, proctor verdicts, per-frame risk telemetry |
| **Audit Export** | ReportLab (`reportlab`) & CSV | `reportlab>=4.0.0` | Institutional PDF integrity dossiers & CSV incident exports |
| **Web Dashboard & Visualization** | Streamlit & Plotly | `1.60.0` / `7.0.0` | 4-view proctoring console, live HUD, risk gauge, incident vault |
| **Configuration & Testing** | PyYAML, Pandas, Psutil, Pytest | `pytest 9.1.1` | Synchronized YAML config, telemetry tables, automated verification suite |

---

## 2. Detection Model Lineage & Training Specification

### 2.1 Active Trained Model (`best.pt`)
- **Base Architecture:** **YOLOv8 Nano (`yolov8n.pt`)** — Single-stage, anchor-free C2f detector
- **Parameters:** `3,011,433` (~3.01M parameters)
- **Checkpoint Footprint:** `6.2 MB` (`best.pt` in project root & synced to `backend/weights/best.pt`)
- **Trained Classes (`nc: 3`):** `0: exam_chit`, `1: cell_phone`, `2: book`
- **Training Run Directory:** `runs/detect/eviguard_checkpoints/yolov8_perfect/` (`train_eviguard_yolov8.py`)
- **Training Hyperparameters (`args.yaml`):**
  - **Epochs:** `30` (`patience: 12`, `close_mosaic: 10`)
  - **Input Resolution:** `416 × 416` (`imgsz: 416`, `batch: 8`, `device: cpu`)
  - **Optimizer & LR Schedule:** `AdamW` (`lr0: 0.003`, `lrf: 0.01`, `weight_decay: 0.0005`, `warmup_epochs: 3.0`)
  - **Loss Weights:** `box: 7.5`, `cls: 0.5`, `dfl: 1.5`
  - **Data Augmentations:** `mosaic: 1.0`, `mixup: 0.15`, `copy_paste: 0.1`, `auto_augment: randaugment`, `fliplr: 0.5`, `scale: 0.5`, `hsv_h: 0.015`, `hsv_s: 0.7`, `hsv_v: 0.4`, `erasing: 0.4`

### 2.2 30-Epoch Validation & Unseen Held-Out Test Results (`yolov8_clean_split`)
- **Validation Set (`43` images, `38` instances, used for checkpoint selection):** Precision = `0.9900`, Recall = `1.0000`, mAP@0.5 = `0.9950`, mAP@0.5:0.95 = `0.9508`
- **Unseen Held-Out Test Set (`43` images, `38` instances):**
  - **Overall Precision:** `0.9893`
  - **Overall Recall:** `1.0000`
  - **Overall mAP@0.5:** `0.9950` (`exam_chit`: `0.9950`, `cell_phone`: `0.9950`, `book`: `0.9950`)
  - **Overall mAP@0.5:0.95:** `0.9368` (`exam_chit`: `0.9404`, `cell_phone`: `0.9644`, `book`: `0.9056`)
- **Peak Test F1 Score:** `0.9962` at confidence threshold `0.7708`
- **Final Validation Losses (Epoch 30):** `val/box_loss = 0.310`, `val/cls_loss = 0.455`, `val/dfl_loss = 0.807`

### 2.3 Training & Evaluation Artifacts
- **Production Checkpoint:** `runs/detect/eviguard_checkpoints/yolov8_clean_split/` (`best.pt`, `3,006,233` fused params, `8.1 GFLOPs`, `6.2 MB`, synced to root and `backend/weights/best.pt`), with held-out test curves archived in `docs/figures/` (`results.png`, `BoxPR_curve.png`, `BoxF1_curve.png`, `confusion_matrix_normalized.png`).
- **Repository Cleanup:** Abandoned partial runs (`yolo11n_compare`, `test_speed`, `yolo11n.pt`, `scripts/train_yolo11n_compare.py`) were removed; no YOLOv8 Medium (`yolov8m`) training or weights exist in this project.

---

## 3. Dataset Composition & Leak-Free Split Protocol

- **Pretraining Foundation:** MS COCO 2017 (80 classes) / ImageNet pretrained weights in `yolov8n.pt`.
- **Original Baseline Dataset (`exam_dataset/` & `dataset.zip`):** 50 images total (40 train, 10 val; 0 hard-negative background frames).
- **Audited Leak-Free Dataset (`dataset/data.yaml`, `scripts/audit_and_split_dataset.py`):** **287 unique images** (after removing 1 exact duplicate `val_real_frame_301.jpg` == `real_frame_301.jpg`), **256 annotated bounding-box instances**, split 70 / 15 / 15 with `0` SHA-256 or perceptual `bg_neg` cluster cross-split leakage:
  - **Training Set (201 images, 180 boxes):** 138 positive + 63 negative backgrounds (`34 exam_*`, `104 sample_*`, `62 bg_neg_*`, `1 real_frame_301.jpg`). Class instances: `exam_chit = 66`, `cell_phone = 79`, `book = 35`.
  - **Validation Set (43 images, 38 boxes):** 29 positive + 14 negative backgrounds (`8 exam_*`, `22 sample_*`, `13 bg_neg_*`). Class instances: `exam_chit = 13`, `cell_phone = 17`, `book = 8`.
  - **Held-Out Test Set (43 images, 38 boxes):** 29 positive + 14 negative backgrounds (`8 exam_*`, `22 sample_*`, `13 bg_neg_*`). Class instances: `exam_chit = 13`, `cell_phone = 17`, `book = 8`.
- **Hard-Negative Injection (`scripts/prepare_robust_dataset.py`):** Extracts room, window-grill, torso-shadow, and empty-desk crops with brightness/contrast/CLAHE jitter to eliminate false positives in real webcam rooms.

---

## 4. End-to-End Multi-Modal Runtime Architecture

1. **Frame Acquisition (`FreshFrameReader` / `ThreadedCamera`):**
   - Background thread continuously flushes OpenCV hardware camera buffers (`cv2.CAP_DSHOW` on Windows, `640×480 @ 30 FPS`) to eliminate stale-frame queue lag.
2. **Parallel Multi-Threaded Perception (`ThreadPoolExecutor(max_workers=2)` in `backend/pipeline.py`):**
   - **Object & Person Detection (`YOLOv8Detector` via `DetectorFactory`):** Runs COCO `yolov8n.pt` (`416×416`) to detect candidates (`person`) and secondary electronics (`laptop`, `headphone`, `remote`).
   - **Unified Malpractice Verification (`EviGuardRobustEngine` in `robust_detector.py`):** Requires the custom Phase II `models/phase2_yolov8n/weights/best.pt` (`exam_chit`, `cell_phone`, `book`) paired with:
     - **Facial Core Masking:** 50 px nose-tip exclusion radius to prevent face/glasses false positives.
     - **MediaPipe Hand-Anchor Verification:** Requires non-book items to lie within 65 px of wrist/knuckles or rest on the desk (`conf >= 0.55`, lower 50% of frame).
     - **Dual CV Paper-Chit Fallbacks:** HSV white-contour hand ROI extractor (`>= 3` frames) and CIE LAB lightness-contrast chit detector (`paper_L - ring_L >= 22.0`).
     - **2-of-4 Frame Temporal Stability Buffer** (with instant 1-frame trigger for books and 3-frame confirmation for paper chits).
   - **3D Head Pose, Gaze & Hand Signalling (`PoseGazeEstimator` in `backend/pose/pose_gaze.py`):**
     - **MediaPipe FaceLandmarker (`face_landmarker.task`):** Extracts 6 canonical facial landmarks (`[1, 199, 33, 263, 61, 291]`) and solves **OpenCV `solvePnP`** against anthropometric 3D model points to compute Euler angles (**Yaw, Pitch, Roll**).
     - **Symmetric 4-Way Gaze & Absence Timers:** Flags off-axis gaze (`yaw > ±25°`, `pitch_down > 24°`, `pitch_up > 22°`), distinguishes normal desk writing from lateral/prolonged gaze (`prolonged_gaze_threshold_frames = 60`, ≈ 2.0s), and triggers candidate absence (`absence_frames_threshold = 15`).
     - **MediaPipe HandLandmarker (`hand_landmarker.task`):** Tracks up to 2 hands, enforces face-separation distance (`> 85 px` from chin) to ignore chin-resting, and counts extended fingers (`1–4`) for MCQ signalling detection.
3. **Custom Multi-Entity Tracking (`CustomTracker` & `PersonTracker` in `backend/tracking/tracker.py`):**
   - Pure NumPy IoU + centroid association with EMA bounding-box smoothing (`alpha = 0.72`), velocity propagation on skipped frames, length-5 temporal voting buffers, and secondary-person separation (`> 150 px` centroid distance + NMS IoU `0.45`) to reject arm-extension double counting.
4. **Dynamic 4-Tier Risk Engine (`RiskEngine` in `backend/scoring/risk_engine.py`):**
   - Aggregates weighted multi-modal penalties (`cell_phone = 95`, `unauthorized_notes = 90`, `multiple_persons = 90`, `face_absent = 85`, `smart_watch = 85`, `hand_signalling = 65`, `gaze_deviation = 35`) with EMA accumulation (`0.55`) and decay (`0.88`).
   - Maps risk scores into **4 Tiers:** `NORMAL (0–25)`, `MONITOR (26–50)`, `SUSPICIOUS (51–75)`, `CRITICAL (76–100)` with 8s cooldown deduplication.
5. **Explainable AI (XAI) & Forensic Evidence Vault (`ReasonGenerator`, `DatabaseManager`, `ReportGenerator`):**
   - Computes percentage factor attribution, constructs human-readable audit narratives and recommended proctor actions, writes pre/post-roll `.mp4` clips (`mp4v`) and `.jpg` snapshots from a 210-frame circular `deque` ring buffer, persists records to SQLite (`ExamSession`, `Incident`, `RiskMetricLog`), and exports ReportLab PDF dossiers & CSV logs.
6. **Interactive Command Dashboard (`frontend/dashboard.py`):**
   - 4-view Streamlit + Plotly interface: Executive Overview, Live Proctoring HUD (with interactive simulation triggers), Threat Telemetry & Behavioral Analytics, and Audit Dossier / Neural Calibration.

---

## 5. Summary of Mismatches Resolved in This Audit

| Issue | Previous State | Rectified State |
|---|---|---|
| **Runtime checkpoint selection** | Earlier detector/robust-engine paths could silently substitute generic weights when a custom checkpoint was missing. | `YOLOv8Detector` and `EviGuardRobustEngine` now require the configured `models/phase2_yolov8n/weights/best.pt` and raise explicit errors on missing/unreadable custom weights; `yolov8n.pt` remains only the configured generic person/reference model. |
| **Stale `backend/weights/best.pt`** | Contained an incomplete Epoch-5 (24.4 MB) checkpoint. | Synced with the finalized 30-epoch `best.pt` (6.2 MB, identical SHA-256). |
| **Model naming drift** | Earlier names and documentation mixed YOLO versions and checkpoints. | Active detector class is `YOLOv8Detector` and the trained model is YOLOv8n; `YOLO26Detector` remains only as an explicit backward-compatible alias. |
| **Class name drift (`cheat_chit`)** | `scripts/prepare_robust_dataset.py` wrote `cheat_chit` instead of `exam_chit`. | Standardized to `exam_chit` matching `dataset/data.yaml` and `best.pt`. |
| **`config.py` test mismatch** | `config.py` had `phone_conf_threshold: 0.60` while `test_directive_engine.py` asserted `0.40`. | Aligned `config.py` to `0.40` so all 32 unit & integration tests pass. |
| **Broken IEEE benchmark script** | `benchmark_ieee.py` used `Baseline-2` at `imgsz=640`, evaluated `Proposed` on COCO IDs vs dataset IDs `{0,1,2}`, and mismatched stride-cached boxes on shuffled val images. | Mapped class names cleanly to `{0,1,2}`, matched `imgsz=416`, and evaluated P/R per validation image while keeping Stride-3 throughput benchmarking. |

---

## 6. Verified Empirical Benchmarks & Test Results (Post-Audit)

### 6.1 Automated Test Suite (`python -m pytest tests/ -v`)
- **Result:** **32 / 32 PASSED** (`12.82 s`) covering `tests/test_audit.py`, `tests/test_directive_engine.py`, `tests/test_pipeline.py`, `tests/test_reporting.py`, and `tests/test_threat_scoring.py`.

### 6.2 Controlled 12-Arm IEEE Ablation Benchmark (`scripts/benchmark_ieee.py`, `scripts/benchmark_results.json`)
Evaluated on the unseen **43-image held-out test set** across **5 repeated runs × 129 frames/run** (`645` frames/arm) on `Intel Core i5-1135G7 @ 2.40 GHz` (`PyTorch 2.13.0+cpu`, `imgsz=416`, `conf=0.28`):

| Configuration Arm | Avg FPS (Mean ± SD) | Avg Latency ms (Mean ± SD) | Peak RAM MB (Mean ± SD) | Precision / Recall | Neg. Spec. (14) | Geo-FP Reject (24) |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline-1: Classical HSV+Edge** | 144.84 ± 11.91 | 6.94 ± 0.54 | 313.3 ± 0.0 | 0.2419 / 0.3947 | 5/14 (35.7%) | N/A |
| **Baseline-2: Raw YOLOv8n (Stride 1)** | 19.75 ± 7.55 | 55.25 ± 15.35 | 432.1 ± 1.2 | 1.0000 / 1.0000 | 14/14 | 0.0% (0/24) |
| **Baseline-3: Raw YOLOv8n (Stride 3)** | 56.77 ± 8.97 | 17.91 ± 2.36 | 432.6 ± 0.5 | 1.0000 / 1.0000 | 14/14 | 0.0% (0/24) |
| **Isolation: Stride-3 + Geo-Filter** | 56.87 ± 9.11 | 17.90 ± 2.47 | 432.4 ± 0.2 | 1.0000 / 0.8947 | 14/14 | **100.0% (24/24)** |
| **Isolation: Parallel Threading (S1)** | 11.74 ± 0.49 | 85.27 ± 3.72 | 615.2 ± 1.0 | 1.0000 / 1.0000 | 14/14 | 0.0% (0/24) |
| **Isolation: Tracker Only (S1)** | 17.14 ± 1.46 | 58.73 ± 5.54 | 432.5 ± 0.6 | 1.0000 / 1.0000 | 14/14 | 0.0% (0/24) |
| **Full EviGuard (Stride 1)** | 11.63 ± 0.21 | 86.00 ± 1.59 | 613.4 ± 0.8 | 1.0000 / 0.8947 | 14/14 | **100.0% (24/24)** |
| **Full EviGuard (Stride 3 Default)** | **35.11 ± 4.32** | **28.78 ± 3.11** | **614.1 ± 0.7** | **1.0000 / 0.8947** | **14/14** | **100.0% (24/24)** |
| **EviGuard (S3) w/o Verification** | 34.80 ± 2.45 | 28.85 ± 2.04 | 614.4 ± 0.3 | 1.0000 / 1.0000 | 14/14 | 0.0% (0/24) |
| **EviGuard (S3) w/o Temporal Voting** | 35.19 ± 2.97 | 28.57 ± 2.23 | 614.4 ± 0.5 | 1.0000 / 0.8947 | 14/14 | **100.0% (24/24)** |
| **EviGuard (S3) w/o Tracker** | 34.63 ± 3.14 | 29.05 ± 2.37 | 614.2 ± 1.0 | 1.0000 / 0.8947 | 14/14 | **100.0% (24/24)** |
| **EviGuard (S3) w/o Verif. & Pose** | 58.08 ± 11.30 | 17.65 ± 2.77 | 432.7 ± 0.4 | 1.0000 / 1.0000 | 14/14 | 0.0% (0/24) |
