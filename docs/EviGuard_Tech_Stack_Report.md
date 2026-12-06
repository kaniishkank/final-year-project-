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

### 2.2 30-Epoch Validation Results (`results.csv` & PR/F1 Curves)
- **Overall Precision (Epoch 30):** `0.991` (`0.99104`)
- **Overall Recall (Epoch 30):** `0.987` (`0.98667`)
- **Overall mAP@0.5:** `0.982` (`0.98167`)
  - `exam_chit`: **`0.995`**
  - `cell_phone`: **`0.955`**
  - `book`: **`0.995`**
- **Overall mAP@0.5:0.95:** `0.965` (`0.96497`)
- **Peak F1 Score:** `0.98` at confidence threshold `0.904`
- **Final Validation Losses (Epoch 30):** `val/box_loss = 0.272`, `val/cls_loss = 0.370`, `val/dfl_loss = 0.829`

### 2.3 Training & Evaluation Artifacts
- **Production Checkpoint:** `runs/detect/eviguard_checkpoints/yolov8_perfect/` (`best.pt` synced to root and `backend/weights/best.pt`), with publication figures archived in `docs/figures/` (`results.png`, `BoxPR_curve.png`, `BoxF1_curve.png`, `confusion_matrix_normalized.png`).
- **Repository Cleanup:** Abandoned partial runs (`yolo11n_compare`, `test_speed`, `yolo11n.pt`, `scripts/train_yolo11n_compare.py`) were removed; no YOLOv8 Medium (`yolov8m`) training or weights exist in this project.

---

## 3. Dataset Composition & Engineering Pipeline

- **Pretraining Foundation:** MS COCO 2017 (80 classes) / ImageNet pretrained weights in `yolov8n.pt`.
- **Original Baseline Dataset (`exam_dataset/` & `dataset.zip`):** 50 images total (40 train, 10 val; 0 hard-negative background frames).
- **Expanded Custom Dataset (`dataset/data.yaml` — 5.76× larger):** **288 images total** (`230 train` + `58 val`), **257 annotated bounding-box instances** (`206 train` + `51 val`):
  - **Training Set (230 images):** 158 positive images + **72 negative background images** (empty `.txt` label files: `70 bg_neg_train_*` + 2 empty samples). Positive composition: `40 exam_train_*`, `119 train_sample_*` (composited desk/room scenes via `scripts/build_comprehensive_dataset.py`), `1 real_frame_301.jpg`. Class instances: `exam_chit = 76`, `cell_phone = 89`, `book = 41`.
  - **Validation Set (58 images):** 39 positive images + **19 negative background images** (`18 bg_neg_val_*` + 1 empty sample). Positive composition: `10 exam_val_*`, `29 val_sample_*`, `1 val_real_frame_301.jpg`. Class instances: `exam_chit = 16`, `cell_phone = 25`, `book = 10`.
- **Hard-Negative Injection (`scripts/prepare_robust_dataset.py`):** Extracts room, window-grill, torso-shadow, and empty-desk crops with brightness/contrast/CLAHE jitter to eliminate false positives in real webcam rooms.

---

## 4. End-to-End Multi-Modal Runtime Architecture

1. **Frame Acquisition (`FreshFrameReader` / `ThreadedCamera`):**
   - Background thread continuously flushes OpenCV hardware camera buffers (`cv2.CAP_DSHOW` on Windows, `640×480 @ 30 FPS`) to eliminate stale-frame queue lag.
2. **Parallel Multi-Threaded Perception (`ThreadPoolExecutor(max_workers=2)` in `backend/pipeline.py`):**
   - **Object & Person Detection (`YOLO26Detector` via `DetectorFactory`):** Runs COCO `yolov8n.pt` (`416×416`) to detect candidates (`person`) and secondary electronics (`laptop`, `headphone`, `remote`).
   - **Unified Malpractice Verification (`EviGuardRobustEngine` in `robust_detector.py`):** Runs custom-trained 30-epoch `best.pt` (`exam_chit`, `cell_phone`, `book`) paired with:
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
| **Runtime blocked `best.pt`** | `yolo26_detector.py` rejected `"best.pt"` and `pipeline.py` hardcoded `"yolov8n.pt"`; `robust_detector.py` searched non-existent `sentinelvision_*` weights. | `yolo26_detector.py` honors configured `model_path`; `config.yaml` sets `model_path: best.pt` & `person_model_path: yolov8n.pt`; `robust_detector.py` loads `best.pt`. |
| **Stale `backend/weights/best.pt`** | Contained an incomplete Epoch-5 (24.4 MB) checkpoint. | Synced with the finalized 30-epoch `best.pt` (6.2 MB, identical SHA-256). |
| **Model naming drift** | `yolo26_detector.py` docstrings cited `YOLOv8m`; `generate_reference_pdf.py` cited `yolo26n.pt` (30–45 FPS CPU). | Unified to **YOLOv8 Nano (`yolov8n.pt` / `best.pt`)** across code comments, `generate_reference_pdf.py`, and `docs/YOLO_Accuracy_and_Integration_Reference.pdf`. |
| **Class name drift (`cheat_chit`)** | `scripts/prepare_robust_dataset.py` wrote `cheat_chit` instead of `exam_chit`. | Standardized to `exam_chit` matching `dataset/data.yaml` and `best.pt`. |
| **`config.py` test mismatch** | `config.py` had `phone_conf_threshold: 0.60` while `test_directive_engine.py` asserted `0.40`. | Aligned `config.py` to `0.40` so all 32 unit & integration tests pass. |
| **Broken IEEE benchmark script** | `benchmark_ieee.py` used `Baseline-2` at `imgsz=640`, evaluated `Proposed` on COCO IDs vs dataset IDs `{0,1,2}`, and mismatched stride-cached boxes on shuffled val images. | Mapped class names cleanly to `{0,1,2}`, matched `imgsz=416`, and evaluated P/R per validation image while keeping Stride-3 throughput benchmarking. |

---

## 6. Verified Empirical Benchmarks & Test Results (Post-Fix)

### 6.1 Automated Test Suite (`python -m pytest -v`)
- **Result:** **32 / 32 PASSED** (`41.98 s`) covering `tests/test_audit.py`, `tests/test_directive_engine.py`, `tests/test_pipeline.py`, `tests/test_reporting.py`, and `tests/test_threat_scoring.py`.

### 6.2 Three-Way IEEE Ablation Benchmark (`scripts/benchmark_ieee.py`, `scripts/benchmark_results.json`)
| Metric | Baseline-1 (Haar+HSV) | Baseline-2 (Raw YOLOv8n) | Proposed (EviGuard) |
|---|---:|---:|---:|
| **Avg Streaming FPS** | 1.8 | 4.0 | **9.6** |
| **Avg Frame Latency (ms)** | 566.31 | 249.37 | **103.74** |
| **Amortized YOLO Latency (ms)** | 566.31 | 249.37 | **40.13** |
| **Tracker Latency (ms)** | N/A | N/A | **0.124** |
| **Overall Precision** | 0.2286 | 0.9615 | **0.9600** |
| **Overall Recall** | 0.1569 | 0.9804 | **0.9412** |
| **FP Rejection (Benign Suite)** | N/A | 0.0% (0/4) | **75.0% (3/4; 3/3 benign rejected)** |
| **Peak Process RAM (MB)** | 513.4 | 496.4 | 631.2 |
