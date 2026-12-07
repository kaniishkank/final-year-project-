# 🛡️ EviGuard: AI-Powered Exam Proctoring & Evidence Analysis System

EviGuard is a multi-modal computer vision and Explainable AI (XAI) automated exam proctoring framework designed to detect academic dishonesty in real-time, generate tamper-evident video/snapshot logs, and present audit justifications for proctors and educators.

---

## 🌟 Key Features

1. **Multi-Object Detection (`backend/detection/`)**:
   - Powered by **YOLOv8n** (`yolov8n.pt` / custom-trained `best.pt` on `exam_chit`, `cell_phone`, `book`) with Stride-3 temporal amortization and geometric filtering (aspect ratio `1.0–3.2`, min area `1,200 px²`) to reject benign cylindrical objects (pens, lip-balm).
   - Extensible factory pattern (`YOLO26Detector` / `DetectorFactory`) with classical HSV/contour fallback.

2. **Temporal Entity Tracking (`backend/tracking/`)**:
   - IoU and Centroid-based tracker (`CustomTracker`) ensuring persistent candidate tracking across Stride-3 frames and detecting unauthorized secondary persons entering the test environment.

3. **3D Head Pose, Gaze & Hand Analysis (`backend/pose/`)**:
   - **MediaPipe** (Face Landmarker, Hand Landmarker, Pose) + Perspective-n-Point (`solvePnP`) computing **Euler angles (Yaw, Pitch, Roll)** and hand-signalling cues (with Haar Cascade fallback).
   - Detects sustained off-axis gaze (`pose_sustained_frames = 60`, ≈ 2.0s at 30 FPS), downward desk gaze, and candidate absence.

4. **Dynamic 4-Tier Risk Engine (`backend/scoring/`)**:
   - Weighted multi-modal violation scoring with **Exponential Moving Average (EMA)** smoothing and temporal decay.
   - Categorizes threats into **4 tiers**: `NORMAL`, `MONITOR`, `SUSPICIOUS`, and `CRITICAL`.

5. **Explainable AI (XAI) & Audit Generation (`backend/explainability/`)**:
   - Translates raw model signals into factor attribution percentages, human-readable natural language audit reports, and downloadable PDF audit reports (`reportlab`).

6. **Automated Evidence Vault (`data/evidence_clips/`)**:
   - Circular rolling frame buffer (Ring Buffer) automatically recording pre-roll and post-roll video clips (`.mp4`) and high-resolution snapshots (`.jpg`) when critical violations occur.

7. **Interactive Web Dashboard (`frontend/dashboard.py`)**:
   - Built with **Streamlit** and **Plotly**.
   - **Live Proctoring**: Live annotated video feed with HUD overlays, semi-circular risk gauge, active violation badges, and live simulation triggers.
   - **Incident Vault**: Interactive video playback of evidence clips with XAI factor breakdown and proctor verdict submission (Confirm / False Positive / Dismiss).
   - **Analytics & Export**: Summary charts and downloadable formal markdown integrity reports.
   - **Sensitivity Tuning**: Dynamic configuration sliders for weights, gaze thresholds, and camera parameters.

---

## 📂 Project Architecture

```
eviguard/
├── backend/
│   ├── detection/
│   │   ├── base.py              # Base detector interface & DetectionResult dataclass
│   │   ├── yolo26_detector.py   # Ultralytics YOLOv8n detector + geometric filter & fallback
│   │   └── factory.py           # DetectorFactory
│   ├── tracking/
│   │   └── tracker.py           # Multi-entity & PersonTracker (CustomTracker)
│   ├── pose/
│   │   └── pose_gaze.py         # MediaPipe Pose/Hand + 3D Head Pose (solvePnP) & Gaze Estimator
│   ├── scoring/
│   │   └── risk_engine.py       # Dynamic 4-Tier Risk Engine & EMA smoothing
│   ├── explainability/
│   │   └── reason_generator.py  # XAI Reason Generator & Factor Attribution
│   ├── db/
│   │   └── models.py            # SQLAlchemy database models & manager
│   └── pipeline.py              # End-to-end Orchestration Pipeline & Ring Buffer
├── frontend/
│   └── dashboard.py             # Streamlit interactive proctoring UI
├── scripts/
│   ├── prepare_dataset.py       # Dataset preparation & YOLO TXT formatting
│   └── benchmark_ieee.py        # 3-way IEEE ablation & baseline benchmark
├── data/
│   ├── evidence_clips/          # Recorded MP4 incident clips & snapshots
│   └── eviguard.db              # SQLite session and incident database
├── tests/
│   ├── test_pipeline.py         # Pipeline, tracker & CPU FPS/latency benchmark tests
│   ├── test_threat_scoring.py   # 4-tier risk scoring unit tests
│   └── test_audit.py            # Geometric filter, gaze timer & PDF/DB audit tests
├── train_eviguard_yolov8.py     # Custom YOLOv8n training script
├── config.py & config.yaml      # Synchronized system configuration parameters
├── requirements.txt             # Python dependencies
└── run.py                       # Launcher script
```

---

## 📊 Verified Empirical Benchmarks (CPU-Only Execution)

- **YOLOv8n (`best.pt`, 30 epochs, 416×416, leak-free 201 train / 43 val / 43 held-out test images, 256 total instances)**:
  - Unseen Held-Out Test (`43` images, `38` instances): **Precision = 0.9893**, **Recall = 1.0000**, **mAP@0.5 = 0.9950**, **mAP@0.5:0.95 = 0.9368** (all classes `mAP@0.5 = 0.9950`)
- **Controlled 12-Arm IEEE Ablation Benchmark (`scripts/benchmark_ieee.py`, 5 runs × 129 frames/run on `dataset/test`, `imgsz=416`)**:
  - **Proposed Full EviGuard (Stride 3 + Geo-Filter + MediaPipe + Tracker + EMA)**: **35.11 ± 4.32 FPS** (`28.78 ± 3.11 ms/frame`, `614.1 ± 0.7 MB` RAM), **Precision = 1.0000**, **Recall = 0.8947**, **14/14 (100%)** unseen negative-frame specificity, **24/24 (100.0%, 95% CI [86.2%, 100.0%])** benign geometric distractor rejection (`8/8` valid phone controls retained)
  - **Full EviGuard (Stride 1)**: **11.63 ± 0.21 FPS** (`86.00 ± 1.59 ms/frame`) — confirming a **66.5% latency reduction** (3.02× speedup) from Stride-3 amortization
  - **Raw YOLOv8n (Stride 1 / Stride 3)**: **19.75 ± 7.55 FPS** (`55.25 ± 15.35 ms`) / **56.77 ± 8.97 FPS** (`17.91 ± 2.36 ms`), `0.0% (0/24)` geometric FP rejection
  - **Classical HSV+Edge Heuristic**: **144.84 ± 11.91 FPS** (`6.94 ± 0.54 ms`), `Precision = 0.2419`, `Recall = 0.3947`, `5/14 (35.7%)` negative-frame specificity
- **Test Suite**: **32/32 PASSED** (`python -m pytest tests/ -v`, `12.82 s`)

---

## 🚀 Quick Start Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Test Suite
```bash
python -m pytest -v
```

### 3. Run IEEE Ablation Benchmark (Optional)
```bash
python scripts/benchmark_ieee.py
```

### 3. Launch EviGuard Dashboard
```bash
python run.py
```
*Or via Streamlit directly:*
```bash
streamlit run frontend/dashboard.py
```

Open your browser at `http://localhost:8501` to access the EviGuard proctoring console.

---

## 🧪 Testing with the Interactive Simulator
In the **Live Proctoring** tab, use the built-in demo buttons:
- **📱 Phone Detected**: Injects an unauthorized mobile device detection into the frame.
- **👥 Multiple People**: Injects an unauthorized secondary person in the proctoring frame.
- **👀 Looking Away**: Simulates candidate looking away from the primary display.
- **🚪 Candidate Absent**: Simulates candidate stepping away from the camera.
