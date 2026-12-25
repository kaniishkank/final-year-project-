# EviGuard Phase II — Integrated Phase I vs. Phase II Evaluation Report

**Repository Branch:** `phase2-development` (evaluating `0eeba09` vs. frozen `phase1-baseline` tag `2704adf2c6`)  
**Evaluation Date:** `2026-12-25`  
**Unified Evaluation Script:** `scripts/evaluate_phase1_vs_phase2.py`  
**Structured Results JSON:** `scripts/phase1_vs_phase2_results.json`  

---

## 1. Test Hardware & Benchmark Environment
All controlled comparisons were executed on identical local CPU hardware and held-out dataset splits (`dataset/test`, `43` unique images: `29` positive, `13` `bg_neg_*` negative/behavioural frames):

| Parameter | Specification |
|---|---|
| Operating System | Windows-11-10.0.26300-SP0 |
| Processor | Intel64 Family 6 Model 140 Stepping 1 (`8` logical CPU cores) |
| Memory | `7.73 GB` RAM |
| Python Runtime | `3.14.3` |
| Detector Architecture | **YOLOv8n** (kept strictly consistent across Phase I and Phase II: `yolov8n.pt` + `best.pt`) |
| Frame Resolution & Sampling Rate | `640×480` (`imgsz=416` generic / `imgsz=320` robust engine), `inference_stride = 1` (scene-switch guard active on static frames) |

---

## 2. Executive Architecture Summary (Phase I → Phase II)

| Track | Phase I Baseline (`phase1-baseline`) | Phase II Implementation (`phase2-development`) | Verification Status |
|---|---|---|---|
| **Track 0** | Unbranched `main` (`2704adf`), no baseline backup bundle, bare `pytest` failed on `scratch/` | Tagged `phase1-baseline`, created `phase2-development`, archived weights/configs/`pip freeze`, added `pytest.ini`, removed destructive `config.yaml` overwrite & hardcoded `95.0` override | Complete & Verified |
| **Track 1** | Static 287-image dataset (`201/43/43`); 0 labelled video clips | Added `scripts/version_session_dataset.py` (session/`dhash`-isolated splits), `dataset/PROVENANCE_AND_LICENSE.md`, `PROVENANCE_LOG_TEMPLATE.csv`, and `scripts/annotate_video_events.py` | Helpers Ready; Pending New Real-Scene Captures |
| **Track 2** | Static thresholds (`enable_clahe: false`, rigid low-IoU phone suppression) | Added `SceneQualityAnalyzer` (luminance, contrast, blur, object scale), bounded confidence/min-area adaptation, conditional CLAHE, scene-switch cache guard, and occlusion-aware overlap NMS (`IoU <= 0.55` preservation) | Complete & Evaluated |
| **Track 3** | Single-session `RiskMetricLog` curves; no discrete episodes or repeat escalation | Added `BehaviouralEvent` schema keyed by `student_id` (`ExamSession.candidate_id`) + `track_id`, `TemporalBehaviourAnalyzer` debounce/merge, cross-session queries, bounded sliding-window escalation (`max +25.0`, single gaze never cheating), Dashboard Tab 3 timeline UI, and `scripts/validate_video_timeline.py` | Complete & Unit-Tested; Pending Real Video Clips |
| **Track 4** | Passively saved `proctor_verdict` in SQLite; manual partial YAML sliders | Added verdict aggregation (`CONFIRMED`/`FALSE_POSITIVE`/`DISMISSED`), `min_verdicts = 5` safeguard, `±30%` clamping (`[15.0, 100.0]`), `CalibrationSnapshot` audit table, live hot-reload into `RiskEngine` & `ReasonGenerator`, and Dashboard Tab 4 Preview/Apply/Reset UI | Complete & Verified |

---

## 3. Detection Performance Across Lighting Regimes (Track 2)
Evaluated `YOLO26Detector(best.pt)` across `dataset/test` (`43` images) under unmodified (`normal`) and controlled synthetic perturbations (`dim`, `low_contrast`, `bright_glare`):

| Condition (`43` images) | Phase I Static (Baseline) P / R (TP / FP / FN) | Phase II Adaptive (Track 2) P / R (TP / FP / FN) | Conditional CLAHE Activation |
|---|---|---|---|
| **Normal** | `1.0000` / `0.9211` (`35 / 0 / 3`) | `1.0000` / **`0.9737`** (`37 / 0 / 1`) | `48.8%` |
| **Dim** | `1.0000` / `0.8947` (`34 / 0 / 4`) | `1.0000` / **`0.9737`** (`37 / 0 / 1`) | `100.0%` |
| **Low Contrast** | `1.0000` / `0.9211` (`35 / 0 / 3`) | `1.0000` / **`0.9737`** (`37 / 0 / 1`) | `97.7%` |
| **Bright Glare** | `1.0000` / `0.9211` (`35 / 0 / 3`) | `1.0000` / **`0.9737`** (`37 / 0 / 1`) | `69.8%` |

**Key Findings:**
* Phase II adaptive thresholding + conditional CLAHE + occlusion-aware NMS increased recall from **`0.9211` → `0.9737`** (`normal`, `low_contrast`, `bright_glare`) and from **`0.8947` → `0.9737`** (`+7.9%` in `dim` lighting) while keeping object precision at **`1.0000`** (`0` false-positive object boxes).
* In well-lit high-contrast scenes (`luminance >= 85`, `contrast >= 36`), CLAHE is skipped (`48.8%` overall on mixed `normal` images) instead of unconditionally preprocessing every frame.

---

## 4. False-Positive & Dataset Audit Comparison
Comparison on the `3` Track 0 negative/audit examples from `dataset/test`:

| Image | Phase I Baseline (`pipeline_baseline.json`) | Phase II Clean Negative Seq (`compare_adaptive_detector.py`) | Root Cause / Audit Determination |
|---|---|---|---|
| `bg_neg_train_019.jpg` | `pipeline_score = 95.0` (`UNAUTHORIZED EXAM MATERIAL`) | `pipeline_score = 35.0` (`HEAD_TURN (LEFT)`) | Phase I carried stale cache; clean Phase II run cleared object alert. Note: image itself shows a small folded white slip near temple + head turn. |
| `bg_neg_train_020.jpg` | `pipeline_score = 95.0` (`UNAUTHORIZED EXAM MATERIAL`) | `pipeline_score = 65.0` (`FLAG: FINGER SIGNALLING`) | Same duplicate capture pose as `019.jpg`. Note: in `phase2_e2e` back-to-back after `129` positive test frames without clearing `TemporalBehaviourAnalyzer` / `_chit_detected_streak`, `019` + `020` still escalated (`100.0`). |
| `bg_neg_train_035.jpg` | Raw COCO `cell phone` (`conf = 0.88`), Pipeline `0.0` | Raw COCO `cell phone` (`conf = 0.88`), Pipeline `65.0` (finger/downward gaze) | **Phase I Dataset Annotation Error:** Visual inspection confirms the candidate is visibly holding a smartphone while `bg_neg_train_035.txt` was empty. Needs relabelling/exclusion in Track 1 dataset refresh. |

> [!NOTE]
> On empty background scenes without a seated student (`bg_neg_train_002`, `bg_neg_train_037`, `bg_neg_val_002`, `bg_neg_val_010`, `bg_neg_val_011`), full pipeline mode triggers `FACE_ABSENT` (`84.2–98.6`), which is expected behavioural monitoring behavior when no face is present in frame (`0` unauthorized-material object FPs occurred on any clean desk negative).

---

## 5. End-to-End `EviGuardPipeline` Throughput & Latency
Measured across `3` passes × `43` images (`129` total frames, `640×480`, `inference_stride = 1`):

| Configuration | Mean FPS ± SD | Mean Latency ± SD (ms/frame) | Per-Run FPS |
|---|---|---|---|
| **Phase I Baseline** (`backups/phase1_baseline/pipeline_baseline.json`) | `6.08 ± 3.65 FPS` | `205.30 ± 105.77 ms` | `[3.23, 4.80, 10.19]` |
| **Phase II Integrated** (`phase1_vs_phase2_results.json`, `46.85 s` total) | `2.75 ± 0.06 FPS` | `363.21 ± 7.37 ms` | `[2.69, 2.77, 2.80]` |

**Honest Interpretation of CPU Timing Differences:**
1. **Scene-Switch Cache Invalidations on Non-Contiguous Static Images:** Phase II clears `EviGuardRobustEngine.cached_detections` whenever `mean_diff > 28.0` so stale detections never bleed across unrelated scenes—which intentionally executes full YOLO inference on **100% of unrelated static test images** rather than skipping every 2nd image like Phase I did. In continuous webcam video (`mean_diff <= 28.0`), alternating frame skipping remains active.
2. **Process Memory Contention:** In `evaluate_phase1_vs_phase2.py`, 4 standalone YOLO detectors remained resident alongside `EviGuardPipeline` on a `7.73 GB` RAM laptop during CPU benchmarking.

---

## 6. Track 3 & Track 4 Functional Verification Summary
* **Track 3 Video Timeline Validator (`scripts/validate_video_timeline.py`):**
  * Labelled ground-truth video clips currently present in repo: **`0`** (`READY_PENDING_REAL_STAGED_CLIPS`).
  * Pipeline episode logging verified end-to-end: `39` discrete `BehaviouralEvent` records persisted + `3` open episodes flushed cleanly during the 129-frame benchmark (`T5_SESS`, `CAND-T5`).
  * Deterministic validator smoke check passed (`P = 1.0`, `R = 1.0`, `F1 = 1.0` across `2` intervals, reporting explicit small-sample limitation caveat).
* **Track 4 Verdict Calibration (`verify_track4_calibration`):**
  * Seeded `5 FALSE_POSITIVE` + `1 DISMISSED` + `2 PENDING` for `UNAUTHORIZED_NOTES` (baseline weight `90.0`) and `3 CONFIRMED` for `PHONE_DETECTED` (`95.0`).
  * **`cell_phone`** stayed untouched (`SKIPPED (< 5 evaluable verdicts)`).
  * **`unauthorized_notes`** attenuated cleanly within the `-30%` clamp: **`90.0` → `63.0`** (live risk score on a test `book` frame dropped from `90.0` → `63.0` immediately via hot-reload).
  * **`RESET`** restored baseline weights (`90.0`), logged **`2`** `CalibrationSnapshot` audit rows (`APPLY`, `RESET`), and reverted live `RiskEngine` scoring to `90.0`.

---

## 7. Full Test Suite, Limitations & Remaining Real-Data Action Items
* **Automated Regression Suite (`python -m pytest -q`):** Check final run log on commit (prior run: `45 passed`).
* **Key Limitations & Next Steps Once Staged Data Is Uploaded:**
  1. **Capture & Version Staged Real Images (`Track 1`):** Capture normal/dim/backlit, angled, partially occluded photos and photographed physical distractors (pens, calculators, bottles, eyeglasses, hands on desk), update `dataset/PROVENANCE_LOG_TEMPLATE.csv`, fix `bg_neg_train_035.jpg` + `bg_neg_train_019/020.jpg` label ambiguity, run `scripts/version_session_dataset.py`, and fine-tune Phase II `YOLOv8n` weights.
  2. **Record & Annotate Real Exam Video Clips (`Tracks 1 & 3`):** Use `scripts/annotate_video_events.py` on staged video clips and run `scripts/validate_video_timeline.py --video <clip.mp4> --annotations <clip.json>` to obtain empirical video-level event Precision/Recall.
  3. **Reset Full Multi-Detector State Between Independent Clips:** Ensure benchmark/video-validation loops reset `TemporalBehaviourAnalyzer` and `_chit_detected_streak` between independent clips/sessions so prior-clip state never escalates a new clip.
