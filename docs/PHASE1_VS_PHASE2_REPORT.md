# EviGuard Phase II — Integrated Phase I vs. Phase II Evaluation Report

**Repository Branch:** `phase2-development` (Phase II refreshed evaluation vs. frozen `phase1-baseline` tag `2704adf2c6`)  
**Evaluation Date:** `2026-12-29`  
**Unified Evaluation Script:** `scripts/evaluate_phase1_vs_phase2.py`  
**Structured Results JSON:** `scripts/phase1_vs_phase2_results.json` & `scripts/phase2_heldout_eval_results.json`

---

## 1. Test Hardware & Benchmark Environment
All controlled comparisons were executed on identical local CPU hardware and the session-separated `v2.0-phase2` split (`dataset/test`, `45` unique images: `36` positive frames containing `59` annotated objects [`21 exam_chit`, `22 cell_phone`, `16 book`], plus `9` negative/distractor frames):

| Parameter | Specification |
|---|---|
| Operating System | Windows-11-10.0.26300-SP0 |
| Processor | Intel64 Family 6 Model 140 Stepping 1 (11th Gen Intel Core i5-1135G7 @ 2.40GHz, `8` logical CPU cores) |
| Memory | `7.73 GB` RAM |
| Python Runtime | `3.14.3` |
| Detector Architecture | **YOLOv8n** (strictly preserved across Phase I and Phase II: `yolov8n.pt` + fine-tuned `models/phase2_yolov8n/weights/best.pt`) |
| Frame Resolution & Sampling Rate | `640×480` (`imgsz=416` generic / `imgsz=320` robust engine), `inference_stride = 1` (scene-switch guard active on static frames) |

---

## 2. Dataset Refresh & Third-Party Media Attribution (`v2.0-phase2`)
* **Dataset Versioning (`scripts/version_session_dataset.py`):** Materialized `v2.0-phase2` (`dataset/split_manifest_v2.json`, `dataset_digest: f9da0acc005f`, `0` perceptual-hash duplicates, `0` label warnings) across **`302` unique images**:
  * **Train:** `212` images (`125` positive, `87` negative)
  * **Validation:** `45` images (`37` positive, `8` negative)
  * **Test:** `45` images (`36` positive [`59` object instances], `9` negative/distractor frames)
* **Annotation Audit Fix (`bg_neg_train_035.jpg`):** Inspected `bg_neg_train_035.jpg`, verified the unlabelled smartphone at `[42.2, 322.3, 202.0, 639.4]`, and updated `bg_neg_train_035.txt` to class `1` (`cell_phone`: `1 0.190773 0.751307 0.24961 0.495561`). In `v2.0-phase2`, `bg_neg_train_019/020/035` are assigned to `train`.
* **Public Third-Party Sources (`dataset/PROVENANCE_LOG_TEMPLATE.csv`):**
  * **Unsplash Royalty-Free Distractor Photos (`15` images):** Added to `dataset/raw_staged/distractors/` (`public_third_party_negative_sample`, zero-object desk scenes with pens, bottles, notebooks, eyeglasses, and hands), split `9 train / 3 val / 3 test`.
  * **Pexels Royalty-Free Desk Video Clips (`3` `.mp4` files):** Added to `dataset/raw_staged/videos/` (`public_third_party_video_sample`: `phone_desk.mp4`, `book_notes_desk.mp4`, `clean_distractor_desk.mp4`) with ground-truth event JSONs (`*_annotations.json`).

---

## 3. Executive Architecture & Held-Out YOLOv8n Evaluation (Phase I → Phase II)

| Track | Phase I Baseline (`phase1-baseline`) | Phase II Implementation (`phase2-development`) | Verification Status |
|---|---|---|---|
| **Track 0** | Unbranched `main` (`2704adf`), no baseline backup bundle, bare `pytest` failed on `scratch/` | Tagged `phase1-baseline`, created `phase2-development`, archived weights/configs/`pip freeze`, added `pytest.ini`, removed destructive `config.yaml` overwrite & hardcoded `95.0` override | Complete & Verified |
| **Track 1** | Static 287-image dataset (`201/43/43`); 0 labelled video clips; `bg_neg_train_035` unlabelled | Versioned `v2.0-phase2` (`302` images: `212/45/45`), fixed `bg_neg_train_035.txt`, added `15` Unsplash distractor images & `3` Pexels annotated clips, documented provenance in `PROVENANCE_LOG_TEMPLATE.csv` | Complete & Materialized (pending optional webcam teammate clips) |
| **Track 2** | Static thresholds (`enable_clahe: false`, rigid low-IoU phone suppression); Phase I `best.pt` | Fine-tuned `models/phase2_yolov8n/weights/best.pt` (`40` epochs, `imgsz=416`), added `SceneQualityAnalyzer`, bounded adaptive thresholds, conditional CLAHE, scene-switch cache guard, and occlusion-aware overlap NMS | Complete & Evaluated |
| **Track 3** | Single-session `RiskMetricLog` curves; no discrete episodes or repeat escalation | Added `BehaviouralEvent` (`student_id` + `track_id`), `TemporalBehaviourAnalyzer`, cross-session queries, bounded sliding-window escalation (`max +25.0`), Dashboard Tab 3 timeline UI, and Pexels video validation | Complete & Empirically Audited (exposed Pexels failure modes below) |
| **Track 4** | Passively saved `proctor_verdict` in SQLite; manual partial YAML sliders | Added verdict aggregation (`CONFIRMED`/`FALSE_POSITIVE`/`DISMISSED`), `min_verdicts = 5`, `±30%` clamping (`[15.0, 100.0]`), `CalibrationSnapshot` audit log, live hot-reload, and Dashboard Tab 4 controls | Complete & Verified (`DB singleton bug fixed`) |

### Held-Out YOLOv8n Fine-Tuning Metrics (`models/phase2_yolov8n/weights/best.pt`)
Fine-tuned on `v2.0-phase2` for `40` epochs at `imgsz=416` (`seed=42`, `1.041 hours` on Intel i5-1135G7 CPU) and activated at `config.yaml` line 19 (keeping Phase I root `best.pt` untouched):

| Split / Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| **Phase I `best.pt` (`v1` Test, 43 imgs)** | `0.9893` | `1.0000` | `0.9950` | `0.9368` |
| **Phase II `best.pt` (`v2` Val, 45 imgs, 47 inst)** | `0.9951` | `1.0000` | `0.9950` | `0.9933` |
| **Phase II `best.pt` (`v2` Test, 45 imgs, 59 inst)** | **`0.9942`** | `0.9841` | `0.9944` | **`0.9740`** |
| — `exam_chit` (`test`, 21 inst) | `0.9890` | `0.9524` | `0.9932` | `0.9561` |
| — `cell_phone` (`test`, 22 inst) | `0.9960` | `1.0000` | `0.9950` | `0.9782` |
| — `book` (`test`, 16 inst) | `0.9975` | `1.0000` | `0.9950` | `0.9878` |

---

## 4. Detection Performance Across Lighting Regimes (Track 2)
Evaluated `YOLO26Detector` across `dataset/test` (`45` images, `59` instances) comparing Phase I static `best.pt` vs. Phase II adaptive `models/phase2_yolov8n/weights/best.pt` under unmodified (`normal`) and synthetic perturbations (`dim`, `low_contrast`, `bright_glare`):

| Condition (`45` images, `59` GT inst) | Phase I Static (`best.pt`) P / R (TP / FP / FN) | Phase II Adaptive (`phase2_yolov8n`) P / R (TP / FP / FN) | Conditional CLAHE Activation |
|---|---|---|---|
| **Normal** | `1.0000` / `0.9153` (`54 / 0 / 5`) | `1.0000` / **`0.9492`** (`56 / 0 / 3`) | `75.6%` |
| **Dim** | `1.0000` / `0.8983` (`53 / 0 / 6`) | `1.0000` / **`0.9492`** (`56 / 0 / 3`) | `100.0%` |
| **Low Contrast** | `1.0000` / `0.9153` (`54 / 0 / 5`) | `0.9821` / **`0.9322`** (`55 / 1 / 4`) | `100.0%` |
| **Bright Glare** | `1.0000` / `0.9153` (`54 / 0 / 5`) | `0.9825` / **`0.9492`** (`56 / 1 / 3`) | `75.6%` |

**Key Findings:**
* Phase II raised recall on the `v2` test set across every regime (`+3.39%` in `normal` and `bright_glare`, **`+5.09%`** in `dim`, and `+1.69%` in `low_contrast`), while keeping `normal` and `dim` object precision at `1.0000`.
* Under heavy synthetic contrast/glare perturbations (`low_contrast`, `bright_glare`), lower adaptive confidence allowed `1` false-positive object box (`P = 0.9821` and `0.9825`).

---

## 5. False-Positive & Dataset Audit Comparison
* **Track 0 Audited Images (`bg_neg_train_019`, `020`, `035`):**
  * `bg_neg_train_019.jpg`: Phase I stale cache logged `95.0` (`UNAUTHORIZED EXAM MATERIAL`); clean Phase II run outputs **`43.0`** (`HEAD_TURN (LEFT)`).
  * `bg_neg_train_020.jpg`: Phase I stale cache logged `95.0` (`UNAUTHORIZED EXAM MATERIAL`); clean Phase II run outputs **`65.0`** (`FLAG: FINGER SIGNALLING`).
  * `bg_neg_train_035.jpg`: Corrected missing label to class `1` (`cell_phone`; COCO `conf = 0.88`, pipeline score `65.0`).
* **Held-Out Negative & Distractor Frames (`9` images in `dataset/test`):** Including the `3` Unsplash desk distractor frames (`dis_*`), **`0`** unauthorized-material false positives (`phone`/`book`/`chit`) occurred (`unauthorized_material_fps_count = 0`). Empty-chair/faces-out distractor frames appropriately triggered `FACE_ABSENT` in full behavioural mode.

---

## 6. End-to-End `EviGuardPipeline` Throughput & Latency
Measured across `3` passes × `45` images (`135` total frames, `640×480`, `inference_stride = 1`):

| Configuration | Mean FPS ± SD | Mean Latency ± SD (ms/frame) | Per-Run FPS |
|---|---|---|---|
| **Phase I Baseline** (`backups/phase1_baseline/pipeline_baseline.json`) | `6.08 ± 3.65 FPS` | `205.30 ± 105.77 ms` | `[3.23, 4.80, 10.19]` |
| **Phase II Integrated** (`models/phase2_yolov8n/weights/best.pt`, `35.88 s` total) | `3.80 ± 0.43 FPS` | `265.77 ± 31.44 ms` | `[3.92, 4.15, 3.32]` |

**Interpretation:** Phase II intentionally invalidates cached detections whenever `mean_diff > 28.0` on non-contiguous static test images (preventing cross-scene bleed) and runs `YOLO26Detector` + `EviGuardRobustEngine` + MediaPipe Face/Pose/Hands on every test image on CPU, trading raw single-image benchmark speed for scene-switch isolation and predictable variance (`±0.43 FPS` vs. `±3.65 FPS`).

---

## 7. Track 3 Video Timeline Validation (`3` Pexels Clips, `1,807` Frames) & Track 4 Calibration

### Track 3 Empirical Video Results (`scripts/validate_video_timeline.py`)
Evaluated end-to-end (`robust_engine` + `detector` merged) on `3` third-party Pexels desk clips (small-sample caveat: `total_gt = 2` ground-truth violation episodes across `3` clips):

| Clip (`dataset/raw_staged/videos/`) | Frames / FPS / Duration | Ground-Truth Event | All-Events P / R / F1 (`TP/FP/FN`) | Object-Only P / R / F1 (`TP/FP/FN`) |
|---|---|---|---|---|
| `book_notes_desk.mp4` | `587` / `25.0` / `23.48 s` | `UNAUTHORIZED_NOTES` (`0.0–23.48 s`) | `0.0909 / 1.0000 / 0.1667` (`1/10/0`) | `0.1667 / 1.0000 / 0.2857` (`1/5/0`) |
| `clean_distractor_desk.mp4` | `541` / `25.0` / `21.64 s` | None (`0` events) | `0.0000 / 0.0000 / 0.0000` (`0/6/0`) | `0.0000 / 0.0000 / 0.0000` (`0/4/0`) |
| `phone_desk.mp4` | `679` / `50.0` / `13.58 s` | `PHONE_DETECTED` (`0.0–13.58 s`) | `0.0000 / 0.0000 / 0.0000` (`0/3/1`) | `0.0000 / 0.0000 / 0.0000` (`0/1/1`) |
| **Aggregate (`3` clips)** | **`1,807` frames** | **`2` GT intervals** | **`0.0500 / 0.5000 / 0.0909`** (`1/19/1`) | **`0.0909 / 0.5000 / 0.1538`** (`1/10/1`) |

**Documented Phase II Video Failure Modes (Transparent Engineering Findings):**
1. **`phone_desk.mp4` Class Misattribution (`FN=1` `PHONE_DETECTED`, `FP=1` `UNAUTHORIZED_NOTES`):** A bright white/illuminated smartphone screen held close-up in hand triggered `EviGuardRobustEngine`'s HSV/LAB white paper-chit rule (`UNAUTHORIZED_NOTES`, `0.02–10.60 s`) instead of registering as `PHONE_DETECTED`, demonstrating that over-shoulder close-up smartphone glare overlaps with paper-chit luminance features.
2. **Episode Fragmentation in `book_notes_desk.mp4`:** While book reading was recalled (`R = 1.0000`), page-turn motion gaps exceeding `gap_tolerance_seconds = 1.0` split one continuous `23.48 s` reading session into `6` separate `UNAUTHORIZED_NOTES` episodes (`0.08–0.96 s`, `2.40 s`, `4.84–6.64 s`, `9.84–18.40 s`, `20.96 s`, `22.00–23.44 s`), inflating object FPs (`5`).
3. **Glare & Framing Effects (`clean_distractor_desk.mp4`):** Zero false phone detections occurred, though notebook/desk glare caused `4` transient `0.00–0.20 s` `UNAUTHORIZED_NOTES` spikes; furthermore, overhead/close-up Pexels stock angles omit the student's face and show close-up hands, triggering `FACE_ABSENT` and `HAND_SIGNALLING` continuously unlike front-facing webcam proctoring footage.

### Track 4 Closed-Loop Calibration Verification
After fixing `DatabaseManager.get_instance(db_url)` in `backend/db/models.py` so temporary DB URLs do not leak into `data/eviguard.db`:
* Seeded `5 FALSE_POSITIVE` + `1 DISMISSED` + `2 PENDING` verdicts for `UNAUTHORIZED_NOTES` (`baseline = 90.0`) and `3 CONFIRMED` for `PHONE_DETECTED` (`95.0`).
* `cell_phone` remained `SKIPPED (< 5 evaluable verdicts)`.
* `unauthorized_notes` clamped cleanly at `-30%` (**`90.0 → 63.0`**), hot-reloaded live `RiskEngine` risk output (`90.0 → 63.0`), and `RESET` restored `90.0` while recording `2` `CalibrationSnapshot` audit rows (`APPLY`, `RESET`).

---

## 8. Regression Suite & Open Limitations
* **Automated Regression Suite (`python -m pytest -q`):** `45 passed` (zero failures, zero skipped).
* **Key Remaining Limitations:**
  1. **Stock Media Domain Shift:** The `15` Unsplash distractors and `3` Pexels videos provide clean royalty-free evaluation data, but differ in camera elevation (overhead/macro) from front-facing webcam exam posture; real consented front-facing webcam clips remain beneficial before journal/conference camera-ready submission.
  2. **Smartphone Screen vs. Paper Chit Disambiguation & Debounce Gap Tuning:** Future threshold tuning should exempt bright glowing rectangular hand regions from white LAB chit alerts and increase object episode `gap_tolerance_seconds` beyond `1.0 s` to tolerate page turns.
