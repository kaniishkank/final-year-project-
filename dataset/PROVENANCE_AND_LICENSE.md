# EviGuard Phase II — Dataset Provenance, Consent & Licence Registry

> **Policy (Track 1 Scope Control):** Keep target classes locked to `data.yaml` (`exam_chit`, `cell_phone`, `book`) unless explicitly approved. Physical distractors (pens, calculators, bottles, eyeglasses, resting hands) must be included as **background/negative examples** (empty `.txt` label files). Do not record actual unconsented exams or identifiable external students without documented college/IRB approval.

---

## 1. Ethics & Consent Checklist
- [ ] Written permission obtained from department / exam-cell / college facility prior to staged captures (`[INSERT REF / DATE]`).
- [ ] Informed consent collected from all staged participants (right to withdraw prior to dataset freeze).
- [ ] No real live examinations or non-consenting bystanders recorded.
- [ ] Third-party public images verified for license compatibility, original URL, and label mapping before merging.

---

## 2. Dataset Version & Source Summary
| Version Tag | Date | Unique Images | Train / Val / Test | Capture Conditions Covered | Notes |
|---|---|---:|---|---|---|
| `v1.0-phase1` | 2026-12-07 | 287 | 201 / 43 / 43 | `exam_domain` (50), `composited_sample` (148), `bg_neg` (88), `real_webcam` (1) | Phase I baseline (`phase1-baseline`) |
| `v2.0-phase2` | `[YYYY-MM-DD]` | `[TBD]` | `[TBD]` | Added normal/dim/backlit, angled, occlusion, physical distractors | Session-separated via `scripts/version_session_dataset.py` |

---

## 3. Capture & External Source Log
Record every staged capture session or external dataset batch in `dataset/PROVENANCE_LOG_TEMPLATE.csv` (or copy into `dataset/provenance_log.csv`).

| Column | Description |
|---|---|
| `source_id` | Unique batch/session ID (must match filename prefix used by `version_session_dataset.py`, e.g., `sess01`) |
| `source_type` | `staged_exam_image`, `physical_distractor_negative`, `staged_video_clip`, or `public_dataset` |
| `lighting_condition` | `normal`, `dim`, `backlit_glare`, or `mixed` |
| `camera_angle` | `eye_level`, `elevated_laptop`, `side_angle`, etc. |
| `occlusion_present` | `none`, `partial_hand`, `partial_desk`, etc. |
| `target_classes_or_distractors` | `cell_phone`, `book`, `exam_chit`, or distractor list (`pen, calculator, bottle`) |
| `consent_ref_or_url` | Signed participant/facility approval ID or exact public source URL |
| `license` | `Internal Academic (KPR IET Team 29 - Consented)` or exact SPDX license (e.g. `CC-BY-4.0`) |
| `split_assigned` | `train`, `val`, `test`, or `eval_video_only` |
