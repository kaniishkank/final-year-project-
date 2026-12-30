# EviGuard Phase II Evaluation Report

**Last verified:** 2026-12-30
**Detector:** YOLOv8n
**Fixed-split results:** `scripts/phase2_detector_evaluation.json`
**Integrated results:** `scripts/phase1_vs_phase2_results.json`
**Calibration hold-out status:** `scripts/calibration_holdout_results.json`

## Checkpoint and dataset provenance

The supplied checkpoint is `models/phase2_yolov8n/weights/best.pt`,
SHA-256:
`a9b3914fb37024c0f52f494897b401db6891960041f95254c0d58a87a58dc1ff`.
Its embedded training metadata reports 40 epochs, `imgsz=416`, batch 32,
AdamW, seed 0, 8 workers, no RAM cache, and mosaic closing at epoch 10.
`models/phase2_yolov8n/args.yaml` and `train_eviguard_yolov8.py` now describe
the corresponding local recipe with workspace-relative paths.

The checkpoint itself records `data=eviguard_ds/data.yaml`; that path is not
present in this workspace. The evaluation below uses the local v2 test split,
but equivalence between the Colab training data and the local manifest cannot
be verified. The checkpoint's training/test separation therefore is not
independently proven. The checked-in `results.csv` and training plots are from
the prior local short run, not verified training history for this checkpoint.

Evaluation used dataset `v2.0-phase2`, digest `f9da0acc005f`, with 302 images:
212 train, 45 validation, and 45 fixed test images containing 59 labeled
instances (21 `exam_chit`, 22 `cell_phone`, 16 `book`). Metrics are specific
to this small held-out set and synthetic transforms; they are not population
estimates.

## Fixed 45-image test results

Ultralytics validation metrics at `imgsz=416`:

| Condition | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Normal | 0.926127 | 0.777743 | 0.833623 | 0.722545 |
| Dim (intensity × 0.42) | 0.949017 | 0.810098 | 0.876238 | 0.739934 |
| Low contrast (contrast × 0.35 around intensity 115) | 0.924671 | 0.810118 | 0.842287 | 0.689377 |
| Bright glare (intensity × 0.85 + 85) | 0.965922 | 0.695683 | 0.759770 | 0.684522 |
| Synthetic 25% object-box occlusion | 0.237976 | 0.528442 | 0.313702 | 0.118914 |

Adaptive-detector confusion counts at IoU 0.45 (TP / FP / FN) were normal
44/13/15, dim 41/4/18, low contrast 43/5/16, bright glare 47/13/12, and
synthetic occlusion 13/65/46. The occlusion result is a major weakness; the
synthetic occlusion protocol is a controlled stress test, not naturally
occurring occlusion.

The generic COCO `yolov8n.pt` reference produced 0 TP, 0 FP, and 59 FN for
these custom classes. The Phase I `best.pt` is unavailable, so no valid Phase I
false-positive reduction percentage can be calculated. A zero-FP generic
reference that misses every target is not a meaningful Phase I comparison.

## CPU runtime and integrated pipeline

Raw detector inference on 45 640×480 images at `imgsz=416`, three runs:
**6.6616 FPS** (SD 1.2640), **154.2199 ms/frame** (SD 32.4912).

End-to-end pipeline evaluation over 45 images, three runs:
**2.54 FPS** (SD 0.88), **437.02 ms/frame** (SD 188.78), 59.0 seconds total.
The evaluation explicitly disabled candidate-presence tracking for still
images. Across nine empty-label negative frames, **zero `FACE_ABSENT` alerts**
were emitted, so the static-image false alert is fixed without changing the
default live/video behavior. However, **three of those nine frames still
triggered unauthorized-material alerts**; static object false positives
remain.

## Video and calibration checks

Three stock video clips (1,807 frames; only two labeled ground-truth events)
yielded 1 TP, 18 FP, and 1 FN overall (precision 0.0526, recall 0.5, F1
0.0952). Object-event-only results were 1 TP, 9 FP, 1 FN (precision 0.10,
recall 0.5, F1 0.1667). The phone event was missed. This sample is too small
for a general performance claim.

The integrated Track 4 smoke check used synthetic FALSE_POSITIVE records:
the `unauthorized_notes` weight changed 90→63, the corresponding risk score
changed 90→63, reset returned it to 90, and two audit snapshots were created.
The phone category was skipped below its five-verdict minimum. This verifies a
code path only; it is not calibration-quality evidence.

The separate hold-out harness records
`NOT_RUN_INSUFFICIENT_REAL_HOLDOUT_DATA`; no independent, genuinely labeled
proctor-verdict calibration/hold-out records exist in the repository. No
before/after hold-out performance claim is supported.

## Phase I comparison and remaining readiness blockers

- No Phase I `best.pt` exists in the `phase1-baseline` tag or
  `backups/phase1_baseline/`. The archived Phase I JSON is not a checkpoint
  comparison, and generic COCO weights must not be presented as Phase I.
- The Colab checkpoint's embedded dataset path is unavailable locally, so its
  claimed training relationship to the v2 manifest and absence of test leakage
  are unverified.
- The 25% occlusion evaluation has high false positives; three of nine
  static negative frames still trigger unauthorized-material alerts.
- The three-clip video sample has two GT events and substantial false alarms.
- Real independent calibration verdicts are missing.
- The dataset provenance log records the internal consent claim as
  owner-reported, not independently verified. Institutional approval,
  ethics/exemption, consent, data-retention, reviewer sign-off, and the public
  media human-imagery/license review still require actual records. A blanket
  "zero external PII" claim is not supported by the logged public media.
- Prior-run training curves remain in the repository and must not be
  attributed to the supplied checkpoint.
- The final full regression run is not green: **53 passed, 1 failed** at
  `test_pipeline_performance_benchmarks` (1.8 FPS vs. its 5 FPS CPU target;
  amortized YOLO time 473.37 ms). That test constructs a detector without a
  custom `model_path`, so it benchmarks generic `yolov8n.pt`, not this Phase II
  checkpoint. The isolated benchmark passed once, so the measurement is
  variable, but the separate integrated Phase II result of 2.54 FPS is also
  below the same target.

The obsolete Phase I `.tex` draft remains deleted. No conference paper was
written or updated as part of this verification. **Phase II is not 100%
complete or ready for a final research claim/tag** until the evidence gaps and
false-positive/performance issues above are resolved and the full test suite is
consistently green.
