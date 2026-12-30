"""
Track 1 Helpers & Track 2 Adaptive Detection Unit & Regression Tests:
- Session-separated dataset grouping & dhash clustering (zero split leakage)
- Video annotation CLI parsing & payload validation
- Runtime SceneQualityAnalyzer metrics (luminance, contrast, blur, object_scale), bounded confidence & min-area, conditional CLAHE
- Occlusion-aware overlap NMS preserving co-occurring phone + book + exam_chit
- Resolution of Phase I false-positive negative examples
"""

import os
import cv2
import numpy as np

from backend.detection.base import DetectionResult
from backend.detection.scene_analyzer import SceneQualityAnalyzer
from backend.detection.yolo26_detector import (
    YOLO26Detector,
    YOLOv8Detector,
    apply_nms_suppression,
)
from scripts.annotate_video_events import parse_cli_event_spec, validate_annotations_payload
from scripts.version_session_dataset import (
    cluster_sessions_by_dhash,
    infer_session_key,
    split_session_clusters,
)


def test_session_separated_dataset_split_prevents_leakage():
    assert infer_session_key("sess01_f0001.jpg") == "sess01"
    assert infer_session_key("sess01_f0002.jpg") == "sess01"

    records = [
        {"filename": "sess01_f0001.jpg", "session_key": "sess01", "dhash": 0b10101010, "is_positive": True, "class_ids": [1]},
        {"filename": "sess01_f0002.jpg", "session_key": "sess01", "dhash": 0b10101011, "is_positive": True, "class_ids": [1]},
        {"filename": "sess02_f0001.jpg", "session_key": "sess02", "dhash": 0b00001111, "is_positive": False, "class_ids": []},
        {"filename": "sess03_f0001.jpg", "session_key": "sess03", "dhash": 0b11110000, "is_positive": True, "class_ids": [2]},
        {"filename": "dist04_pen.jpg", "session_key": "dist04_pen", "dhash": 0b01010101, "is_positive": False, "class_ids": []},
    ]
    clusters = cluster_sessions_by_dhash(records, max_hamming=2)
    splits = split_session_clusters(clusters)

    sess01_splits = {
        s for s, recs in splits.items() for r in recs if r["session_key"] == "sess01"
    }
    assert len(sess01_splits) == 1
    assert sum(len(v) for v in splits.values()) == len(records)


def test_video_annotation_helper_validation():
    spec = parse_cli_event_spec("gaze_deviation:4.5:8.0:looking right")
    assert spec["event_type"] == "GAZE_DEVIATION"
    assert spec["start_time"] == 4.5
    assert spec["end_time"] == 8.0

    valid = validate_annotations_payload([spec], fps=30.0)
    assert valid["valid"] is True
    assert valid["event_count"] == 1
    assert valid["events"][0]["duration"] == 3.5

    invalid = validate_annotations_payload([{"event_type": "UNKNOWN_EVT", "start_time": 5.0, "end_time": 2.0}])
    assert invalid["valid"] is False
    assert len(invalid["errors"]) == 1


def test_scene_analyzer_bounds_and_conditional_clahe():
    analyzer = SceneQualityAnalyzer(
        {
            "enabled": True,
            "low_light_threshold": 85.0,
            "low_contrast_threshold": 36.0,
            "max_conf_delta": 0.06,
            "conf_floor": 0.20,
            "conf_ceil": 0.75,
            "phone_min_area_floor": 450.0,
        },
        base_thresholds={"phone_conf": 0.28, "book_conf": 0.28, "phone_min_area": 1200.0},
    )

    # 1. Dim low-contrast image -> must enable CLAHE and relax phone_conf within [-0.06]
    dim_frame = np.full((480, 640, 3), 25, dtype=np.uint8)
    p_dim = analyzer.analyze(dim_frame)
    assert p_dim.lighting_condition == "dim"
    assert p_dim.use_clahe is True
    assert 0.22 <= p_dim.phone_conf <= 0.28
    assert p_dim.lab_L_min < 145

    # 2. Well-lit high-contrast normal frame -> skips CLAHE for CPU speed
    norm_frame = np.full((480, 640, 3), 175, dtype=np.uint8)
    cv2.rectangle(norm_frame, (40, 40), (300, 440), (35, 35, 35), -1)
    cv2.rectangle(norm_frame, (340, 60), (590, 420), (225, 225, 225), -1)
    p_norm = analyzer.analyze(norm_frame)
    assert p_norm.lighting_condition == "normal"
    assert p_norm.use_clahe is False

    # 3. Far-away candidate scale -> scales min_area cleanly without breaking floor 450
    far_person = [[260.0, 180.0, 360.0, 330.0]]  # small area on 640x480
    p_far = analyzer.analyze(norm_frame, person_boxes=far_person)
    assert 450.0 <= p_far.phone_min_area < 1200.0
    assert len(analyzer.param_history) == 3


def test_occlusion_aware_nms_preserves_cooccurring_phone_and_book():
    phone = DetectionResult(box=[180.0, 200.0, 250.0, 320.0], confidence=0.88, class_id=67, class_name="cell phone")  # area=8400
    book = DetectionResult(box=[140.0, 180.0, 360.0, 380.0], confidence=0.82, class_id=73, class_name="book")  # area=44000, IoU~0.19
    duplicate_book = DetectionResult(box=[142.0, 182.0, 358.0, 378.0], confidence=0.65, class_id=73, class_name="book")

    legacy_out = apply_nms_suppression([phone, book, duplicate_book], iou_threshold=0.28, occlusion_aware=False)
    assert [d.class_name for d in legacy_out] == ["cell phone"]

    adap_out = apply_nms_suppression([phone, book, duplicate_book], iou_threshold=0.28, occlusion_aware=True)
    kept_names = [d.class_name for d in adap_out]
    assert "cell phone" in kept_names
    assert kept_names.count("book") == 1  # Co-occurring book preserved; duplicate dropped


def test_legacy_detector_name_is_backward_compatible():
    assert YOLO26Detector is YOLOv8Detector


def test_missing_custom_checkpoint_fails_explicitly():
    import pytest

    with pytest.raises(FileNotFoundError, match="Configured YOLOv8 checkpoint does not exist"):
        YOLOv8Detector({"model_path": "missing-phase2-checkpoint.pt"})


def test_unreadable_custom_checkpoint_fails_without_generic_fallback(tmp_path, monkeypatch):
    import pytest
    import ultralytics

    custom_weights = tmp_path / "best.pt"
    custom_weights.write_bytes(b"not-a-model")

    def fail_load(_path):
        raise ValueError("invalid checkpoint")

    monkeypatch.setattr(ultralytics, "YOLO", fail_load)
    with pytest.raises(RuntimeError, match="Failed to load configured YOLOv8 checkpoint"):
        YOLOv8Detector({"model_path": str(custom_weights)})


def test_robust_engine_missing_checkpoint_fails_explicitly():
    import pytest
    from robust_detector import EviGuardRobustEngine

    with pytest.raises(FileNotFoundError, match="will not substitute generic yolov8n.pt"):
        EviGuardRobustEngine(model_path="missing-phase2-checkpoint.pt")


def test_robust_engine_unreadable_checkpoint_fails_without_generic_fallback(tmp_path, monkeypatch):
    import pytest
    import robust_detector

    custom_weights = tmp_path / "best.pt"
    custom_weights.write_bytes(b"not-a-model")

    def fail_load(_path):
        raise ValueError("invalid checkpoint")

    monkeypatch.setattr(robust_detector, "YOLO", fail_load)
    with pytest.raises(RuntimeError, match="Failed to load required YOLOv8 checkpoint"):
        robust_detector.EviGuardRobustEngine(model_path=str(custom_weights))


def test_robust_engine_scene_switch_clears_stale_cache():
    """Verify EviGuardRobustEngine scene-switch guard clears cached detections between unrelated frames."""
    from robust_detector import EviGuardRobustEngine

    engine = EviGuardRobustEngine(model_path="yolov8n.pt", adaptive_config={"enabled": True, "occlusion_aware_nms": True})
    # Frame 1 sets cached detection on odd/even cycle
    dark_frame = np.full((480, 640, 3), 20, dtype=np.uint8)
    bright_frame = np.full((480, 640, 3), 220, dtype=np.uint8)

    engine.process(dark_frame)
    # Seed a stale cached detection as if prior frame triggered on frame_count % 2 == 0
    engine.cached_detections = [{"label": "VIOLATION", "box": (10, 10, 50, 50), "conf": 0.9, "secondary_tag": "phone"}]
    # Next frame has a drastic scene switch -> stale cache must be cleared before evaluation
    viols, _ = engine.process(bright_frame)
    assert viols == []

