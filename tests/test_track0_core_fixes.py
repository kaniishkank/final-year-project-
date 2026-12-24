"""Unit tests for Track 0 core fixes: RiskEngine calibrated weights, pipeline runtime sync, and non-destructive config merge."""

from backend.detection.base import DetectionResult
from backend.pose.pose_gaze import PoseGazeResult
from backend.scoring.risk_engine import RiskEngine


def _neutral_pose() -> PoseGazeResult:
    return PoseGazeResult(
        face_detected=True,
        face_count=1,
        yaw=0.0,
        pitch=0.0,
        roll=0.0,
        gaze_direction="CENTER (FOCUSED)",
        is_looking_away=False,
        is_absent=False,
        absence_frames=0,
    )


def test_risk_engine_honors_calibrated_weights_without_hardcoded_95():
    engine = RiskEngine({"weights": {"cell_phone": 72.0, "unauthorized_notes": 68.0}})

    unauth_phone = DetectionResult(
        box=[100.0, 120.0, 170.0, 250.0],
        confidence=0.90,
        class_id=67,
        class_name="unauthorized_exam_material",
    )
    setattr(unauth_phone, "secondary_tag", "phone")

    res_phone = engine.evaluate([unauth_phone], _neutral_pose(), person_count=1, student_id=11)
    assert res_phone.raw_score == 72.0
    assert res_phone.smoothed_score == 72.0
    assert res_phone.violation_factors["cell_phone"] == 72.0

    unauth_book = DetectionResult(
        box=[200.0, 220.0, 340.0, 380.0],
        confidence=0.88,
        class_id=73,
        class_name="unauthorized_exam_material",
    )
    setattr(unauth_book, "secondary_tag", "book")

    res_book = engine.evaluate([unauth_book], _neutral_pose(), person_count=1, student_id=12)
    assert res_book.raw_score == 68.0
    assert res_book.smoothed_score == 68.0
    assert res_book.violation_factors["unauthorized_notes"] == 68.0


def test_risk_engine_update_and_reset_weights():
    engine = RiskEngine({"weights": {"cell_phone": 95.0, "gaze_deviation": 35.0}})
    assert engine.get_weights()["cell_phone"] == 95.0

    engine.update_weights({"cell_phone": 78.0, "gaze_deviation": 28.0})
    assert engine.get_weights()["cell_phone"] == 78.0
    assert engine.get_weights()["gaze_deviation"] == 28.0

    engine.reset_weights()
    assert engine.get_weights()["cell_phone"] == 95.0
    assert engine.get_weights()["gaze_deviation"] == 35.0
