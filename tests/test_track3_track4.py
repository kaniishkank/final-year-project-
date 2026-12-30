"""
Track 3 & Track 4 Regression Tests:
- Discrete BehaviouralEvent episode debouncing & merging
- Cross-session candidate queries (student_id == ExamSession.candidate_id) + session_id filtering
- Repeat-event sliding window, co-occurrence detection, bounded escalation, single-gaze != cheating
- Verdict aggregation (CONFIRMED / FALSE_POSITIVE / DISMISSED / PENDING), min_verdicts=5 guard
- Bounded weight clamping (+/-30% baseline, floor 15.0, ceil 100.0)
- Live hot-reload into RiskEngine / ReasonGenerator / config.yaml, CalibrationSnapshot persistence & reset
- Event-level video timeline validator precision/recall
"""

import os
import shutil
import pytest
import yaml

from backend.db.models import DatabaseManager
from backend.detection.base import DetectionResult
from backend.explainability.reason_generator import ReasonGenerator
from backend.pipeline import EviGuardPipeline
from backend.pose.pose_gaze import PoseGazeResult
from backend.scoring.calibration import VerdictCalibrator
from backend.scoring.risk_engine import RiskEngine
from backend.scoring.temporal_analyzer import TemporalBehaviourAnalyzer
from scripts.validate_video_timeline import evaluate_event_timeline


def test_episode_debounce_and_merge():
    analyzer = TemporalBehaviourAnalyzer({
        "min_confirm_frames": 2,
        "gap_tolerance_seconds": 1.0,
        "window_seconds": 300.0,
    })

    # 1. Single-frame noisy gaze flicker should NOT emit a discrete episode
    analyzer.update("CAND-1", "S1", 1, {"GAZE_DEVIATION": {"confidence": 0.85, "risk_contribution": 35.0}}, timestamp=10.0)
    res_gap = analyzer.update("CAND-1", "S1", 1, {}, timestamp=11.5)
    assert res_gap["closed_episodes"] == []

    # 2. Multi-frame sustained gaze should merge into ONE episode with duration
    analyzer.update("CAND-1", "S1", 1, {"GAZE_DEVIATION": {"confidence": 0.80, "risk_contribution": 35.0}}, timestamp=20.0)
    analyzer.update("CAND-1", "S1", 1, {"GAZE_DEVIATION": {"confidence": 0.90, "risk_contribution": 35.0}}, timestamp=20.6)
    analyzer.update("CAND-1", "S1", 1, {"GAZE_DEVIATION": {"confidence": 0.88, "risk_contribution": 35.0}}, timestamp=21.2)
    res_closed = analyzer.update("CAND-1", "S1", 1, {}, timestamp=22.5)

    assert len(res_closed["closed_episodes"]) == 1
    ep = res_closed["closed_episodes"][0]
    assert ep["student_id"] == "CAND-1"
    assert ep["session_id"] == "S1"
    assert ep["event_type"] == "GAZE_DEVIATION"
    assert ep["start_ts"] == 20.0
    assert ep["end_ts"] == 21.2
    assert ep["duration"] == 1.2
    assert ep["confidence"] == 0.9


def test_cross_session_candidate_events_query(tmp_path):
    db = DatabaseManager(f"sqlite:///{tmp_path}/t3_cross.db")
    db.create_session("S_A", "CAND-42", "Alice", "Math")
    db.create_session("S_B", "CAND-42", "Alice", "Physics")
    db.create_session("S_C", "CAND-99", "Bob", "Physics")

    db.log_behavioural_event("CAND-42", "S_A", "GAZE_DEVIATION", start_ts=100.0, end_ts=103.0, track_id=1, confidence=0.86, risk_contribution=35.0)
    db.log_behavioural_event("CAND-99", "S_C", "PHONE_DETECTED", start_ts=150.0, end_ts=152.0, track_id=2, confidence=0.95, risk_contribution=95.0)
    db.log_behavioural_event("CAND-42", "S_B", "HAND_SIGNALLING", start_ts=200.0, end_ts=204.0, track_id=1, confidence=0.88, risk_contribution=65.0, evidence_ref="data/evidence_clips/snap.jpg")

    all_alice = db.get_candidate_events("CAND-42")
    assert len(all_alice) == 2
    assert [e["session_id"] for e in all_alice] == ["S_A", "S_B"]
    assert all(e["student_id"] == "CAND-42" and e["candidate_id"] == "CAND-42" for e in all_alice)
    assert all_alice[1]["evidence_ref"] == "data/evidence_clips/snap.jpg"

    only_sa = db.get_candidate_events("CAND-42", session_id="S_A")
    assert len(only_sa) == 1
    assert only_sa[0]["event_type"] == "GAZE_DEVIATION"


def test_repeat_escalation_bounds_and_single_gaze_not_cheating():
    analyzer = TemporalBehaviourAnalyzer({
        "min_confirm_frames": 2,
        "gap_tolerance_seconds": 1.0,
        "window_seconds": 300.0,
        "repeat_threshold": 3,
        "repeat_step_bonus": 10.0,
        "co_occurrence_bonus": 8.0,
        "max_escalation_bonus": 25.0,
    })
    engine = RiskEngine({"weights": {"gaze_deviation": 35.0}})

    gaze_pose = PoseGazeResult(
        face_detected=True, face_count=1, yaw=22.0, pitch=0.0, roll=0.0,
        gaze_direction="LOOKING RIGHT", is_looking_away=True, is_absent=False, absence_frames=0,
    )

    # Single gaze occurrence must NOT equal cheating
    ctx1 = analyzer.update("CAND-7", "S1", 1, {"GAZE_DEVIATION": {"confidence": 0.85, "risk_contribution": 35.0}}, timestamp=10.0)
    ctx1 = analyzer.update("CAND-7", "S1", 1, {"GAZE_DEVIATION": {"confidence": 0.85, "risk_contribution": 35.0}}, timestamp=10.4)
    assert ctx1["escalation_bonus"] == 0.0
    risk1 = engine.evaluate([], gaze_pose, person_count=1, student_id=1, repeat_context=ctx1)
    assert risk1.risk_level == "MONITOR"
    assert risk1.smoothed_score == 35.0
    assert risk1.is_incident_triggered is False

    # Close episode 1, open & close episode 2, then open episode 3 (+ co-occurring hand signal)
    analyzer.update("CAND-7", "S1", 1, {}, timestamp=12.0)
    analyzer.update("CAND-7", "S1", 1, {"GAZE_DEVIATION": {"confidence": 0.85, "risk_contribution": 35.0}}, timestamp=20.0)
    analyzer.update("CAND-7", "S1", 1, {"GAZE_DEVIATION": {"confidence": 0.85, "risk_contribution": 35.0}}, timestamp=20.4)
    analyzer.update("CAND-7", "S1", 1, {}, timestamp=22.0)
    ctx3 = analyzer.update("CAND-7", "S1", 1, {"GAZE_DEVIATION": {"confidence": 0.85, "risk_contribution": 35.0}}, timestamp=30.0)
    ctx3 = analyzer.update("CAND-7", "S1", 1, {
        "GAZE_DEVIATION": {"confidence": 0.85, "risk_contribution": 35.0},
        "HAND_SIGNALLING": {"confidence": 0.88, "risk_contribution": 65.0},
    }, timestamp=30.4)
    assert ctx3["repeat_counts"]["GAZE_DEVIATION"] == 3
    assert 0.0 < ctx3["escalation_bonus"] <= 25.0

    # Verify global ceiling clamping at 100.0 even under max escalation
    risk3 = engine.evaluate(
        [DetectionResult(box=[10, 10, 70, 140], confidence=0.9, class_id=67, class_name="cell phone")],
        gaze_pose, person_count=1, student_id=2, repeat_context={"escalation_bonus": 25.0},
    )
    assert risk3.raw_score <= 100.0
    assert risk3.smoothed_score <= 100.0


def test_verdict_aggregation_and_calibration_bounds(tmp_path):
    db = DatabaseManager(f"sqlite:///{tmp_path}/t4_cal.db")
    db.create_session("S_CAL", "CAND-CAL", "Cal User", "Audit Exam")

    # unauthorized_notes: 5 FALSE_POSITIVE + 2 DISMISSED + 3 PENDING -> with exclude mode: evaluable=5, fp_rate=1.0
    for idx in range(5):
        inc = db.log_incident("S_CAL", idx, "UNAUTHORIZED_NOTES", "CRITICAL", 90.0, 0.9, "s", "n")
        db.update_incident_verdict(inc.id, "FALSE_POSITIVE")
    for idx in range(2):
        inc = db.log_incident("S_CAL", 10 + idx, "UNAUTHORIZED_NOTES", "CRITICAL", 90.0, 0.9, "s", "n")
        db.update_incident_verdict(inc.id, "DISMISSED")
    for idx in range(3):
        db.log_incident("S_CAL", 20 + idx, "UNAUTHORIZED_NOTES", "CRITICAL", 90.0, 0.9, "s", "n")

    # cell_phone: only 4 CONFIRMED (< min_verdicts=5) -> must skip
    for idx in range(4):
        inc = db.log_incident("S_CAL", 30 + idx, "PHONE_DETECTED", "CRITICAL", 95.0, 0.92, "s", "n")
        db.update_incident_verdict(inc.id, "CONFIRMED")

    cal_exclude = VerdictCalibrator({"min_verdicts": 5, "dismissed_mode": "exclude", "max_delta_pct": 0.30, "weight_floor": 15.0, "weight_ceil": 100.0})
    stats_ex = cal_exclude.aggregate_verdicts(db)
    assert stats_ex["unauthorized_notes"]["evaluable_count"] == 5
    assert stats_ex["unauthorized_notes"]["fp_rate"] == 1.0
    assert stats_ex["unauthorized_notes"]["dismissed"] == 2
    assert stats_ex["unauthorized_notes"]["pending"] == 3
    assert stats_ex["cell_phone"]["evaluable_count"] == 4

    proposal = cal_exclude.propose_calibration(
        db,
        current_weights={"unauthorized_notes": 90.0, "cell_phone": 95.0, "head_pose_deviation": 20.0},
        baseline_weights={"unauthorized_notes": 90.0, "cell_phone": 95.0, "head_pose_deviation": 20.0},
    )
    # unauthorized_notes clamped at -30% of 90.0 = 63.0
    assert proposal["proposed_weights"]["unauthorized_notes"] == 63.0
    # cell_phone skipped due to min_verdicts=5 guard
    assert proposal["proposed_weights"]["cell_phone"] == 95.0
    assert "SKIPPED" in proposal["per_key_report"]["cell_phone"]["decision"]

    # Check floor=15.0 when baseline*0.70 < 15.0 (20.0 * 0.70 = 14.0 -> floored at 15.0)
    for idx in range(5):
        inc = db.log_incident("S_CAL", 40 + idx, "HEAD_POSE_DEVIATION", "MEDIUM", 20.0, 0.8, "s", "n")
        db.update_incident_verdict(inc.id, "FALSE_POSITIVE")
    prop_floor = cal_exclude.propose_calibration(db, current_weights={"head_pose_deviation": 20.0}, baseline_weights={"head_pose_deviation": 20.0})
    assert prop_floor["proposed_weights"]["head_pose_deviation"] == 15.0


def test_calibration_config_errors_are_not_silently_ignored(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        VerdictCalibrator._load_yaml(str(tmp_path / "missing.yaml"))

    malformed = tmp_path / "malformed.yaml"
    malformed.write_text("invalid: [", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid or unreadable"):
        VerdictCalibrator._load_yaml(str(malformed))


def test_calibration_hot_reload_persistence_and_reset(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    with open("config.yaml", "r", encoding="utf-8") as src:
        cfg_data = yaml.safe_load(src)
    cfg_data["database"]["db_url"] = f"sqlite:///{tmp_path}/live.db"
    cfg_data["evidence_recorder"]["output_dir"] = str(tmp_path / "clips")
    with open(cfg_path, "w", encoding="utf-8") as dst:
        yaml.safe_dump(cfg_data, dst, sort_keys=False)

    pipeline = EviGuardPipeline(str(cfg_path))
    pipeline.db.create_session("S_HOT", "CAND-HOT", "Hot User", "Hot Exam")
    for i in range(5):
        inc = pipeline.db.log_incident("S_HOT", i + 1, "UNAUTHORIZED_NOTES", "CRITICAL", 90.0, 0.9, "s", "n")
        pipeline.db.update_incident_verdict(inc.id, "FALSE_POSITIVE")

    cal = VerdictCalibrator({"min_verdicts": 5})
    prop = cal.propose_calibration(pipeline.db, pipeline.risk_engine.get_weights(), pipeline.risk_engine.get_weights())
    apply_res = cal.apply_calibration(
        db_manager=pipeline.db,
        proposed_weights=prop["proposed_weights"],
        verdict_stats=prop["verdict_stats"],
        old_weights=prop["old_weights"],
        config_path=str(cfg_path),
        pipeline=pipeline,
    )
    assert apply_res["snapshot"]["action"] == "APPLY"
    # Live hot-reload updated RiskEngine and ReasonGenerator immediately without recreating pipeline
    assert pipeline.risk_engine.get_weights()["unauthorized_notes"] == 63.0
    assert pipeline.reason_gen.weights["unauthorized_notes"] == 63.0

    # Verify config.yaml preserved unrelated keys (database, evidence_recorder, detection)
    with open(cfg_path, "r", encoding="utf-8") as f:
        reloaded = yaml.safe_load(f)
    assert reloaded["database"]["db_url"] == cfg_data["database"]["db_url"]
    assert reloaded["detection"]["model_path"] == cfg_data["detection"]["model_path"]

    # Verify Reset restores baseline weights & records RESET snapshot
    reset_res = cal.reset_calibration(pipeline.db, config_path=str(cfg_path), pipeline=pipeline)
    assert reset_res["snapshot"]["action"] == "RESET"
    assert pipeline.risk_engine.get_weights()["unauthorized_notes"] == 90.0
    assert len(pipeline.db.get_calibration_history()) == 2


def test_video_timeline_validator_metrics():
    preds = [
        {"event_type": "GAZE_DEVIATION", "start_ts": 2.0, "end_ts": 5.0},
        {"event_type": "PHONE_DETECTED", "start_ts": 10.0, "end_ts": 14.0},
        {"event_type": "GAZE_DEVIATION", "start_ts": 30.0, "end_ts": 31.0},  # FP
    ]
    gts = [
        {"event_type": "GAZE_DEVIATION", "start_time": 2.2, "end_time": 4.8},
        {"event_type": "PHONE_DETECTED", "start_time": 10.5, "end_time": 14.2},
    ]
    metrics = evaluate_event_timeline(preds, gts, iou_threshold=0.25)
    assert metrics["tp"] == 2
    assert metrics["fp"] == 1
    assert metrics["fn"] == 0
    assert metrics["recall"] == 1.0
    assert round(metrics["precision"], 4) == 0.6667
    assert metrics["limitation_note"] is not None
