"""Evaluate verdict-calibrated risk weights on separate, pre-labelled hold-out incidents.

Input JSON (scripts/calibration_verdict_holdout.json):
{"calibration":[{"violation_type":"PHONE_DETECTED","verdict":"CONFIRMED",
"risk_score":90}], "holdout":[...]}
"""

import json
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.db.models import DatabaseManager
from backend.scoring.calibration import DEFAULT_BASELINE_WEIGHTS, VerdictCalibrator, normalize_violation_to_weight_key

INPUT_PATH = ROOT / "scripts" / "calibration_verdict_holdout.json"
OUTPUT_PATH = ROOT / "scripts" / "calibration_holdout_results.json"
VERDICTS = {"CONFIRMED", "FALSE_POSITIVE", "DISMISSED", "PENDING"}


def _validate_records(records, split_name):
    if not isinstance(records, list):
        raise ValueError(f"'{split_name}' must be an array of verdict records.")
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"{split_name}[{index}] must be an object.")
        if not record.get("violation_type") or str(record.get("verdict", "")).upper() not in VERDICTS:
            raise ValueError(f"{split_name}[{index}] needs violation_type and a recognized verdict.")
        if "risk_score" not in record:
            raise ValueError(f"{split_name}[{index}] needs risk_score.")


def _auc(labels, scores):
    positives = [score for label, score in zip(labels, scores) if label == 1]
    negatives = [score for label, score in zip(labels, scores) if label == 0]
    if not positives or not negatives:
        return None
    wins = sum(1.0 if pos > neg else 0.5 if pos == neg else 0.0 for pos in positives for neg in negatives)
    return round(wins / (len(positives) * len(negatives)), 6)


def _score_metrics(records, weights, baseline_weights):
    labels = []
    scores = []
    per_type = {}
    for record in records:
        verdict = str(record["verdict"]).upper()
        if verdict not in {"CONFIRMED", "FALSE_POSITIVE"}:
            continue
        key = normalize_violation_to_weight_key(record["violation_type"])
        base_weight = float(baseline_weights.get(key, 50.0))
        new_weight = float(weights.get(key, base_weight))
        score = max(0.0, min(100.0, float(record["risk_score"]) * new_weight / base_weight))
        label = 1 if verdict == "CONFIRMED" else 0
        labels.append(label)
        scores.append(score / 100.0)
        bucket = per_type.setdefault(key, {"labels": [], "scores": []})
        bucket["labels"].append(label)
        bucket["scores"].append(score / 100.0)

    brier = sum((score - label) ** 2 for label, score in zip(labels, scores)) / len(labels) if labels else None
    return {
        "evaluable_count": len(labels),
        "confirmed_count": sum(labels),
        "false_positive_count": len(labels) - sum(labels),
        "brier_score": round(brier, 6) if brier is not None else None,
        "roc_auc": _auc(labels, scores),
        "per_violation_type": {
            key: {
                "evaluable_count": len(values["labels"]),
                "brier_score": round(
                    sum((score - label) ** 2 for label, score in zip(values["labels"], values["scores"]))
                    / len(values["labels"]),
                    6,
                ),
                "roc_auc": _auc(values["labels"], values["scores"]),
            }
            for key, values in sorted(per_type.items())
        },
    }


def _add_records(db, records, prefix):
    for index, record in enumerate(records):
        session_id = f"{prefix}_{index}"
        db.create_session(session_id, f"{prefix}_CAND_{index}", "Evaluation record", "Calibration hold-out")
        incident = db.log_incident(
            session_id=session_id,
            frame_index=index,
            violation_type=record["violation_type"],
            severity="MEDIUM",
            risk_score=float(record["risk_score"]),
            confidence=float(record.get("confidence", 0.0)),
            reason_summary="Hold-out calibration evaluation record",
            reason_narrative="",
        )
        db.update_incident_verdict(incident.id, str(record["verdict"]).upper())


def main():
    if not INPUT_PATH.is_file():
        report = {
            "status": "NOT_RUN_INSUFFICIENT_REAL_HOLDOUT_DATA",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "input_file": str(INPUT_PATH.relative_to(ROOT)),
            "reason": "No separate, labelled held-out proctor verdict dataset exists in the repository.",
            "required_input": {
                "top_level_keys": ["calibration", "holdout"],
                "record_fields": ["violation_type", "verdict", "risk_score"],
                "allowed_verdicts": sorted(VERDICTS),
                "minimum": "At least 5 evaluable calibration verdicts per violation type; hold-out must be independent.",
            },
            "metrics": None,
        }
        OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return

    with INPUT_PATH.open("r", encoding="utf-8") as source:
        payload = json.load(source)
    calibration_records = payload.get("calibration")
    holdout_records = payload.get("holdout")
    _validate_records(calibration_records, "calibration")
    _validate_records(holdout_records, "holdout")
    if not calibration_records or not holdout_records:
        raise ValueError("Both non-empty calibration and independent holdout arrays are required.")

    with tempfile.TemporaryDirectory(prefix="eviguard_cal_holdout_") as temp_dir:
        db = DatabaseManager(f"sqlite:///{os.path.join(temp_dir, 'calibration.db')}")
        _add_records(db, calibration_records, "CAL")
        calibrator = VerdictCalibrator()
        old_weights = dict(DEFAULT_BASELINE_WEIGHTS)
        proposal = calibrator.propose_calibration(db, old_weights, old_weights)
        new_weights = proposal["proposed_weights"]

    report = {
        "status": "EVALUATED",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "input_file": str(INPUT_PATH.relative_to(ROOT)),
        "calibration_records": len(calibration_records),
        "holdout_records": len(holdout_records),
        "weight_proposal": proposal["per_key_report"],
        "method": "Scale each held-out risk score by proposed_weight / baseline_weight, clamp to 0..100; evaluate confirmed vs false-positive labels.",
        "before": _score_metrics(holdout_records, old_weights, old_weights),
        "after": _score_metrics(holdout_records, new_weights, old_weights),
        "limitations": [
            "Interpretation requires genuine, independent proctor-labelled incidents; synthetic examples are not research evidence.",
            "Dismissed and pending labels are excluded from Brier/AUC calculations.",
            "The risk-score scaling evaluation does not establish improved detector accuracy.",
        ],
    }
    OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
