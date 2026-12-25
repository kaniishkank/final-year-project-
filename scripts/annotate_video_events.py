"""
Track 1 Helper: Staged Exam Video Event Annotation Helper.
Supports:
  1. Interactive frame playback & quick hotkeys to mark start/end timestamps of canonical events.
  2. Non-interactive CLI creation of validated ground-truth JSON (`--add-event TYPE:START_SEC:END_SEC`).
  3. Validation of existing annotation JSON files (`--validate path.json`) for Track 3/5 evaluation.
"""

import argparse
import json
import os
import sys
from typing import Dict, Any, List, Optional
import cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend.scoring.temporal_analyzer import CANONICAL_EVENT_TYPES, normalize_signal_to_event_type  # noqa: E402


HOTKEY_MAP = {
    ord("1"): "GAZE_DEVIATION",
    ord("2"): "HAND_SIGNALLING",
    ord("3"): "PHONE_DETECTED",
    ord("4"): "UNAUTHORIZED_NOTES",
    ord("5"): "FACE_ABSENT",
    ord("6"): "MULTIPLE_PERSONS",
    ord("7"): "SMART_WATCH",
}


def validate_annotations_payload(payload: Any, fps: float = 30.0) -> Dict[str, Any]:
    """Validates and normalizes ground-truth video event intervals."""
    events = payload if isinstance(payload, list) else payload.get("events", [])
    errors: List[str] = []
    normalized: List[Dict[str, Any]] = []

    for idx, item in enumerate(events):
        raw_type = item.get("event_type", "")
        canon = normalize_signal_to_event_type(raw_type) or str(raw_type).upper().strip()
        if canon not in CANONICAL_EVENT_TYPES:
            errors.append(f"Event #{idx}: unrecognized event_type '{raw_type}'")
            continue

        if "start_time" in item and "end_time" in item:
            s_t = float(item["start_time"])
            e_t = float(item["end_time"])
        elif "start_frame" in item and "end_frame" in item:
            s_t = float(item["start_frame"]) / max(1.0, fps)
            e_t = float(item["end_frame"]) / max(1.0, fps)
        else:
            errors.append(f"Event #{idx} ({canon}): missing start_time/end_time or start_frame/end_frame")
            continue

        if e_t < s_t or s_t < 0:
            errors.append(f"Event #{idx} ({canon}): invalid interval [{s_t}, {e_t}]")
            continue

        normalized.append({
            "event_type": canon,
            "start_time": round(s_t, 3),
            "end_time": round(e_t, 3),
            "duration": round(e_t - s_t, 3),
            "start_frame": int(round(s_t * fps)),
            "end_frame": int(round(e_t * fps)),
            "notes": item.get("notes", ""),
        })

    normalized.sort(key=lambda x: (x["start_time"], x["event_type"]))
    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "event_count": len(normalized),
        "events": normalized,
    }


def parse_cli_event_spec(spec: str) -> Dict[str, Any]:
    """Parses `EVENT_TYPE:START_SEC:END_SEC[:NOTES]` into an annotation record."""
    parts = spec.split(":", 3)
    if len(parts) < 3:
        raise ValueError(f"Expected TYPE:START_SEC:END_SEC, got '{spec}'")
    ev_type = normalize_signal_to_event_type(parts[0]) or parts[0].strip().upper()
    s_t = float(parts[1])
    e_t = float(parts[2])
    notes = parts[3] if len(parts) > 3 else ""
    return {
        "event_type": ev_type,
        "start_time": s_t,
        "end_time": e_t,
        "notes": notes,
    }


def interactive_annotate(video_path: str, out_json: str):
    """Interactive OpenCV player: [Space] pause, [1-7] pick type, [S] start, [E] end & save, [Q] quit."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    existing = []
    if os.path.exists(out_json):
        with open(out_json, "r", encoding="utf-8") as f:
            raw = json.load(f)
            existing = raw if isinstance(raw, list) else raw.get("events", [])

    events = list(existing)
    current_type = "GAZE_DEVIATION"
    open_start: Optional[float] = None
    paused = False
    frame_idx = 0

    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret or frame is None:
                    paused = True
                else:
                    frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                    last_frame = frame.copy()
            if "last_frame" not in locals():
                break

            t_sec = frame_idx / max(1.0, fps)
            disp = last_frame.copy()
            cv2.rectangle(disp, (0, 0), (disp.shape[1], 75), (15, 23, 42), -1)
            cv2.putText(
                disp,
                f"t={t_sec:.2f}s (f={frame_idx}/{total_frames}) | Type: {current_type} | Events: {len(events)}",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA
            )
            mark_str = f"OPEN START: {open_start:.2f}s ([E] end)" if open_start is not None else "[S] start | [1-7] class | [Space] pause | [Q] save+quit"
            cv2.putText(disp, mark_str, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (147, 197, 253), 1, cv2.LINE_AA)
            cv2.imshow("EviGuard Video Event Annotator", disp)

            key = cv2.waitKey(30 if not paused else 0) & 0xFF
            if key == ord("q") or key == 27:
                break
            elif key == ord(" "):
                paused = not paused
            elif key in HOTKEY_MAP:
                current_type = HOTKEY_MAP[key]
            elif key == ord("s"):
                open_start = t_sec
            elif key == ord("e") and open_start is not None:
                events.append({
                    "event_type": current_type,
                    "start_time": round(open_start, 3),
                    "end_time": round(max(open_start, t_sec), 3),
                })
                open_start = None
    finally:
        cap.release()
        cv2.destroyAllWindows()

    validated = validate_annotations_payload(events, fps=fps)
    out_obj = {
        "video_path": video_path,
        "fps": round(fps, 2),
        "events": validated["events"],
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"Saved {validated['event_count']} annotations to {out_json}")


def main():
    parser = argparse.ArgumentParser(description="EviGuard Track 1 Video Event Annotation Helper")
    parser.add_argument("--video", help="Path to exam-style video file")
    parser.add_argument("--out", help="Output JSON annotation path")
    parser.add_argument("--fps", type=float, default=30.0, help="FPS fallback if no video metadata is read")
    parser.add_argument("--add-event", action="append", default=[], help="Add event CLI spec TYPE:START:END[:NOTES]")
    parser.add_argument("--validate", help="Validate an existing annotation JSON file and print summary")
    args = parser.parse_args()

    if args.validate:
        with open(args.validate, "r", encoding="utf-8") as f:
            payload = json.load(f)
        fps_val = float(payload.get("fps", args.fps)) if isinstance(payload, dict) else args.fps
        res = validate_annotations_payload(payload, fps=fps_val)
        print(json.dumps(res, indent=2))
        sys.exit(0 if res["valid"] else 1)

    if args.add_event and args.out:
        fps_val = args.fps
        if args.video and os.path.exists(args.video):
            cap = cv2.VideoCapture(args.video)
            if cap.isOpened():
                fps_val = float(cap.get(cv2.CAP_PROP_FPS) or args.fps)
                cap.release()
        existing = []
        if os.path.exists(args.out):
            with open(args.out, "r", encoding="utf-8") as f:
                raw = json.load(f)
                existing = raw if isinstance(raw, list) else raw.get("events", [])
        for spec in args.add_event:
            existing.append(parse_cli_event_spec(spec))
        res = validate_annotations_payload(existing, fps=fps_val)
        out_obj = {"video_path": args.video or "", "fps": round(fps_val, 2), "events": res["events"]}
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out_obj, f, indent=2)
        print(json.dumps(res, indent=2))
        sys.exit(0 if res["valid"] else 1)

    if args.video and args.out:
        interactive_annotate(args.video, args.out)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
