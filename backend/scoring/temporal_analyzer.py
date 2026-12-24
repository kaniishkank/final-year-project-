"""
Track 3: Candidate-Wise Temporal Behavioural Analyzer & Repeat-Event Engine.
Converts raw frame-level signals (pose, gaze, hand, object detections) into discrete debounced
chronological episodes keyed by candidate (student_id) and track_id, computes sliding-window
repeat counts and signal co-occurrences, and yields transparent bounded escalation bonuses.
"""

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Dict, Any, List, Optional, Tuple


CANONICAL_EVENT_TYPES = (
    "PHONE_DETECTED",
    "UNAUTHORIZED_NOTES",
    "SMART_WATCH",
    "MULTIPLE_PERSONS",
    "FACE_ABSENT",
    "HAND_SIGNALLING",
    "GAZE_DEVIATION",
)


def normalize_signal_to_event_type(
    signal_name: str,
    secondary_tag: Optional[str] = None,
) -> Optional[str]:
    """Maps raw violation labels, class names, or factor keys into canonical event types."""
    s = str(signal_name or "").upper().strip()
    sec = str(secondary_tag or "").lower().strip()
    if not s or s == "NORMAL" or s == "STUDENT_WRITING":
        return None

    if "UNAUTHORIZED EXAM MATERIAL" in s or "UNAUTHORIZED_EXAM_MATERIAL" in s:
        if "phone" in sec:
            return "PHONE_DETECTED"
        if sec in ("headphone", "device", "watch"):
            return "SMART_WATCH"
        return "UNAUTHORIZED_NOTES"

    if "PHONE" in s or "CELL_PHONE" in s or "CELL PHONE" in s:
        return "PHONE_DETECTED"
    if any(k in s for k in ("BOOK", "NOTE", "CHIT", "PAPER", "UNAUTHORIZED_NOTES", "UNAUTHORIZED_MATERIAL")):
        return "UNAUTHORIZED_NOTES"
    if any(k in s for k in ("WATCH", "ELECTRONIC_DEVICE", "LAPTOP", "HEADPHONE")):
        return "SMART_WATCH"
    if "MULTIPLE_PERSONS" in s or "INTRUDER" in s:
        return "MULTIPLE_PERSONS"
    if "ABSENT" in s:
        return "FACE_ABSENT"
    if "SIGNALLING" in s or "GESTURE" in s or "SUSPICIOUS_DOWNWARD" in s:
        return "HAND_SIGNALLING"
    if any(k in s for k in ("GAZE", "HEAD_TURN", "HEAD_POSE", "LOOKAWAY")):
        return "GAZE_DEVIATION"
    return None


@dataclass
class ActiveEpisode:
    student_id: str
    session_id: str
    track_id: int
    event_type: str
    start_ts: float
    last_seen_ts: float
    confirm_frames: int = 1
    max_confidence: float = 0.0
    max_risk_contribution: float = 0.0
    evidence_ref: Optional[str] = None
    co_occurring: set = field(default_factory=set)
    opened: bool = False


class TemporalBehaviourAnalyzer:
    """
    Debounces per-frame signals into discrete BehaviouralEvent episodes and tracks repeat patterns.

    Bounded Repeat Escalation Rule:
    - A single occurrence (repeat_count == 1) with no co-occurring anomaly gets 0.0 bonus.
    - When repeat_count >= repeat_threshold within `window_seconds`, adds:
        step_bonus * (repeat_count - (repeat_threshold - 1))
    - When distinct event types co-occur simultaneously or closely in the window (excluding single gaze),
      adds `co_occurrence_bonus`.
    - Total escalation bonus is clamped cleanly to `[0.0, max_escalation_bonus]`.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.min_confirm_frames = int(self.config.get("min_confirm_frames", 2))
        self.instant_object_events = {"PHONE_DETECTED", "UNAUTHORIZED_NOTES", "SMART_WATCH", "MULTIPLE_PERSONS"}
        self.gap_tolerance_seconds = float(self.config.get("gap_tolerance_seconds", 1.0))
        self.min_duration_seconds = float(self.config.get("min_duration_seconds", 0.0))
        self.window_seconds = float(self.config.get("window_seconds", 300.0))

        # Transparent bounded repeat escalation parameters
        self.repeat_threshold = int(self.config.get("repeat_threshold", 3))
        self.repeat_step_bonus = float(self.config.get("repeat_step_bonus", 10.0))
        self.co_occurrence_bonus = float(self.config.get("co_occurrence_bonus", 8.0))
        self.max_escalation_bonus = float(self.config.get("max_escalation_bonus", 25.0))

        # Active open/pending episodes keyed by (student_id, track_id, event_type)
        self._active: Dict[Tuple[str, int, str], ActiveEpisode] = {}
        # Recent episode history per student_id: deque of (event_type, start_ts, end_ts)
        self._history: Dict[str, deque] = {}

    def _prune_window(self, student_id: str, now: float):
        hist = self._history.get(student_id)
        if not hist:
            return
        cutoff = now - self.window_seconds
        while hist and hist[0][2] < cutoff:
            hist.popleft()

    def _required_confirm_frames(self, event_type: str) -> int:
        if event_type in self.instant_object_events:
            return 1
        return max(1, self.min_confirm_frames)

    def _finalize_episode(self, ep: ActiveEpisode) -> Optional[Dict[str, Any]]:
        duration = max(0.0, ep.last_seen_ts - ep.start_ts)
        if not ep.opened or duration < self.min_duration_seconds:
            return None

        self._prune_window(ep.student_id, ep.last_seen_ts)
        hist = self._history.setdefault(ep.student_id, deque())
        hist.append((ep.event_type, ep.start_ts, ep.last_seen_ts))
        repeat_count = sum(1 for evt_t, _, _ in hist if evt_t == ep.event_type)

        return {
            "student_id": ep.student_id,
            "session_id": ep.session_id,
            "track_id": ep.track_id,
            "event_type": ep.event_type,
            "start_ts": ep.start_ts,
            "end_ts": ep.last_seen_ts,
            "duration": round(duration, 3),
            "confidence": round(ep.max_confidence, 3),
            "risk_contribution": round(ep.max_risk_contribution, 2),
            "evidence_ref": ep.evidence_ref,
            "repeat_count": repeat_count,
            "co_occurring_events": sorted(ep.co_occurring),
        }

    def update(
        self,
        student_id: str,
        session_id: str,
        track_id: int,
        signals: Dict[str, Dict[str, Any]],
        timestamp: Optional[float] = None,
        evidence_ref: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Processes one frame's canonical signals for (student_id, track_id).

        Args:
            signals: mapping of canonical `event_type` -> {"confidence": float, "risk_contribution": float}
        Returns:
            dict with `closed_episodes`, `repeat_counts`, `co_occurring_signals`, `escalation_bonus`, `rule_summary`.
        """
        now = float(timestamp if timestamp is not None else time.time())
        sid = str(student_id)
        tid = int(track_id)
        active_types = set(signals.keys())

        # 1. Update or open episodes for currently present signals
        for ev_type, meta in signals.items():
            key = (sid, tid, ev_type)
            conf = float(meta.get("confidence", 0.85))
            risk_contrib = float(meta.get("risk_contribution", 0.0))
            others = active_types - {ev_type}

            if key in self._active:
                ep = self._active[key]
                ep.last_seen_ts = now
                ep.confirm_frames += 1
                ep.max_confidence = max(ep.max_confidence, conf)
                ep.max_risk_contribution = max(ep.max_risk_contribution, risk_contrib)
                ep.co_occurring.update(others)
                if evidence_ref:
                    ep.evidence_ref = evidence_ref
                if ep.confirm_frames >= self._required_confirm_frames(ev_type):
                    ep.opened = True
            else:
                req = self._required_confirm_frames(ev_type)
                ep = ActiveEpisode(
                    student_id=sid,
                    session_id=str(session_id),
                    track_id=tid,
                    event_type=ev_type,
                    start_ts=now,
                    last_seen_ts=now,
                    confirm_frames=1,
                    max_confidence=conf,
                    max_risk_contribution=risk_contrib,
                    evidence_ref=evidence_ref,
                    co_occurring=set(others),
                    opened=(1 >= req),
                )
                self._active[key] = ep

        # 2. Check stale / disappeared episodes to close cleanly after gap_tolerance_seconds
        closed_episodes: List[Dict[str, Any]] = []
        to_remove: List[Tuple[str, int, str]] = []
        for key, ep in self._active.items():
            if key[0] != sid or key[1] != tid:
                continue
            ev_type = key[2]
            if ev_type not in active_types:
                if (now - ep.last_seen_ts) >= self.gap_tolerance_seconds:
                    to_remove.append(key)
                    emitted = self._finalize_episode(ep)
                    if emitted is not None:
                        closed_episodes.append(emitted)
            elif evidence_ref and not ep.evidence_ref:
                ep.evidence_ref = evidence_ref

        for key in to_remove:
            self._active.pop(key, None)

        # 3. Compute sliding-window repeat counts, co-occurrences, and bounded escalation bonus
        repeat_context = self.get_repeat_context(sid, active_types, now)
        repeat_context["closed_episodes"] = closed_episodes
        return repeat_context

    def get_repeat_context(
        self,
        student_id: str,
        active_event_types: Optional[set] = None,
        timestamp: Optional[float] = None,
    ) -> Dict[str, Any]:
        now = float(timestamp if timestamp is not None else time.time())
        sid = str(student_id)
        active_set = set(active_event_types or set())
        self._prune_window(sid, now)
        hist = self._history.get(sid, deque())

        # Count closed episodes + currently opened active episodes in window
        counts: Dict[str, int] = {}
        for evt_t, _, _ in hist:
            counts[evt_t] = counts.get(evt_t, 0) + 1

        open_types = set()
        for (k_sid, _, ev_type), ep in self._active.items():
            if k_sid == sid and ep.opened:
                counts[ev_type] = counts.get(ev_type, 0) + 1
                open_types.add(ev_type)

        combined_types = active_set | open_types
        co_occurring = sorted(combined_types) if len(combined_types) >= 2 else []

        # Bounded repeat escalation: single gaze deviation alone (count=1, no co-occurrence) => 0.0
        relevant_active = combined_types if combined_types else set(counts.keys())
        max_repeat_for_active = max((counts.get(t, 0) for t in relevant_active), default=0)

        escalation_bonus = 0.0
        if max_repeat_for_active >= self.repeat_threshold:
            extra_repeats = max_repeat_for_active - (self.repeat_threshold - 1)
            escalation_bonus += self.repeat_step_bonus * extra_repeats

        if len(co_occurring) >= 2 and relevant_active:
            escalation_bonus += self.co_occurrence_bonus

        escalation_bonus = round(min(self.max_escalation_bonus, max(0.0, escalation_bonus)), 2)

        return {
            "repeat_counts": counts,
            "co_occurring_signals": co_occurring,
            "escalation_bonus": escalation_bonus,
            "window_seconds": self.window_seconds,
            "repeat_threshold": self.repeat_threshold,
            "max_escalation_bonus": self.max_escalation_bonus,
        }

    def attach_evidence_to_open_episodes(self, student_id: str, event_types: List[str], evidence_ref: str):
        """Attaches snapshot/clip path to currently open matching episodes."""
        if not evidence_ref:
            return
        sid = str(student_id)
        target_set = set(event_types)
        for (k_sid, _, ev_type), ep in self._active.items():
            if k_sid == sid and (not target_set or ev_type in target_set):
                ep.evidence_ref = evidence_ref

    def flush(self, student_id: Optional[str] = None, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Force-closes active opened episodes (e.g., at session end) and returns emitted records."""
        emitted: List[Dict[str, Any]] = []
        to_remove = []
        for key, ep in list(self._active.items()):
            if student_id is not None and ep.student_id != str(student_id):
                continue
            if session_id is not None and ep.session_id != str(session_id):
                continue
            to_remove.append(key)
            rec = self._finalize_episode(ep)
            if rec is not None:
                emitted.append(rec)
        for key in to_remove:
            self._active.pop(key, None)
        return emitted
