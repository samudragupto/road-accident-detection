"""Explicit event state machine: CANDIDATE -> VERIFIED -> CONFIRMED -> CLOSED.

Why a state machine + cooldown?
A collision lasts many frames. Without state tracking and a spatial/track-pair
cooldown, the pipeline would fire 30+ duplicate alerts for the same crash.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

from src.config import EventsConfig
from src.motion.collision import CollisionCandidate


class EventPhase(str, Enum):
    CANDIDATE = "candidate"
    VERIFIED = "verified"
    CONFIRMED = "confirmed"
    CLOSED = "closed"


@dataclass
class IncidentEvent:
    event_id: str
    source_id: str
    phase: EventPhase
    created_at: float
    updated_at: float
    track_ids: Tuple[int, ...]
    class_names: Tuple[str, ...]
    center_px: Tuple[float, float]
    union_bbox: Tuple[float, float, float, float]
    motion_score: float
    cues: Dict[str, float]
    hit_count: int = 1
    verified: Optional[bool] = None
    verifier_prob: Optional[float] = None
    is_single_vehicle: bool = False
    confirmed_at: Optional[float] = None


class EventStateMachine:
    """Manages candidate -> verified -> confirmed -> closed transitions with cooldown."""

    def __init__(self, source_id: str, config: EventsConfig) -> None:
        self.source_id = source_id
        self.config = config
        self.active_events: Dict[str, IncidentEvent] = {}
        self.recent_confirmed: List[IncidentEvent] = []

    def update(
        self,
        candidates: List[CollisionCandidate],
        timestamp: float,
        diag_ref: float = 120.0,
        verifier_fn=None,
    ) -> List[IncidentEvent]:
        """Advance state machine with current frame's candidates.

        Returns list of events that newly transitioned to CONFIRMED on this step.
        """
        newly_confirmed: List[IncidentEvent] = []

        # Prune expired cooldowns
        self.recent_confirmed = [
            ev for ev in self.recent_confirmed
            if (timestamp - (ev.confirmed_at or ev.created_at)) <= self.config.cooldown_sec
        ]

        # Match candidates to existing active events or create new CANDIDATE
        for cand in candidates:
            if self._in_cooldown(cand, timestamp, diag_ref):
                continue

            matched = self._find_matching_active(cand, diag_ref)
            if matched is None:
                ev = IncidentEvent(
                    event_id=uuid.uuid4().hex[:10],
                    source_id=self.source_id,
                    phase=EventPhase.CANDIDATE,
                    created_at=timestamp,
                    updated_at=timestamp,
                    track_ids=cand.track_ids,
                    class_names=cand.class_names,
                    center_px=cand.center_px,
                    union_bbox=cand.union_bbox,
                    motion_score=cand.score,
                    cues=cand.cues,
                    is_single_vehicle=cand.is_single_vehicle,
                )
                self.active_events[ev.event_id] = ev
            else:
                matched.updated_at = timestamp
                matched.hit_count += 1
                matched.motion_score = max(matched.motion_score, cand.score)
                matched.center_px = cand.center_px
                matched.union_bbox = cand.union_bbox
                matched.cues = cand.cues

        # Advance phases
        for ev_id, ev in list(self.active_events.items()):
            if ev.phase == EventPhase.CANDIDATE and ev.hit_count >= self.config.confirm_frames:
                if verifier_fn is not None:
                    verified, prob = verifier_fn(ev)
                    ev.verified = verified
                    ev.verifier_prob = prob
                    if verified is False:
                        ev.phase = EventPhase.CLOSED
                        continue
                    ev.phase = EventPhase.VERIFIED
                else:
                    ev.verified = None
                    ev.phase = EventPhase.VERIFIED

            if ev.phase == EventPhase.VERIFIED:
                ev.phase = EventPhase.CONFIRMED
                ev.confirmed_at = timestamp
                self.recent_confirmed.append(ev)
                newly_confirmed.append(ev)

            # Close stale candidates or old confirmed overlay events (cooldown remains in recent_confirmed)
            age = timestamp - ev.updated_at
            if ev.phase == EventPhase.CANDIDATE and age > self.config.candidate_ttl_sec:
                ev.phase = EventPhase.CLOSED
            elif ev.phase == EventPhase.CONFIRMED and (timestamp - (ev.confirmed_at or ev.created_at)) > 4.0:
                ev.phase = EventPhase.CLOSED

            if ev.phase == EventPhase.CLOSED:
                del self.active_events[ev_id]

        return newly_confirmed

    def _in_cooldown(self, cand: CollisionCandidate, timestamp: float, diag_ref: float) -> bool:
        for ev in self.recent_confirmed:
            if set(cand.track_ids) & set(ev.track_ids):
                return True
            dist = math.hypot(cand.center_px[0] - ev.center_px[0], cand.center_px[1] - ev.center_px[1])
            if dist <= self.config.cooldown_dist_norm * max(diag_ref, 40.0):
                return True
        return False

    def _find_matching_active(self, cand: CollisionCandidate, diag_ref: float) -> Optional[IncidentEvent]:
        for ev in self.active_events.values():
            if set(cand.track_ids) & set(ev.track_ids):
                return ev
            dist = math.hypot(cand.center_px[0] - ev.center_px[0], cand.center_px[1] - ev.center_px[1])
            if dist <= self.config.cooldown_dist_norm * max(diag_ref, 40.0):
                return ev
        return None
