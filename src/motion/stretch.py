"""Milestone 7 stretch features: secondary-accident queue warning & emergency-response timing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from src.detection.tracker import TrackState
from src.motion.kinematics import TrackKinematics


@dataclass
class SecondaryRiskAlert:
    event_id: str
    stopped_vehicles: int
    timestamp: float


class StretchMonitor:
    """Monitors post-crash secondary-accident queue buildup and emergency arrival."""

    def __init__(self, queue_threshold: int = 3, stationary_speed_norm: float = 0.12) -> None:
        self.queue_threshold = queue_threshold
        self.stationary_speed_norm = stationary_speed_norm
        self._active_crashes: Dict[str, float] = {}  # event_id -> confirmed_ts
        self._secondary_alerted: set[str] = set()
        self._emergency_logged: Dict[str, float] = {}

    def register_crash(self, event_id: str, timestamp: float) -> None:
        self._active_crashes[event_id] = timestamp

    def check_secondary_risk(
        self,
        tracks: List[TrackState],
        kinematics: Dict[int, TrackKinematics],
        timestamp: float,
    ) -> List[SecondaryRiskAlert]:
        if not self._active_crashes:
            return []

        stopped = sum(
            1
            for tr in tracks
            if tr.class_name in {"car", "truck", "bus", "motorcycle"}
            and tr.track_id in kinematics
            and kinematics[tr.track_id].speed_norm <= self.stationary_speed_norm
        )
        alerts: List[SecondaryRiskAlert] = []
        if stopped >= self.queue_threshold:
            for ev_id in list(self._active_crashes.keys()):
                if ev_id not in self._secondary_alerted:
                    self._secondary_alerted.add(ev_id)
                    alerts.append(SecondaryRiskAlert(event_id=ev_id, stopped_vehicles=stopped, timestamp=timestamp))
        return alerts

    def log_emergency_arrival(self, event_id: str, timestamp: float) -> Optional[float]:
        """Record emergency vehicle arrival and return response time in seconds."""
        if event_id not in self._active_crashes or event_id in self._emergency_logged:
            return None
        elapsed = max(0.0, timestamp - self._active_crashes[event_id])
        self._emergency_logged[event_id] = elapsed
        return round(elapsed, 2)
