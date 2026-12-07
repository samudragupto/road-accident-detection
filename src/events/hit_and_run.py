"""Hit-and-run post-crash monitor: fleeing vehicle crop, color, exit direction, and CPU RapidOCR."""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.detection.tracker import TrackState
from src.events.plate_ocr import attempt_plate_read, classify_dominant_color
from src.motion.kinematics import TrackKinematics

logger = logging.getLogger(__name__)


def _direction_label(dx: float, dy: float) -> str:
    angle = math.degrees(math.atan2(dy, dx))
    if -45 <= angle < 45:
        return "East (Right)"
    if 45 <= angle < 135:
        return "South (Down)"
    if -135 <= angle < -45:
        return "North (Up)"
    return "West (Left)"


@dataclass
class MonitoredCrash:
    event_id: str
    crash_center: Tuple[float, float]
    track_ids: Tuple[int, ...]
    start_ts: float
    diag_ref: float
    best_crops: Dict[int, Tuple[float, np.ndarray]]
    flagged: bool = False


class HitAndRunMonitor:
    """Watches confirmed multi-vehicle crashes to detect if one party flees."""

    def __init__(self, monitor_seconds: float = 10.0, snapshots_dir: str | Path = "outputs/snapshots") -> None:
        self.monitor_seconds = monitor_seconds
        self.snapshots_dir = Path(snapshots_dir)
        self._watched: List[MonitoredCrash] = []

    def watch(self, event_id: str, crash_center: Tuple[float, float], track_ids: Tuple[int, ...], timestamp: float, diag_ref: float) -> None:
        if len(track_ids) < 2:
            return
        self._watched.append(
            MonitoredCrash(
                event_id=event_id,
                crash_center=crash_center,
                track_ids=track_ids,
                start_ts=timestamp,
                diag_ref=max(40.0, diag_ref),
                best_crops={},
            )
        )

    def update(
        self,
        frame: np.ndarray,
        tracks: List[TrackState],
        kinematics: Dict[int, TrackKinematics],
        timestamp: float,
    ) -> List[Tuple[str, Dict[str, Any]]]:
        """Check watched crashes; return list of (event_id, hit_and_run_details)."""
        track_map = {t.track_id: t for t in tracks if t.latest is not None}
        flagged_out: List[Tuple[str, Dict[str, Any]]] = []
        still_watching: List[MonitoredCrash] = []
        h, w = frame.shape[:2]

        for m in self._watched:
            if m.flagged or (timestamp - m.start_ts) > self.monitor_seconds:
                continue

            # Update best crop for each involved track while visible
            for tid in m.track_ids:
                tr = track_map.get(tid)
                if tr is not None and tr.latest is not None:
                    obs = tr.latest
                    area = obs.width * obs.height
                    prev_area = m.best_crops[tid][0] if tid in m.best_crops else 0.0
                    if area >= prev_area:
                        x1, y1, x2, y2 = map(int, obs.bbox)
                        crop = frame[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
                        if crop.size > 0:
                            m.best_crops[tid] = (area, crop.copy())

            # Wait at least 2.0s after impact before checking departure
            if (timestamp - m.start_ts) < 2.0:
                still_watching.append(m)
                continue

            stationary_ids = []
            fleeing_ids = []
            for tid in m.track_ids:
                tr = track_map.get(tid)
                kin = kinematics.get(tid)
                if tr is None or tr.latest is None or kin is None:
                    continue
                dist = math.hypot(tr.latest.cx - m.crash_center[0], tr.latest.y2 - m.crash_center[1])
                if dist > 1.8 * m.diag_ref and kin.speed_norm > 0.35:
                    fleeing_ids.append(tid)
                elif dist <= 1.2 * m.diag_ref and kin.speed_norm < 0.25:
                    stationary_ids.append(tid)

            if fleeing_ids and stationary_ids:
                flee_id = fleeing_ids[0]
                tr_flee = track_map[flee_id]
                obs = tr_flee.latest
                assert obs is not None
                crop = m.best_crops[flee_id][1] if flee_id in m.best_crops else None
                crop_path = self.snapshots_dir / f"{m.event_id}_fleeing_{flee_id}.jpg"
                if crop is not None:
                    crop_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(crop_path), crop)

                details = {
                    "fleeing_track_id": flee_id,
                    "vehicle_class": tr_flee.class_name,
                    "dominant_color": classify_dominant_color(crop) if crop is not None else "unknown",
                    "exit_direction": _direction_label(obs.cx - m.crash_center[0], obs.y2 - m.crash_center[1]),
                    "plate_text": attempt_plate_read(crop) if crop is not None else "plate not readable",
                    "crop_path": str(crop_path) if crop is not None else None,
                }
                m.flagged = True
                flagged_out.append((m.event_id, details))
            else:
                still_watching.append(m)

        self._watched = still_watching
        return flagged_out
