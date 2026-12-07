"""Annotated video overlay rendering for live preview and dashboard MJPEG."""

from __future__ import annotations

from typing import Dict, List, Optional

import cv2
import numpy as np

from src.capture.source import ConnectionState
from src.detection.tracker import TrackState
from src.events.state_machine import EventPhase, IncidentEvent
from src.motion.collision import CollisionCandidate
from src.motion.kinematics import TrackKinematics

CLASS_COLORS = {
    "person": (80, 220, 255),
    "bicycle": (255, 200, 50),
    "car": (60, 220, 100),
    "motorcycle": (0, 180, 255),
    "bus": (255, 140, 40),
    "truck": (220, 90, 255),
}

STATE_COLORS = {
    ConnectionState.CONNECTED: (60, 200, 80),
    ConnectionState.CONNECTING: (0, 180, 255),
    ConnectionState.RECONNECTING: (0, 140, 255),
    ConnectionState.OFFLINE: (60, 60, 220),
    ConnectionState.EOF: (160, 160, 160),
}


def draw_overlay(
    frame: np.ndarray,
    tracks: List[TrackState],
    state: ConnectionState,
    fps: float,
    source_name: str = "Camera",
    kinematics: Optional[Dict[int, TrackKinematics]] = None,
    candidates: Optional[List[CollisionCandidate]] = None,
    active_events: Optional[List[IncidentEvent]] = None,
    debug_mode: bool = False,
) -> np.ndarray:
    """Draw boxes, track IDs, trails, speeds, debug cues, and incident alerts."""
    canvas = frame.copy()
    kinematics = kinematics or {}
    candidates = candidates or []
    active_events = active_events or []

    for tr in tracks:
        obs = tr.latest
        if obs is None:
            continue
        color = CLASS_COLORS.get(tr.class_name, (200, 200, 200))
        x1, y1, x2, y2 = map(int, obs.bbox)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.circle(canvas, (int(obs.cx), int(obs.y2)), 4, color, -1)

        if len(tr.history) >= 2:
            pts = np.array([(int(p.cx), int(p.y2)) for p in tr.history], dtype=np.int32)
            cv2.polylines(canvas, [pts], isClosed=False, color=color, thickness=2)

        kin = kinematics.get(tr.track_id)
        speed_txt = ""
        if kin is not None:
            if kin.speed_kmh is not None:
                speed_txt = f" {kin.speed_kmh:.0f}km/h"
            elif debug_mode:
                speed_txt = f" {kin.speed_norm:.1f}L/s"

        label = f"#{tr.track_id} {tr.class_name}{speed_txt}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        ty = max(th + 6, y1)
        cv2.rectangle(canvas, (x1, ty - th - 6), (x1 + tw + 6, ty), color, -1)
        cv2.putText(canvas, label, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 15, 15), 1, cv2.LINE_AA)

    # Debug cue overlay for collision candidates
    if debug_mode and candidates:
        for cand in candidates:
            ux1, uy1, ux2, uy2 = map(int, cand.union_bbox)
            cv2.rectangle(canvas, (ux1, uy1), (ux2, uy2), (0, 165, 255), 2)
            cue_txt = (
                f"CAND {cand.track_ids} s={cand.score:.2f} "
                f"[conv={cand.cues.get('conv', 0):.2f} kin={cand.cues.get('kin', 0):.2f} "
                f"aft={cand.cues.get('aftermath', 0):.2f}]"
            )
            cv2.putText(canvas, cue_txt, (ux1, max(20, uy1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 165, 255), 2, cv2.LINE_AA)

    # Active confirmed incident banner & pixel-accurate red bounding box
    confirmed = [e for e in active_events if e.phase == EventPhase.CONFIRMED]
    if confirmed:
        ev = confirmed[0]
        if ev.cues.get("loc_conf") is not None:
            ux1, uy1, ux2, uy2 = map(int, ev.union_bbox)
        else:
            track_map = {t.track_id: t for t in tracks if t.latest is not None}
            live_boxes = [track_map[tid].latest.bbox for tid in ev.track_ids if tid in track_map]
            if live_boxes:
                ux1 = int(min(b[0] for b in live_boxes))
                uy1 = int(min(b[1] for b in live_boxes))
                ux2 = int(max(b[2] for b in live_boxes))
                uy2 = int(max(b[3] for b in live_boxes))
            else:
                ux1, uy1, ux2, uy2 = map(int, ev.union_bbox)
        cv2.rectangle(canvas, (ux1, uy1), (ux2, uy2), (0, 0, 255), 3)
        alert_txt = f"ACCIDENT DETECTED #{ev.event_id} ({'+'.join(ev.class_names)})"
        cv2.rectangle(canvas, (10, 44), (10 + len(alert_txt) * 11, 74), (0, 0, 200), -1)
        cv2.putText(canvas, alert_txt, (16, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    # Top-left HUD
    badge_color = STATE_COLORS.get(state, (180, 180, 180))
    dbg_tag = " | DEBUG" if debug_mode else ""
    hud_text = f"{source_name} | {state.value.upper()} | {fps:.1f} FPS | Tracks: {len(tracks)}{dbg_tag}"
    (hw, hh), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(canvas, (10, 10), (22 + hw, 22 + hh), (20, 20, 20), -1)
    cv2.rectangle(canvas, (10, 10), (16, 22 + hh), badge_color, -1)
    cv2.putText(canvas, hud_text, (20, 16 + hh), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1, cv2.LINE_AA)
    return canvas
