"""Scale-free, timestamp-based per-track kinematics.

Why normalize by box diagonal and use capture timestamps?
1. Live cameras drop frames and vary in FPS, so frame-count deltas are wrong.
   Using capture timestamps gives true velocities regardless of FPS drops.
2. A webcam pointed at a screen has no real-world calibration. Dividing pixel
   displacement by the object's bounding-box diagonal expresses speed in
   "vehicle lengths per second", which stays consistent across camera zoom/distance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from src.config import MotionConfig
from src.detection.tracker import TrackState
from src.motion.calibration import HomographyCalibrator


@dataclass
class TrackKinematics:
    track_id: int
    class_name: str
    timestamp: float
    cx: float
    y2: float
    diag: float
    vx_px: float
    vy_px: float
    speed_norm: float             # body lengths / sec
    peak_speed_norm: float        # max speed_norm seen in recent window
    decel_norm: float             # peak deceleration (lengths / sec^2) in window
    heading_deg: Optional[float]  # None if moving too slowly for reliable heading
    heading_change_deg: float     # max heading deflection in window (degrees)
    aspect_ratio_delta: float     # relative change in w/h vs earlier in window
    speed_kmh: Optional[float] = None


def _wrap_angle_deg(delta: float) -> float:
    return (delta + 180.0) % 360.0 - 180.0


class KinematicsAnalyzer:
    """Computes and caches smoothed kinematics for active tracks."""

    def __init__(self, config: MotionConfig, calibrator: Optional[HomographyCalibrator] = None) -> None:
        self.config = config
        self.calibrator = calibrator
        self._ema_vel: Dict[int, Tuple[float, float]] = {}

    def compute(self, tracks: List[TrackState]) -> Dict[int, TrackKinematics]:
        out: Dict[int, TrackKinematics] = {}
        active_ids = set()

        for tr in tracks:
            active_ids.add(tr.track_id)
            kin = self._analyze_track(tr)
            if kin is not None:
                out[tr.track_id] = kin

        # Clean up stale EMA state
        for tid in list(self._ema_vel.keys()):
            if tid not in active_ids:
                del self._ema_vel[tid]

        return out

    def _analyze_track(self, tr: TrackState) -> Optional[TrackKinematics]:
        hist = tr.history
        if not hist:
            return None

        latest = hist[-1]
        if len(hist) < 2:
            return TrackKinematics(
                track_id=tr.track_id,
                class_name=tr.class_name,
                timestamp=latest.timestamp,
                cx=latest.cx,
                y2=latest.y2,
                diag=latest.diag,
                vx_px=0.0,
                vy_px=0.0,
                speed_norm=0.0,
                peak_speed_norm=0.0,
                decel_norm=0.0,
                heading_deg=None,
                heading_change_deg=0.0,
                aspect_ratio_delta=0.0,
                speed_kmh=None,
            )

        prev = hist[-2]
        dt = max(1e-3, latest.timestamp - prev.timestamp)
        raw_vx = (latest.cx - prev.cx) / dt
        raw_vy = (latest.y2 - prev.y2) / dt

        alpha = self.config.ema_alpha
        if tr.track_id in self._ema_vel:
            pvx, pvy = self._ema_vel[tr.track_id]
            vx = alpha * raw_vx + (1.0 - alpha) * pvx
            vy = alpha * raw_vy + (1.0 - alpha) * pvy
        else:
            vx, vy = raw_vx, raw_vy
        self._ema_vel[tr.track_id] = (vx, vy)

        speed_px = float(math.hypot(vx, vy))
        speed_norm = speed_px / max(latest.diag, 1.0)
        heading_deg = (
            math.degrees(math.atan2(vy, vx))
            if speed_norm >= self.config.min_speed_for_heading
            else None
        )

        # Window-level statistics for abrupt deceleration, heading deflection, aspect-ratio shift
        win_start = latest.timestamp - self.config.window_seconds
        win_obs = [o for o in hist if o.timestamp >= win_start]
        if len(win_obs) < 2:
            win_obs = list(hist)[-2:]

        # Window-level statistics using smoothed/strided intervals (>= 0.20s) to ignore 1-frame box jitter
        speeds_in_win: List[Tuple[float, float, Optional[float]]] = []
        j = 0
        for i in range(1, len(win_obs)):
            while j < i - 1 and (win_obs[i].timestamp - win_obs[j + 1].timestamp) >= 0.20:
                j += 1
            o0, o1 = win_obs[j], win_obs[i]
            seg_dt = o1.timestamp - o0.timestamp
            if seg_dt < 0.15:
                continue
            svx = (o1.cx - o0.cx) / seg_dt
            svy = (o1.y2 - o0.y2) / seg_dt
            snorm = math.hypot(svx, svy) / max(o1.diag, 1.0)
            shdg = math.degrees(math.atan2(svy, svx)) if snorm >= self.config.min_speed_for_heading else None
            speeds_in_win.append((o1.timestamp, snorm, shdg))

        peak_speed = max((s[1] for s in speeds_in_win), default=speed_norm)

        # Peak deceleration: largest positive drop from an earlier speed in window to a later speed
        decel_norm = 0.0
        for i in range(len(speeds_in_win)):
            t_i, s_i, _ = speeds_in_win[i]
            for j in range(i + 1, len(speeds_in_win)):
                t_j, s_j, _ = speeds_in_win[j]
                if s_i > s_j:
                    dt_ij = max(0.1, t_j - t_i)
                    decel_norm = max(decel_norm, (s_i - s_j) / dt_ij)

        # Max heading deflection among moving segments in window
        moving_hdgs = [s[2] for s in speeds_in_win if s[2] is not None]
        heading_change = 0.0
        if len(moving_hdgs) >= 2:
            base_h = moving_hdgs[0]
            for h in moving_hdgs[1:]:
                heading_change = max(heading_change, abs(_wrap_angle_deg(h - base_h)))

        # Aspect ratio shift (rollover / fallen motorcycle)
        baseline_ar = float(np.median([o.aspect_ratio for o in win_obs[: max(1, len(win_obs) // 2)]]))
        ar_delta = abs(latest.aspect_ratio - baseline_ar) / max(baseline_ar, 0.1)

        speed_kmh = None
        if self.calibrator is not None:
            speed_kmh = self.calibrator.speed_kmh((prev.cx, prev.y2), (latest.cx, latest.y2), dt)

        return TrackKinematics(
            track_id=tr.track_id,
            class_name=tr.class_name,
            timestamp=latest.timestamp,
            cx=latest.cx,
            y2=latest.y2,
            diag=latest.diag,
            vx_px=vx,
            vy_px=vy,
            speed_norm=speed_norm,
            peak_speed_norm=peak_speed,
            decel_norm=decel_norm,
            heading_deg=heading_deg,
            heading_change_deg=heading_change,
            aspect_ratio_delta=ar_delta,
            speed_kmh=speed_kmh,
        )
