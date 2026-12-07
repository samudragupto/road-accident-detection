"""Near-miss detection (Time-to-Collision) and spatial risk heatmap accumulator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.detection.tracker import TrackState
from src.motion.kinematics import TrackKinematics


@dataclass
class NearMissEvent:
    timestamp: float
    track_ids: Tuple[int, int]
    ttc_sec: float
    center_px: Tuple[float, float]


class NearMissTracker:
    """Computes TTC for converging pairs and accumulates a spatial risk heatmap."""

    def __init__(
        self,
        ttc_threshold_sec: float = 1.5,
        max_dist_norm: float = 3.0,
        cooldown_sec: float = 6.0,
        grid_shape: Tuple[int, int] = (36, 64),
    ) -> None:
        self.ttc_threshold_sec = ttc_threshold_sec
        self.max_dist_norm = max_dist_norm
        self.cooldown_sec = cooldown_sec
        self.heatmap = np.zeros(grid_shape, dtype=np.float32)
        self._pair_cooldowns: Dict[Tuple[int, int], float] = {}

    def update(
        self,
        tracks: List[TrackState],
        kinematics: Dict[int, TrackKinematics],
        frame_shape: Tuple[int, int],
        timestamp: float,
        exclude_pairs: set[Tuple[int, int]] | None = None,
    ) -> List[NearMissEvent]:
        exclude_pairs = exclude_pairs or set()
        h, w = frame_shape[:2]
        track_map = {t.track_id: t for t in tracks if t.latest is not None}
        ids = sorted(k for k in track_map if k in kinematics)
        events: List[NearMissEvent] = []

        # Prune old cooldowns
        self._pair_cooldowns = {
            pair: ts for pair, ts in self._pair_cooldowns.items() if (timestamp - ts) <= self.cooldown_sec
        }

        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a_id, b_id = ids[i], ids[j]
                pair = (a_id, b_id)
                if pair in exclude_pairs or pair in self._pair_cooldowns:
                    continue

                tr_a, tr_b = track_map[a_id], track_map[b_id]
                if tr_a.class_name == "person" and tr_b.class_name == "person":
                    continue

                obs_a, obs_b = tr_a.latest, tr_b.latest
                kin_a, kin_b = kinematics[a_id], kinematics[b_id]
                assert obs_a is not None and obs_b is not None

                mean_diag = max(1.0, 0.5 * (obs_a.diag + obs_b.diag))
                dx = obs_b.cx - obs_a.cx
                dy = obs_b.y2 - obs_a.y2
                dist = math.hypot(dx, dy)
                if dist < 1e-3 or (dist / mean_diag) > self.max_dist_norm:
                    continue

                ux, uy = dx / dist, dy / dist
                closing_px_s = (kin_a.vx_px - kin_b.vx_px) * ux + (kin_a.vy_px - kin_b.vy_px) * uy
                if closing_px_s <= 0.25 * mean_diag:
                    continue

                ttc = dist / closing_px_s
                if 0.0 < ttc <= self.ttc_threshold_sec:
                    cx = 0.5 * (obs_a.cx + obs_b.cx)
                    cy = 0.5 * (obs_a.y2 + obs_b.y2)
                    self._pair_cooldowns[pair] = timestamp
                    self._accumulate(cx, cy, w, h, weight=max(0.5, self.ttc_threshold_sec - ttc))
                    events.append(NearMissEvent(timestamp=timestamp, track_ids=pair, ttc_sec=round(ttc, 2), center_px=(cx, cy)))

        return events

    def _accumulate(self, cx: float, cy: float, width: int, height: int, weight: float = 1.0) -> None:
        gh, gw = self.heatmap.shape
        gx = int(np.clip((cx / max(1, width)) * gw, 0, gw - 1))
        gy = int(np.clip((cy / max(1, height)) * gh, 0, gh - 1))
        self.heatmap[gy, gx] += weight

    def render_overlay(self, frame: np.ndarray, alpha: float = 0.35) -> np.ndarray:
        if float(self.heatmap.max()) <= 0.0:
            return frame
        h, w = frame.shape[:2]
        norm = (self.heatmap / self.heatmap.max() * 255.0).astype(np.uint8)
        up = cv2.resize(norm, (w, h), interpolation=cv2.INTER_CUBIC)
        up = cv2.GaussianBlur(up, (21, 21), 0)
        colored = cv2.applyColorMap(up, cv2.COLORMAP_JET)
        mask = up > 12
        out = frame.copy()
        out[mask] = cv2.addWeighted(frame[mask], 1.0 - alpha, colored[mask], alpha, 0)
        return out
