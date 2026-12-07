"""Multi-cue collision candidate detector (vehicle-vehicle, pedestrian, single-vehicle).

Why multi-cue instead of box overlap alone?
From a CCTV perspective, vehicles constantly occlude each other (overlap in 2D)
without colliding. Requiring multiple independent cues to agree within a short
time window eliminates almost all perspective-overlap false positives:
  1. Convergence & proximity/overlap (tracks approaching and touching/close)
  2. Abrupt kinematics change (sudden deceleration or sharp heading deflection)
  3. Abnormal aftermath (post-impact stop, rollover aspect-ratio flip, or person down)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

from src.config import MotionConfig
from src.detection.tracker import TrackState
from src.motion.kinematics import TrackKinematics

VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck", "bicycle"}


@dataclass
class CollisionCandidate:
    timestamp: float
    track_ids: Tuple[int, ...]
    class_names: Tuple[str, ...]
    center_px: Tuple[float, float]
    union_bbox: Tuple[float, float, float, float]
    score: float
    cues: Dict[str, float]
    is_single_vehicle: bool = False


def _bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def _union_box(boxes: List[Tuple[float, float, float, float]]) -> Tuple[float, float, float, float]:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


class CollisionAnalyzer:
    """Evaluates track pairs and single vehicles for multi-cue collision candidates."""

    def __init__(self, config: MotionConfig) -> None:
        self.config = config

    def evaluate(
        self,
        tracks: List[TrackState],
        kinematics: Dict[int, TrackKinematics],
        timestamp: float,
        frame_shape: Tuple[int, int] | None = None,
    ) -> List[CollisionCandidate]:
        candidates: List[CollisionCandidate] = []
        track_map = {t.track_id: t for t in tracks if t.latest is not None}
        ids = sorted(k for k in track_map if k in kinematics)

        # 1. Pairwise multi-cue evaluation
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                tid_a, tid_b = ids[i], ids[j]
                tr_a, tr_b = track_map[tid_a], track_map[tid_b]
                kin_a, kin_b = kinematics[tid_a], kinematics[tid_b]

                # Skip person-person pairs (crowds/pedestrians walking past each other)
                if tr_a.class_name == "person" and tr_b.class_name == "person":
                    continue

                cand = self._evaluate_pair(tr_a, tr_b, kin_a, kin_b, timestamp)
                if cand is not None:
                    candidates.append(cand)

        # 2. Single-vehicle crash evaluation (lower priority, stricter aftermath + kinematics)
        if not candidates:
            for tid in ids:
                tr = track_map[tid]
                if tr.class_name not in VEHICLE_CLASSES:
                    continue
                cand = self._evaluate_single(tr, kinematics[tid], timestamp, frame_shape=frame_shape)
                if cand is not None:
                    candidates.append(cand)

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates

    def _evaluate_pair(
        self,
        tr_a: TrackState,
        tr_b: TrackState,
        kin_a: TrackKinematics,
        kin_b: TrackKinematics,
        timestamp: float,
    ) -> CollisionCandidate | None:
        obs_a, obs_b = tr_a.latest, tr_b.latest
        assert obs_a is not None and obs_b is not None

        # Require at least 0.5s of track history so newly-entered jittery boxes don't false-trigger
        if len(tr_a.history) < 6 or len(tr_b.history) < 6:
            return None
        if (obs_a.timestamp - tr_a.history[0].timestamp) < 0.45 or (obs_b.timestamp - tr_b.history[0].timestamp) < 0.45:
            return None

        mean_diag = max(1.0, 0.5 * (obs_a.diag + obs_b.diag))
        dx = obs_b.cx - obs_a.cx
        dy = obs_b.y2 - obs_a.y2
        dist = math.hypot(dx, dy)
        dist_norm = dist / mean_diag
        iou = _bbox_iou(obs_a.bbox, obs_b.bbox)

        # Require genuine close contact (box overlap or very small normalized gap)
        if dist_norm > self.config.convergence_dist_norm and iou <= 0.01:
            return None
        if iou <= 0.005 and dist_norm > 0.95:
            return None

        # Cue 1: Convergence (relative velocity toward each other or active overlap)
        if dist > 1e-3:
            ux, uy = dx / dist, dy / dist
            rel_vx = kin_a.vx_px - kin_b.vx_px
            rel_vy = kin_a.vy_px - kin_b.vy_px
            closing_speed_norm = (rel_vx * ux + rel_vy * uy) / mean_diag
        else:
            closing_speed_norm = 0.0

        prox_score = max(0.0, 1.0 - dist_norm / max(self.config.convergence_dist_norm, 0.1))
        close_score = min(1.0, max(0.0, closing_speed_norm / max(self.config.closing_speed_norm, 0.1)))
        overlap_score = min(1.0, iou * 5.0)
        conv_cue = max(prox_score * 0.5 + close_score * 0.5, overlap_score)

        # Require either genuine approach or meaningful overlap
        if closing_speed_norm < self.config.closing_speed_norm * 0.5 and iou < 0.03:
            return None

        # Cue 2: Abrupt kinematics change (deceleration or heading deflection)
        decel_max = max(kin_a.decel_norm, kin_b.decel_norm)
        hdg_max = max(kin_a.heading_change_deg, kin_b.heading_change_deg)
        decel_cue = min(1.0, decel_max / max(self.config.abrupt_decel_norm, 0.1))
        hdg_cue = min(1.0, hdg_max / max(self.config.abrupt_heading_deg, 1.0))
        kin_cue = max(decel_cue, hdg_cue)

        if kin_cue < 0.65:
            return None

        # Cue 3: Abnormal aftermath (stopped after moving, rollover aspect-ratio shift, or pedestrian-car impact)
        both_stationary = (
            kin_a.speed_norm <= self.config.stationary_speed_norm
            and kin_b.speed_norm <= self.config.stationary_speed_norm
            and (kin_a.peak_speed_norm > self.config.stationary_speed_norm * 2.5 or kin_b.peak_speed_norm > self.config.stationary_speed_norm * 2.5)
        )
        ar_shift = max(kin_a.aspect_ratio_delta, kin_b.aspect_ratio_delta)
        ar_cue = min(1.0, ar_shift / max(self.config.aspect_ratio_delta, 0.1))
        # Only treat person overlap as aftermath when paired with a 4-wheeler (not a rider on their own bike)
        heavy_classes = {"car", "bus", "truck"}
        ped_car_impact = (
            1.0
            if (
                "person" in (tr_a.class_name, tr_b.class_name)
                and bool(heavy_classes & {tr_a.class_name, tr_b.class_name})
                and iou > 0.05
            )
            else 0.0
        )
        aftermath_cue = max(1.0 if both_stationary else 0.0, ar_cue, ped_car_impact)

        # Require all three cues (convergence + abrupt kinematics + abnormal aftermath)
        if conv_cue < 0.35 or aftermath_cue < 0.45:
            return None

        score = 0.35 * conv_cue + 0.40 * kin_cue + 0.25 * aftermath_cue
        if score < 0.55:
            return None

        return CollisionCandidate(
            timestamp=timestamp,
            track_ids=(tr_a.track_id, tr_b.track_id),
            class_names=(tr_a.class_name, tr_b.class_name),
            center_px=(0.5 * (obs_a.cx + obs_b.cx), 0.5 * (obs_a.y2 + obs_b.y2)),
            union_bbox=_union_box([obs_a.bbox, obs_b.bbox]),
            score=float(score),
            cues={
                "conv": round(conv_cue, 2),
                "kin": round(kin_cue, 2),
                "aftermath": round(aftermath_cue, 2),
                "decel": round(decel_max, 2),
                "hdg_deg": round(hdg_max, 1),
            },
            is_single_vehicle=False,
        )

    def _evaluate_single(
        self,
        tr: TrackState,
        kin: TrackKinematics,
        timestamp: float,
        frame_shape: Tuple[int, int] | None = None,
    ) -> CollisionCandidate | None:
        obs = tr.latest
        assert obs is not None

        # Ignore vehicles clipping the frame border (box shrinking at edge fakes aspect-ratio/decel)
        if frame_shape is not None:
            fh, fw = frame_shape[:2]
            x1, y1, x2, y2 = obs.bbox
            if x1 <= 6 or y1 <= 6 or x2 >= fw - 6 or y2 >= fh - 6:
                return None

        if len(tr.history) < 6 or (obs.timestamp - tr.history[0].timestamp) < 0.45:
            return None

        # Must have been moving meaningfully and then suffered BOTH abrupt kinematics AND aftermath
        if kin.peak_speed_norm < self.config.stationary_speed_norm * 3.0:
            return None

        decel_cue = min(1.0, kin.decel_norm / max(self.config.abrupt_decel_norm * 1.25, 0.1))
        hdg_cue = min(1.0, kin.heading_change_deg / max(self.config.abrupt_heading_deg * 1.3, 1.0))
        kin_cue = max(decel_cue, hdg_cue)

        ar_cue = min(1.0, kin.aspect_ratio_delta / max(self.config.aspect_ratio_delta, 0.1))
        stopped = 1.0 if kin.speed_norm <= self.config.stationary_speed_norm else 0.0
        aftermath_cue = 0.5 * ar_cue + 0.5 * stopped

        if kin_cue < 0.85 or aftermath_cue < 0.70:
            return None

        score = 0.55 * kin_cue + 0.45 * aftermath_cue
        return CollisionCandidate(
            timestamp=timestamp,
            track_ids=(tr.track_id,),
            class_names=(tr.class_name,),
            center_px=(obs.cx, obs.y2),
            union_bbox=obs.bbox,
            score=float(score * 0.9),  # Slightly lower priority than multi-vehicle collisions
            cues={
                "conv": 0.0,
                "kin": round(kin_cue, 2),
                "aftermath": round(aftermath_cue, 2),
                "decel": round(kin.decel_norm, 2),
                "hdg_deg": round(kin.heading_change_deg, 1),
            },
            is_single_vehicle=True,
        )
