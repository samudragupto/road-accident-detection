"""Accident type inference and severity scoring (0-100 + low/medium/high).

Severity formula (documented for judge Q&A):
  score = speed_pts (0..35)
        + vtype_pts (0..30, higher for pedestrians / two-wheelers / multi-vehicle)
        + person_down_pts (0 or 20, from on-demand YOLO-pose on triggered event)
        + fire_smoke_pts (0 or 15, from optional on-demand D-Fire detector)
  low: < 35 | medium: 35..69 | high: >= 70
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from ultralytics import YOLO

logger = logging.getLogger(__name__)

VRU_CLASSES = {"person", "bicycle", "motorcycle"}


@dataclass
class SeverityResult:
    accident_type: str
    score: int
    label: str  # "low", "medium", "high"
    person_on_ground: bool
    fire_smoke_detected: bool
    breakdown: Dict[str, int]


def infer_accident_type(
    class_names: Tuple[str, ...],
    is_single_vehicle: bool,
    aspect_ratio_delta: float = 0.0,
) -> str:
    if is_single_vehicle:
        return "rollover" if aspect_ratio_delta >= 0.4 else "single-vehicle"
    if len(class_names) > 2:
        return "multi-vehicle"
    cls_set = set(class_names)
    if "person" in cls_set:
        return "vehicle-pedestrian"
    if "motorcycle" in cls_set or "bicycle" in cls_set:
        return "two-wheeler"
    return "vehicle-vehicle"


class SeverityAnalyzer:
    """Computes accident type and severity using optional on-demand pose & fire models."""

    def __init__(
        self,
        pose_enabled: bool = False,
        pose_model_path: str = "models/yolo11s-pose.pt",
        fire_enabled: bool = False,
        fire_model_path: str = "models/fire_smoke.pt",
    ) -> None:
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.pose_model: Optional[YOLO] = None
        self.fire_model: Optional[YOLO] = None

        if pose_enabled:
            try:
                Path(pose_model_path).parent.mkdir(parents=True, exist_ok=True)
                self.pose_model = YOLO(pose_model_path)
            except Exception as exc:
                logger.warning("Could not load pose model (%s): %s", pose_model_path, exc)

        if fire_enabled:
            if Path(fire_model_path).exists():
                try:
                    self.fire_model = YOLO(fire_model_path)
                except Exception as exc:
                    logger.warning("Could not load fire/smoke model (%s): %s", fire_model_path, exc)
            else:
                logger.info("Fire/smoke weights not found at %s; skipping fire check.", fire_model_path)

    def _check_person_on_ground(self, frame: np.ndarray, bbox: Tuple[float, float, float, float]) -> bool:
        if self.pose_model is None:
            return False
        h, w = frame.shape[:2]
        x1 = max(0, int(bbox[0] - 40))
        y1 = max(0, int(bbox[1] - 40))
        x2 = min(w, int(bbox[2] + 40))
        y2 = min(h, int(bbox[3] + 40))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return False
        res = self.pose_model.predict(crop, device=self.device, verbose=False)
        if not res or res[0].keypoints is None or len(res[0].keypoints) == 0:
            return False
        # Check if any person's bounding box or shoulder-hip vector is more horizontal than vertical
        kpts = res[0].keypoints.xy.cpu().numpy()
        for person_kpts in kpts:
            if len(person_kpts) >= 13:
                # 5,6 = shoulders; 11,12 = hips
                sh = person_kpts[5:7].mean(axis=0)
                hp = person_kpts[11:13].mean(axis=0)
                if sh.sum() > 0 and hp.sum() > 0:
                    dx = abs(float(sh[0] - hp[0]))
                    dy = abs(float(sh[1] - hp[1]))
                    if dx > dy * 1.2:
                        return True
        return False

    def _check_fire_smoke(self, frame: np.ndarray) -> bool:
        if self.fire_model is None:
            return False
        res = self.fire_model.predict(frame, conf=0.35, device=self.device, verbose=False)
        return bool(res and res[0].boxes is not None and len(res[0].boxes) > 0)

    def evaluate(
        self,
        frame: np.ndarray,
        class_names: Tuple[str, ...],
        union_bbox: Tuple[float, float, float, float],
        peak_speed_norm: float,
        is_single_vehicle: bool,
        aspect_ratio_delta: float = 0.0,
    ) -> SeverityResult:
        acc_type = infer_accident_type(class_names, is_single_vehicle, aspect_ratio_delta)

        # 1. Speed component (0..35)
        speed_pts = int(min(35, round((peak_speed_norm / 2.5) * 35)))

        # 2. Road user / count component (0..30)
        vru_count = sum(1 for c in class_names if c in VRU_CLASSES)
        vtype_pts = min(30, 10 + 5 * len(class_names) + 10 * vru_count)

        # 3. Person on ground (0 or 20)
        person_down = self._check_person_on_ground(frame, union_bbox)
        person_pts = 20 if person_down else 0

        # 4. Fire / smoke (0 or 15)
        fire_smoke = self._check_fire_smoke(frame)
        fire_pts = 15 if fire_smoke else 0

        total = int(min(100, speed_pts + vtype_pts + person_pts + fire_pts))
        if total >= 70:
            label = "high"
        elif total >= 35:
            label = "medium"
        else:
            label = "low"

        return SeverityResult(
            accident_type=acc_type,
            score=total,
            label=label,
            person_on_ground=person_down,
            fire_smoke_detected=fire_smoke,
            breakdown={
                "speed": speed_pts,
                "road_users": vtype_pts,
                "person_down": person_pts,
                "fire_smoke": fire_pts,
            },
        )
