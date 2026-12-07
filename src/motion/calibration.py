"""Optional 4-point homography calibration for real-world speed (km/h).

All core detection logic is calibration-free (normalized by vehicle box size).
When a user calibrates a fixed camera by clicking 4 road points of known
dimensions, this module maps image ground-contact points (cx, y2) to meters
on the road plane so the overlay and reports can also show km/h.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class HomographyCalibrator:
    """Maps image ground-contact pixels (x, y) to road-plane meters (X, Y)."""

    def __init__(self, image_points: List[List[float]], world_width_m: float, world_length_m: float) -> None:
        src = np.array(image_points, dtype=np.float32)
        dst = np.array(
            [
                [0.0, 0.0],
                [world_width_m, 0.0],
                [world_width_m, world_length_m],
                [0.0, world_length_m],
            ],
            dtype=np.float32,
        )
        self.H, _ = cv2.findHomography(src, dst)
        self.world_width_m = world_width_m
        self.world_length_m = world_length_m

    @classmethod
    def load(cls, source_id: str, calibrations_dir: str | Path = "data/calibrations") -> Optional["HomographyCalibrator"]:
        path = Path(calibrations_dir) / f"{source_id}.json"
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return cls(
                image_points=data["image_points"],
                world_width_m=float(data["world_width_m"]),
                world_length_m=float(data["world_length_m"]),
            )
        except Exception as exc:
            logger.warning("Failed to load calibration %s: %s", path, exc)
            return None

    def save(self, source_id: str, image_points: List[List[float]], calibrations_dir: str | Path = "data/calibrations") -> Path:
        out_dir = Path(calibrations_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{source_id}.json"
        payload = {
            "source_id": source_id,
            "image_points": image_points,
            "world_width_m": self.world_width_m,
            "world_length_m": self.world_length_m,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def pixel_to_meters(self, x: float, y: float) -> Tuple[float, float]:
        pt = np.array([[[x, y]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self.H)[0][0]
        return float(mapped[0]), float(mapped[1])

    def speed_kmh(self, p1: Tuple[float, float], p2: Tuple[float, float], dt: float) -> Optional[float]:
        if dt <= 1e-4:
            return None
        m1 = self.pixel_to_meters(p1[0], p1[1])
        m2 = self.pixel_to_meters(p2[0], p2[1])
        dist_m = float(np.hypot(m2[0] - m1[0], m2[1] - m1[1]))
        mps = dist_m / dt
        kmh = mps * 3.6
        # Sanity clamp against extreme perspective distortion far from calibrated quad
        if kmh > 250.0:
            return None
        return kmh
