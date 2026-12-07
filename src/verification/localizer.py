"""On-demand YOLO11s CCTV Accident Localizer for pixel-accurate red bounding boxes.

Runs ONLY on motion-triggered candidates and during the brief confirmed alert
window (never continuously on normal traffic frames), keeping 8 GB VRAM safe
while snapping the red accident box accurately onto the real collision site.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from ultralytics import YOLO

logger = logging.getLogger(__name__)


def _box_center_dist(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    acx, acy = 0.5 * (a[0] + a[2]), 0.5 * (a[1] + a[3])
    bcx, bcy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
    return float(np.hypot(acx - bcx, acy - bcy))


class AccidentLocalizer:
    """Wraps models/accident_localizer.pt (class 0 = accident) for accurate box localization."""

    def __init__(self, model_path: str = "models/accident_localizer.pt", conf: float = 0.30) -> None:
        self.conf = conf
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model: Optional[YOLO] = None

        p = Path(model_path)
        if p.exists():
            logger.info("Loading accident localizer %s on %s...", p, self.device)
            self.model = YOLO(str(p))
        else:
            logger.info("Accident localizer weights not found at %s; using track union box.", p)

    @property
    def available(self) -> bool:
        return self.model is not None

    def localize(
        self,
        frame: np.ndarray,
        hint_bbox: Optional[Tuple[float, float, float, float]] = None,
    ) -> Optional[Tuple[Tuple[float, float, float, float], float]]:
        """Return ((x1, y1, x2, y2), confidence) for the best detected 'accident' region, or None."""
        if self.model is None:
            return None
        res = self.model.predict(
            frame,
            classes=[0],  # 0 = accident
            conf=self.conf,
            imgsz=640,
            device=self.device,
            verbose=False,
        )
        if not res or res[0].boxes is None or len(res[0].boxes) == 0:
            return None

        xyxy = res[0].boxes.xyxy.cpu().numpy()
        confs = res[0].boxes.conf.cpu().numpy()

        best_idx = 0
        if hint_bbox is not None and len(xyxy) > 1:
            best_score = -1e9
            for i, (b, c) in enumerate(zip(xyxy, confs)):
                box = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                dist = _box_center_dist(box, hint_bbox)
                score = float(c) - 0.001 * dist
                if score > best_score:
                    best_score = score
                    best_idx = i
        else:
            best_idx = int(np.argmax(confs))

        b = xyxy[best_idx]
        return (float(b[0]), float(b[1]), float(b[2]), float(b[3])), float(confs[best_idx])
