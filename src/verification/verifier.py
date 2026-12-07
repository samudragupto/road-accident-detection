"""Multi-frame crop verifier (crash vs. normal) using YOLO classification.

Design notes:
- Runs ONLY on collision candidates (never on every frame), preserving 8 GB VRAM.
- If verifier.enabled is false or weights do not exist yet, the pipeline still
  runs and clearly marks incidents as unverified (verified=None).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.capture.ring_buffer import BufferedFrame
from src.config import VerifierConfig

logger = logging.getLogger(__name__)


def _decode_crop(bf: BufferedFrame, union_bbox: Tuple[float, float, float, float], pad_ratio: float = 0.25) -> Optional[np.ndarray]:
    arr = np.frombuffer(bf.jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    x1, y1, x2, y2 = union_bbox
    bw = max(10.0, x2 - x1)
    bh = max(10.0, y2 - y1)
    px = bw * pad_ratio
    py = bh * pad_ratio
    cx1 = max(0, int(x1 - px))
    cy1 = max(0, int(y1 - py))
    cx2 = min(w, int(x2 + px))
    cy2 = min(h, int(y2 + py))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return img[cy1:cy2, cx1:cx2]


class CrashVerifier:
    """Votes across K cropped frames around a collision candidate."""

    def __init__(self, config: VerifierConfig) -> None:
        self.config = config
        self.model: Optional[YOLO] = None
        self.crash_idx: int = 0

        if not config.enabled:
            logger.info("Verifier disabled in config; events will be marked unverified.")
            return

        weights = Path(config.model_path)
        if not weights.exists():
            logger.warning("Verifier weights not found at %s; running in unverified mode.", weights)
            return

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        logger.info("Loading crash verifier %s on %s...", weights, device)
        self.model = YOLO(str(weights))
        # Find index of 'crash' class (default 0 if alphabetically crash/normal)
        names = getattr(self.model, "names", {}) or {}
        for idx, name in names.items():
            if "crash" in str(name).lower() or "accident" in str(name).lower():
                self.crash_idx = int(idx)
                break

    @property
    def available(self) -> bool:
        return self.model is not None

    def verify(
        self,
        buffered_frames: List[BufferedFrame],
        union_bbox: Tuple[float, float, float, float],
    ) -> Tuple[Optional[bool], Optional[float]]:
        """Return (is_crash, mean_crash_prob). Returns (None, None) if unavailable."""
        if self.model is None or not buffered_frames:
            return None, None

        # Sample up to num_frames evenly from the most recent ~1.5s of buffer
        recent = buffered_frames[-max(self.config.num_frames * 3, 15) :]
        step = max(1, len(recent) // max(1, self.config.num_frames))
        chosen = recent[::step][-self.config.num_frames :]

        crops: List[np.ndarray] = []
        for bf in chosen:
            crop = _decode_crop(bf, union_bbox)
            if crop is not None:
                crops.append(crop)

        if not crops:
            return None, None

        results = self.model.predict(crops, verbose=False)
        probs: List[float] = []
        for res in results:
            if res.probs is not None:
                probs.append(float(res.probs.data[self.crash_idx].item()))

        if not probs:
            return None, None

        mean_prob = float(sum(probs) / len(probs))
        return mean_prob >= self.config.crash_prob_threshold, round(mean_prob, 3)
