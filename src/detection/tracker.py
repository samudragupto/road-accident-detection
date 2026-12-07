"""YOLO11s detector + ByteTrack/BoT-SORT tracker with per-track history.

Design notes:
- Uses PyTorch FP16 (half=True) on CUDA by default because it works reliably
  on Windows RTX 4060 without TensorRT build issues. An optional .engine path
  can still be configured in config.yaml.
- Stores ground-contact points (bottom-center of bounding box: (cx, y2)) and
  capture timestamps so downstream motion analysis is independent of frame rate.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
from ultralytics import YOLO

from src.config import DetectorConfig

logger = logging.getLogger(__name__)

COCO_ROAD_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass
class TrackObservation:
    timestamp: float
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    cx: float                                # ground-contact x
    y2: float                                # ground-contact y (bottom of box)
    width: float
    height: float
    diag: float
    aspect_ratio: float                      # width / max(height, 1.0)
    confidence: float


@dataclass
class TrackState:
    track_id: int
    class_id: int
    class_name: str
    history: Deque[TrackObservation] = field(default_factory=lambda: deque(maxlen=180))
    last_seen: float = 0.0

    @property
    def latest(self) -> Optional[TrackObservation]:
        return self.history[-1] if self.history else None


class DetectorTracker:
    """Wraps Ultralytics YOLO detection + tracking and maintains TrackState history."""

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.use_half = bool(config.half and self.device.startswith("cuda"))

        model_ref = self._resolve_model_ref(config)
        logger.info("Loading detector %s on %s (half=%s)...", model_ref, self.device, self.use_half)
        self.model = YOLO(model_ref)
        self.tracks: Dict[int, TrackState] = {}

    @staticmethod
    def _resolve_model_ref(config: DetectorConfig) -> str:
        if config.engine_path and Path(config.engine_path).exists():
            return config.engine_path
        local_pt = Path(config.model_path)
        if local_pt.exists():
            return str(local_pt)
        # Ensure parent folder exists; Ultralytics downloads standard weights like yolo11s.pt
        local_pt.parent.mkdir(parents=True, exist_ok=True)
        return str(local_pt)

    def update(self, frame: np.ndarray, timestamp: float) -> List[TrackState]:
        """Run detection + tracking on a single frame and update track histories."""
        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.config.tracker,
            classes=self.config.classes,
            conf=self.config.conf,
            iou=self.config.iou,
            imgsz=self.config.imgsz,
            half=self.use_half,
            device=self.device,
            verbose=False,
        )

        active_ids: List[int] = []
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            ids = (
                boxes.id.cpu().numpy().astype(int)
                if boxes.id is not None
                else np.arange(len(xyxy), dtype=int)
            )

            for box, conf, cls_id, tid in zip(xyxy, confs, clss, ids):
                x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                w = max(1.0, x2 - x1)
                h = max(1.0, y2 - y1)
                diag = float(np.hypot(w, h))
                obs = TrackObservation(
                    timestamp=timestamp,
                    bbox=(x1, y1, x2, y2),
                    cx=0.5 * (x1 + x2),
                    y2=y2,
                    width=w,
                    height=h,
                    diag=diag,
                    aspect_ratio=w / h,
                    confidence=float(conf),
                )

                track = self.tracks.get(int(tid))
                if track is None:
                    cls_name = COCO_ROAD_NAMES.get(int(cls_id), f"cls_{cls_id}")
                    track = TrackState(track_id=int(tid), class_id=int(cls_id), class_name=cls_name)
                    self.tracks[int(tid)] = track

                track.history.append(obs)
                track.last_seen = timestamp
                self._prune_track_history(track, timestamp)
                active_ids.append(int(tid))

        self._prune_stale_tracks(timestamp)
        return [self.tracks[tid] for tid in active_ids if tid in self.tracks]

    def _prune_track_history(self, track: TrackState, now: float) -> None:
        cutoff = now - self.config.track_history_seconds
        while len(track.history) > 2 and track.history[0].timestamp < cutoff:
            track.history.popleft()

    def _prune_stale_tracks(self, now: float) -> None:
        stale_cutoff = now - max(5.0, self.config.track_history_seconds * 2.0)
        stale_ids = [tid for tid, tr in self.tracks.items() if tr.last_seen < stale_cutoff]
        for tid in stale_ids:
            del self.tracks[tid]
