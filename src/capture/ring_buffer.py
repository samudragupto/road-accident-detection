"""RAM-safe rolling buffer storing JPEG-encoded frames with capture timestamps.

Why JPEG instead of raw BGR arrays?
10 seconds of 1080p @ 30 fps raw BGR is ~1.86 GB in RAM. On a 16 GB laptop, that
leaves almost no headroom for PyTorch, OpenCV, and Windows. Encoding each frame
as JPEG (quality ~80) shrinks 10 seconds of buffer to ~30-60 MB while keeping
evidence clips crisp.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class BufferedFrame:
    timestamp: float
    jpeg_bytes: bytes
    width: int
    height: int


class RingBuffer:
    """Thread-safe rolling buffer of JPEG-compressed frames."""

    def __init__(self, max_seconds: float = 10.0, expected_fps: float = 25.0, jpeg_quality: int = 80) -> None:
        maxlen = max(10, int(round(max_seconds * expected_fps)))
        self._max_seconds = max_seconds
        self._jpeg_quality = int(np.clip(jpeg_quality, 30, 95))
        self._buffer: Deque[BufferedFrame] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def push(self, frame: np.ndarray, timestamp: float) -> None:
        """Encode a BGR frame to JPEG and append it to the rolling buffer."""
        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality],
        )
        if not ok:
            return
        h, w = frame.shape[:2]
        item = BufferedFrame(
            timestamp=timestamp,
            jpeg_bytes=encoded.tobytes(),
            width=w,
            height=h,
        )
        with self._lock:
            self._buffer.append(item)
            # Also prune frames strictly older than max_seconds in case FPS spikes
            cutoff = timestamp - self._max_seconds
            while len(self._buffer) > 1 and self._buffer[0].timestamp < cutoff:
                self._buffer.popleft()

    def snapshot(self) -> List[BufferedFrame]:
        """Return a shallow copy of all buffered frames in chronological order."""
        with self._lock:
            return list(self._buffer)

    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._buffer)

    def memory_bytes(self) -> int:
        """Return total JPEG payload bytes currently held in RAM."""
        with self._lock:
            return sum(len(item.jpeg_bytes) for item in self._buffer)
