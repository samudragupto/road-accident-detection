"""Unified video source abstraction for webcam, RTSP/HTTP, YouTube Live, and files.

All four live demo setups and both file modes ("simulate_live" and "offline")
go through this single VideoSource class so downstream detection, tracking, and
motion analysis never care where frames came from.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.config import SourceConfig

logger = logging.getLogger(__name__)


class ConnectionState(str, Enum):
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    OFFLINE = "offline"
    EOF = "eof"


@dataclass
class FramePacket:
    frame: np.ndarray
    timestamp: float
    frame_index: int
    source_id: str
    loop_generation: int = 0


def _is_youtube_url(uri: str) -> bool:
    lower = uri.lower()
    return "youtube.com/" in lower or "youtu.be/" in lower


def _resolve_youtube_stream(url: str) -> str:
    """Resolve a YouTube Live / video URL to a direct stream URL using yt-dlp."""
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "-g",
        "-f",
        "bestvideo[height<=720][ext=mp4]/best[ext=mp4]/best",
        "--no-playlist",
        url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=True)
    lines = [ln.strip() for ln in result.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError(f"yt-dlp returned no stream URL for {url}")
    return lines[0]


def _parse_uri(uri: str | int) -> str | int:
    if isinstance(uri, int):
        return uri
    s = str(uri).strip()
    if s.isdigit():
        return int(s)
    return s


class VideoSource:
    """Unified capture source with threaded latest-frame reads for live/simulated streams."""

    def __init__(self, config: SourceConfig, max_width: int = 1280) -> None:
        self.config = config
        self.max_width = max_width
        self.uri = _parse_uri(config.uri)
        self.mode = config.mode

        self._cap: Optional[cv2.VideoCapture] = None
        self._state: ConnectionState = ConnectionState.CONNECTING
        self._state_lock = threading.Lock()

        self._frame_lock = threading.Lock()
        self._latest_packet: Optional[FramePacket] = None
        self._last_consumed_seq: int = -1
        self._seq_counter: int = 0
        self._loop_generation: int = 0

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._native_fps: float = 30.0

    @property
    def state(self) -> ConnectionState:
        with self._state_lock:
            return self._state

    @state.setter
    def state(self, value: ConnectionState) -> None:
        with self._state_lock:
            self._state = value

    @property
    def native_fps(self) -> float:
        return self._native_fps

    def start(self) -> None:
        """Open the source and start the background reader thread (except offline mode)."""
        self._stop_event.clear()
        if self.mode == "offline":
            self._open_capture()
            return

        self._thread = threading.Thread(
            target=self._reader_loop,
            name=f"VideoSource-{self.config.id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the reader thread and release OpenCV VideoCapture."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._release_capture()
        if self.state != ConnectionState.EOF:
            self.state = ConnectionState.OFFLINE

    def read(self, timeout: float = 0.05) -> Optional[FramePacket]:
        """Return the next frame.

        - In `offline` mode: reads every frame sequentially (returns None at EOF).
        - In `live` / `simulate_live` mode: returns the most recent unconsumed frame,
          never building a backlog.
        """
        if self.mode == "offline":
            return self._read_offline_frame()

        deadline = time.monotonic() + timeout
        while not self._stop_event.is_set():
            with self._frame_lock:
                pkt = self._latest_packet
                if pkt is not None and pkt.frame_index > self._last_consumed_seq:
                    self._last_consumed_seq = pkt.frame_index
                    return pkt
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.003)
        return None

    def _open_capture(self) -> bool:
        self._release_capture()
        target = self.uri
        if isinstance(target, str):
            if _is_youtube_url(target):
                try:
                    logger.info("[%s] Resolving YouTube stream URL...", self.config.id)
                    target = _resolve_youtube_stream(target)
                except Exception as exc:
                    logger.warning("[%s] YouTube resolution failed: %s", self.config.id, exc)
                    return False
            elif not target.startswith(("rtsp://", "http://", "https://")):
                # Local file path
                if not Path(target).exists():
                    logger.error("[%s] Video file not found: %s", self.config.id, target)
                    return False

        if isinstance(target, int):
            # Prefer DirectShow on Windows for fast webcam startup
            cap = cv2.VideoCapture(target, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(target)
        else:
            cap = cv2.VideoCapture(target)

        if not cap.isOpened():
            cap.release()
            return False

        # Minimize internal OpenCV buffer for live streams
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps = cap.get(cv2.CAP_PROP_FPS)
        self._native_fps = fps if fps and 1.0 <= fps <= 120.0 else 30.0
        self._cap = cap
        self.state = ConnectionState.CONNECTED
        logger.info("[%s] Connected (%.1f fps)", self.config.id, self._native_fps)
        return True

    def _release_capture(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Apply optional per-source ROI crop and max-width downscaling."""
        roi = self.config.roi
        if roi is not None and len(roi) == 4:
            h, w = frame.shape[:2]
            x1 = max(0, min(w - 1, int(roi[0] * w)))
            y1 = max(0, min(h - 1, int(roi[1] * h)))
            x2 = max(x1 + 1, min(w, int(roi[2] * w)))
            y2 = max(y1 + 1, min(h, int(roi[3] * h)))
            frame = frame[y1:y2, x1:x2]

        if self.max_width > 0 and frame.shape[1] > self.max_width:
            scale = self.max_width / float(frame.shape[1])
            new_h = max(2, int(round(frame.shape[0] * scale)))
            frame = cv2.resize(frame, (self.max_width, new_h), interpolation=cv2.INTER_AREA)
        return frame

    def _read_offline_frame(self) -> Optional[FramePacket]:
        if self._cap is None or not self._cap.isOpened():
            self.state = ConnectionState.EOF
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            self.state = ConnectionState.EOF
            return None
        processed = self._preprocess(frame)
        # In offline mode, use deterministic media timestamps so evaluation matches video time
        ts = self._seq_counter / max(1.0, self._native_fps)
        pkt = FramePacket(
            frame=processed,
            timestamp=ts,
            frame_index=self._seq_counter,
            source_id=self.config.id,
        )
        self._seq_counter += 1
        return pkt

    def _reader_loop(self) -> None:
        backoff = self.config.reconnect_initial_sec
        frame_interval = 1.0 / max(1.0, self._native_fps)
        next_frame_t = time.monotonic()

        while not self._stop_event.is_set():
            if self._cap is None or not self._cap.isOpened():
                self.state = ConnectionState.RECONNECTING
                if not self._open_capture():
                    logger.warning("[%s] Reconnecting in %.1fs...", self.config.id, backoff)
                    self._stop_event.wait(backoff)
                    backoff = min(self.config.reconnect_max_sec, backoff * 2.0)
                    continue
                backoff = self.config.reconnect_initial_sec
                frame_interval = 1.0 / max(1.0, self._native_fps)
                next_frame_t = time.monotonic()

            if self.mode == "simulate_live":
                now = time.monotonic()
                if now < next_frame_t:
                    time.sleep(min(0.01, next_frame_t - now))
                    continue
                # If we fell behind, advance clock without bursting old frames
                next_frame_t = max(now, next_frame_t + frame_interval)

            ok, frame = self._cap.read()
            if not ok or frame is None:
                if self.mode == "simulate_live" and isinstance(self.uri, str) and not self.uri.startswith(("rtsp://", "http://", "https://")):
                    if self.config.loop:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self._loop_generation += 1
                        next_frame_t = time.monotonic()
                        continue
                    # End of local file in simulate_live mode
                    self.state = ConnectionState.EOF
                    self._stop_event.set()
                    break
                logger.warning("[%s] Stream read failed; triggering reconnect.", self.config.id)
                self._release_capture()
                self.state = ConnectionState.RECONNECTING
                continue

            capture_ts = time.monotonic()
            processed = self._preprocess(frame)
            with self._frame_lock:
                self._latest_packet = FramePacket(
                    frame=processed,
                    timestamp=capture_ts,
                    frame_index=self._seq_counter,
                    source_id=self.config.id,
                    loop_generation=self._loop_generation,
                )
                self._seq_counter += 1
