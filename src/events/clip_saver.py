"""Evidence clip (~10s pre + ~10s post) and snapshot saver using ffmpeg H.264.

Why ffmpeg instead of OpenCV VideoWriter('mp4v')?
OpenCV's default 'mp4v' codec is MPEG-4 Part 2, which Chrome/Edge <video> tags
refuse to play. Encoding via ffmpeg with libx264 + yuv420p + faststart produces
universally playable MP4 clips for the dashboard.
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, List, Optional

import cv2
import numpy as np

from src.capture.ring_buffer import BufferedFrame

logger = logging.getLogger(__name__)


def save_snapshot(frame: np.ndarray, out_path: Path, quality: int = 90) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return out_path


def encode_frames_to_h264_mp4(
    frames: List[BufferedFrame],
    out_path: Path,
    fps: float = 20.0,
) -> Optional[Path]:
    """Decode JPEG BufferedFrames and encode them into an H.264 MP4 via ffmpeg."""
    if not frames:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Estimate actual FPS from timestamps if available
    if len(frames) >= 2:
        span = max(0.5, frames[-1].timestamp - frames[0].timestamp)
        est_fps = len(frames) / span
        fps = float(np.clip(est_fps, 5.0, 30.0))

    with tempfile.TemporaryDirectory(prefix="clip_") as tmpdir:
        tmp_path = Path(tmpdir)
        for idx, bf in enumerate(frames):
            (tmp_path / f"frame_{idx:05d}.jpg").write_bytes(bf.jpeg_bytes)

        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            f"{fps:.2f}",
            "-i",
            str(tmp_path / "frame_%05d.jpg"),
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "24",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        try:
            subprocess.run(cmd, check=True, timeout=60)
            return out_path
        except Exception as exc:
            logger.error("ffmpeg clip encoding failed for %s: %s", out_path, exc)
            return None


class PostEventClipRecorder:
    """Collects post-event frames for N seconds and encodes pre+post clip in background."""

    def __init__(
        self,
        event_id: str,
        pre_frames: List[BufferedFrame],
        out_path: Path,
        post_seconds: float = 10.0,
        jpeg_quality: int = 80,
        on_complete: Optional[Callable[[str, Optional[Path]], None]] = None,
    ) -> None:
        self.event_id = event_id
        self.pre_frames = list(pre_frames)
        self.post_frames: List[BufferedFrame] = []
        self.out_path = out_path
        self.post_seconds = post_seconds
        self.jpeg_quality = jpeg_quality
        self.on_complete = on_complete
        self.start_ts: Optional[float] = None
        self.finished = False
        self._lock = threading.Lock()

    def push_frame(self, frame: np.ndarray, timestamp: float) -> bool:
        """Append a post-event frame. Returns True once post_seconds has elapsed."""
        with self._lock:
            if self.finished:
                return True
            if self.start_ts is None:
                self.start_ts = timestamp
            ok, enc = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
            if ok:
                h, w = frame.shape[:2]
                self.post_frames.append(BufferedFrame(timestamp=timestamp, jpeg_bytes=enc.tobytes(), width=w, height=h))
            if (timestamp - self.start_ts) >= self.post_seconds:
                self.finished = True
                self.finalize_async()
                return True
            return False

    def finalize_sync(self) -> Optional[Path]:
        all_frames = self.pre_frames + self.post_frames
        result = encode_frames_to_h264_mp4(all_frames, self.out_path)
        if self.on_complete:
            self.on_complete(self.event_id, result)
        return result

    def finalize_async(self) -> None:
        threading.Thread(target=self.finalize_sync, daemon=True, name=f"ClipEnc-{self.event_id}").start()
