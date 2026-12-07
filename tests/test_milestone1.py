"""Milestone 1 verification tests: RingBuffer, VideoSource, and DetectorTracker."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.capture.ring_buffer import RingBuffer
from src.capture.source import ConnectionState, VideoSource
from src.config import DetectorConfig, SourceConfig
from src.detection.tracker import DetectorTracker


def _make_synthetic_video(path: Path, num_frames: int = 30, fps: float = 15.0, width: int = 640, height: int = 360) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    try:
        for i in range(num_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:] = (40, 45, 50)
            # Moving bright rectangle simulating a vehicle
            x = 40 + i * 12
            cv2.rectangle(frame, (x, 150), (x + 80, 210), (0, 220, 120), -1)
            writer.write(frame)
    finally:
        writer.release()


def test_ring_buffer_jpeg_memory_and_pruning() -> None:
    ring = RingBuffer(max_seconds=2.0, expected_fps=10.0, jpeg_quality=80)
    frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    for i in range(30):
        ring.push(frame, timestamp=i * 0.1)

    # 2.0s window at 10 fps -> ~20 frames, far smaller than raw 720p (~2.7 MB/frame)
    assert 15 <= len(ring) <= 21
    assert ring.memory_bytes() < 15 * 1024 * 1024  # well under 15 MB


def test_video_source_offline_reads_all_frames(tmp_path: Path) -> None:
    clip = tmp_path / "offline_test.mp4"
    _make_synthetic_video(clip, num_frames=20, fps=20.0)

    cfg = SourceConfig(id="test_off", uri=str(clip), mode="offline", roi=[0.1, 0.1, 0.9, 0.9])
    src = VideoSource(cfg, max_width=320)
    src.start()
    frames = []
    while True:
        pkt = src.read(timeout=0.1)
        if pkt is None:
            break
        frames.append(pkt)
    src.stop()

    assert len(frames) == 20
    assert frames[0].frame.shape[1] == 320
    assert src.state in (ConnectionState.EOF, ConnectionState.OFFLINE)


def test_video_source_simulate_live_eof(tmp_path: Path) -> None:
    clip = tmp_path / "sim_test.mp4"
    _make_synthetic_video(clip, num_frames=12, fps=24.0)

    cfg = SourceConfig(id="test_sim", uri=str(clip), mode="simulate_live")
    src = VideoSource(cfg, max_width=640)
    src.start()
    received = 0
    for _ in range(40):
        pkt = src.read(timeout=0.1)
        if pkt is not None:
            received += 1
        elif src.state == ConnectionState.EOF:
            break
    src.stop()

    assert received >= 1
    assert src.state == ConnectionState.EOF


def test_detector_tracker_runs_on_frame() -> None:
    det_cfg = DetectorConfig(model_path="models/yolo11s.pt", half=True, imgsz=640)
    tracker = DetectorTracker(det_cfg)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    tracks = tracker.update(frame, timestamp=0.0)
    assert isinstance(tracks, list)
