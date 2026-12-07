"""Milestone 2 verification tests: kinematics, multi-cue collision, state machine, and H.264 clip encoding."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.capture.ring_buffer import RingBuffer
from src.config import EventsConfig, MotionConfig
from src.detection.tracker import TrackObservation, TrackState
from src.events.clip_saver import encode_frames_to_h264_mp4
from src.events.state_machine import EventStateMachine
from src.motion.collision import CollisionAnalyzer
from src.motion.kinematics import KinematicsAnalyzer


def _make_track(tid: int, cls_name: str, points: list[tuple[float, float, float]], w: float = 80.0, h: float = 50.0) -> TrackState:
    tr = TrackState(track_id=tid, class_id=2, class_name=cls_name)
    diag = float(np.hypot(w, h))
    for t, cx, y2 in points:
        tr.history.append(
            TrackObservation(
                timestamp=t,
                bbox=(cx - w / 2, y2 - h, cx + w / 2, y2),
                cx=cx,
                y2=y2,
                width=w,
                height=h,
                diag=diag,
                aspect_ratio=w / h,
                confidence=0.9,
            )
        )
        tr.last_seen = t
    return tr


def test_collision_fires_on_crash_and_ignores_clean_occlusion() -> None:
    mcfg = MotionConfig()
    kin_analyzer = KinematicsAnalyzer(mcfg)
    col_analyzer = CollisionAnalyzer(mcfg)

    # Case A: Two cars passing/overlapping smoothly at constant speed -> NO collision
    pass_a = _make_track(1, "car", [(i * 0.1, 100.0 + i * 15.0, 200.0) for i in range(10)])
    pass_b = _make_track(2, "car", [(i * 0.1, 235.0 - i * 15.0, 205.0) for i in range(10)])
    kin_pass = kin_analyzer.compute([pass_a, pass_b])
    assert col_analyzer.evaluate([pass_a, pass_b], kin_pass, timestamp=0.9) == []

    # Case B: Two cars converging, colliding at t=0.6, then stopping abruptly -> COLLISION
    pts_a = [(0.0, 100.0, 200.0), (0.2, 140.0, 200.0), (0.4, 180.0, 200.0), (0.6, 210.0, 200.0), (0.8, 211.0, 200.0), (1.0, 211.0, 200.0)]
    pts_b = [(0.0, 340.0, 200.0), (0.2, 300.0, 200.0), (0.4, 260.0, 200.0), (0.6, 230.0, 200.0), (0.8, 229.0, 200.0), (1.0, 229.0, 200.0)]
    crash_a = _make_track(10, "car", pts_a)
    crash_b = _make_track(11, "car", pts_b)
    kin_crash = kin_analyzer.compute([crash_a, crash_b])
    cands = col_analyzer.evaluate([crash_a, crash_b], kin_crash, timestamp=1.0)
    assert len(cands) == 1
    assert cands[0].track_ids == (10, 11)
    assert cands[0].cues["kin"] >= 0.65
    assert cands[0].cues["aftermath"] >= 0.4


def test_state_machine_confirms_once_with_cooldown() -> None:
    mcfg = MotionConfig()
    ecfg = EventsConfig(confirm_frames=2, cooldown_sec=10.0)
    kin_analyzer = KinematicsAnalyzer(mcfg)
    col_analyzer = CollisionAnalyzer(mcfg)
    sm = EventStateMachine("cam_test", ecfg)

    pts_a = [(0.0, 100.0, 200.0), (0.2, 140.0, 200.0), (0.4, 180.0, 200.0), (0.6, 210.0, 200.0), (0.8, 211.0, 200.0), (1.0, 211.0, 200.0)]
    pts_b = [(0.0, 340.0, 200.0), (0.2, 300.0, 200.0), (0.4, 260.0, 200.0), (0.6, 230.0, 200.0), (0.8, 229.0, 200.0), (1.0, 229.0, 200.0)]
    tr_a = _make_track(10, "car", pts_a)
    tr_b = _make_track(11, "car", pts_b)
    kin = kin_analyzer.compute([tr_a, tr_b])
    cands = col_analyzer.evaluate([tr_a, tr_b], kin, timestamp=1.0)

    assert sm.update(cands, timestamp=1.0) == []  # 1st hit -> CANDIDATE
    confirmed = sm.update(cands, timestamp=1.1)  # 2nd hit -> CONFIRMED
    assert len(confirmed) == 1
    # Subsequent frames inside cooldown should NOT fire a duplicate incident
    assert sm.update(cands, timestamp=1.2) == []
    assert sm.update(cands, timestamp=2.0) == []


def test_ffmpeg_h264_clip_encoding(tmp_path: Path) -> None:
    ring = RingBuffer(max_seconds=2.0, expected_fps=10.0)
    frame = np.full((240, 320, 3), 80, dtype=np.uint8)
    for i in range(10):
        ring.push(frame, timestamp=i * 0.1)

    out_mp4 = tmp_path / "evidence.mp4"
    result = encode_frames_to_h264_mp4(ring.snapshot(), out_mp4, fps=10.0)
    assert result is not None
    assert result.exists()
    assert result.stat().st_size > 1000
