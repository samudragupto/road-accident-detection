"""Milestone 5 verification tests: NearMissTracker, HitAndRunMonitor, and HTML incident report."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.events.hit_and_run import HitAndRunMonitor, classify_dominant_color
from src.events.plate_ocr import attempt_plate_read
from src.motion.kinematics import TrackKinematics
from src.motion.near_miss import NearMissTracker
from src.reporting.report_gen import generate_html_report
from tests.test_milestone2 import _make_track


def test_near_miss_ttc_and_heatmap() -> None:
    nm = NearMissTracker(ttc_threshold_sec=2.0, max_dist_norm=4.0)
    tr_a = _make_track(1, "car", [(0.0, 100.0, 200.0), (0.2, 120.0, 200.0)])
    tr_b = _make_track(2, "car", [(0.0, 260.0, 200.0), (0.2, 240.0, 200.0)])
    kin = {
        1: TrackKinematics(1, "car", 0.2, 120.0, 200.0, 94.0, 100.0, 0.0, 1.06, 1.06, 0.0, 0.0, 0.0, 0.0),
        2: TrackKinematics(2, "car", 0.2, 240.0, 200.0, 94.0, -100.0, 0.0, 1.06, 1.06, 0.0, 180.0, 0.0, 0.0),
    }
    events = nm.update([tr_a, tr_b], kin, (360, 640), timestamp=0.2)
    assert len(events) == 1
    assert 0.0 < events[0].ttc_sec <= 2.0
    assert float(nm.heatmap.max()) > 0.0
    overlay = nm.render_overlay(np.zeros((360, 640, 3), dtype=np.uint8))
    assert overlay.shape == (360, 640, 3)


def test_hit_and_run_and_color(tmp_path: Path) -> None:
    crop_red = np.zeros((100, 140, 3), dtype=np.uint8)
    crop_red[:] = (15, 20, 210)  # BGR red
    assert classify_dominant_color(crop_red) == "red"

    monitor = HitAndRunMonitor(monitor_seconds=10.0, snapshots_dir=tmp_path)
    monitor.watch("evt_hr1", (200.0, 200.0), (10, 11), timestamp=1.0, diag_ref=80.0)

    # At t=3.5s, track 10 stays stationary at (205, 200) while track 11 flees to (420, 200)
    tr_stay = _make_track(10, "car", [(3.5, 205.0, 200.0)])
    tr_flee = _make_track(11, "car", [(3.5, 420.0, 200.0)])
    kin = {
        10: TrackKinematics(10, "car", 3.5, 205.0, 200.0, 94.0, 0.0, 0.0, 0.05, 1.0, 1.0, None, 0.0, 0.0),
        11: TrackKinematics(11, "car", 3.5, 420.0, 200.0, 94.0, 120.0, 0.0, 1.2, 1.2, 0.0, 0.0, 0.0, 0.0),
    }
    frame = np.full((360, 640, 3), 200, dtype=np.uint8)
    flagged = monitor.update(frame, [tr_stay, tr_flee], kin, timestamp=3.5)
    assert len(flagged) == 1
    ev_id, details = flagged[0]
    assert ev_id == "evt_hr1"
    assert details["fleeing_track_id"] == 11
    assert details["exit_direction"] == "East (Right)"
    assert details["plate_text"] == "plate not readable"


def test_plate_ocr_reads_clear_plate() -> None:
    crop = np.full((180, 280, 3), 230, dtype=np.uint8)
    # Draw white plate rectangle in lower half with dark alphanumeric text
    cv2.rectangle(crop, (50, 105), (230, 150), (255, 255, 255), -1)
    cv2.rectangle(crop, (50, 105), (230, 150), (20, 20, 20), 2)
    cv2.putText(crop, "KA01AB1234", (60, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (10, 10, 10), 2)
    plate = attempt_plate_read(crop)
    assert "KA01" in plate or "1234" in plate


def test_html_report_generation(tmp_path: Path) -> None:
    inc = {
        "event_id": "evt_rep1",
        "source_name": "Main Cam",
        "location": "Gate 1",
        "created_utc": "2026-12-07T10:00:00Z",
        "accident_type": "vehicle-vehicle",
        "severity_score": 78,
        "severity_label": "high",
        "verified": None,
        "track_ids": [1, 2],
        "class_names": ["car", "motorcycle"],
        "cues": {"conv": 0.9, "kin": 0.85, "aftermath": 0.8, "decel": 2.4},
        "hit_and_run": True,
        "hit_and_run_details": {
            "fleeing_track_id": 1,
            "vehicle_class": "car",
            "dominant_color": "white",
            "exit_direction": "East (Right)",
            "plate_text": "plate not readable",
        },
    }
    out = generate_html_report(inc, out_dir=tmp_path, vlm_enabled=False)
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert "evt_rep1" in text
    assert "Hit-and-Run Alert" in text
