"""Milestone 7 verification tests: secondary-accident queue warning & emergency-response timing."""

from __future__ import annotations

from src.motion.kinematics import TrackKinematics
from src.motion.stretch import StretchMonitor
from tests.test_milestone2 import _make_track


def test_stretch_secondary_queue_and_emergency_timing() -> None:
    mon = StretchMonitor(queue_threshold=3, stationary_speed_norm=0.12)
    mon.register_crash("evt_s1", timestamp=10.0)

    tracks = [
        _make_track(1, "car", [(12.0, 100.0, 200.0)]),
        _make_track(2, "car", [(12.0, 200.0, 200.0)]),
        _make_track(3, "truck", [(12.0, 300.0, 200.0)]),
    ]
    kin = {
        tid: TrackKinematics(tid, "car", 12.0, 100.0 * tid, 200.0, 94.0, 0.0, 0.0, 0.05, 0.5, 0.0, None, 0.0, 0.0)
        for tid in (1, 2, 3)
    }

    alerts = mon.check_secondary_risk(tracks, kin, timestamp=12.0)
    assert len(alerts) == 1
    assert alerts[0].stopped_vehicles == 3
    # No duplicate alert for same event
    assert mon.check_secondary_risk(tracks, kin, timestamp=13.0) == []

    resp_sec = mon.log_emergency_arrival("evt_s1", timestamp=48.5)
    assert resp_sec == 38.5
