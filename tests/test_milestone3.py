"""Milestone 3 verification tests: CrashVerifier, SeverityAnalyzer, IncidentDatabase, AlertNotifier."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np

from src.alerts.notifier import AlertNotifier
from src.config import VerifierConfig
from src.events.database import IncidentDatabase
from src.events.severity import SeverityAnalyzer, infer_accident_type
from src.verification.verifier import CrashVerifier


def test_verifier_graceful_when_missing_weights(tmp_path: Path) -> None:
    cfg = VerifierConfig(enabled=True, model_path=str(tmp_path / "does_not_exist.pt"))
    verifier = CrashVerifier(cfg)
    assert not verifier.available
    assert verifier.verify([], (0, 0, 10, 10)) == (None, None)


def test_accident_type_and_severity() -> None:
    assert infer_accident_type(("car", "person"), is_single_vehicle=False) == "vehicle-pedestrian"
    assert infer_accident_type(("car", "motorcycle"), is_single_vehicle=False) == "two-wheeler"
    assert infer_accident_type(("car", "car", "truck"), is_single_vehicle=False) == "multi-vehicle"
    assert infer_accident_type(("car",), is_single_vehicle=True, aspect_ratio_delta=0.5) == "rollover"

    sev = SeverityAnalyzer(pose_enabled=False, fire_enabled=False)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    res = sev.evaluate(frame, ("car", "person"), (100, 100, 220, 220), peak_speed_norm=2.2, is_single_vehicle=False)
    assert res.accident_type == "vehicle-pedestrian"
    assert res.score >= 50
    assert res.label in ("medium", "high")


def test_database_crud_and_stats(tmp_path: Path) -> None:
    db = IncidentDatabase(tmp_path / "test.db")
    db.insert_incident(
        {
            "event_id": "evt001",
            "source_id": "cam_main",
            "source_name": "Main Cam",
            "location": "Junction A",
            "accident_type": "vehicle-vehicle",
            "severity_score": 62,
            "severity_label": "medium",
            "verified": None,
            "motion_score": 0.78,
            "track_ids": [1, 2],
            "class_names": ["car", "car"],
            "cues": {"conv": 0.8, "kin": 0.9, "aftermath": 0.7},
            "snapshot_path": "outputs/snapshots/evt001.jpg",
        }
    )
    db.update_clip_path("evt001", "outputs/clips/evt001.mp4")

    rows = db.list_incidents()
    assert len(rows) == 1
    assert rows[0]["event_id"] == "evt001"
    assert rows[0]["clip_path"] == "outputs/clips/evt001.mp4"
    assert rows[0]["verified"] is None

    stats = db.get_stats()
    assert stats["total_incidents"] == 1
    assert stats["by_severity"]["medium"] == 1


def test_alert_notifier_publishes_to_subscriber() -> None:
    async def _run() -> None:
        notifier = AlertNotifier()
        loop = asyncio.get_running_loop()
        q = notifier.subscribe(loop)
        notifier.publish("incident_confirmed", {"event_id": "evt999"})
        msg = await asyncio.wait_for(q.get(), timeout=1.0)
        assert msg["type"] == "incident_confirmed"
        assert msg["data"]["event_id"] == "evt999"
        notifier.unsubscribe(q)

    asyncio.run(_run())
