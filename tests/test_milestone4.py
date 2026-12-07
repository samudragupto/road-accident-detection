"""Milestone 4 verification tests: FastAPI endpoints and dashboard static assets."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.app import create_app


def test_dashboard_and_api_endpoints() -> None:
    app = create_app(start_pipelines=False)
    with TestClient(app) as client:
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "Road Accident Detection" in r_home.text

        r_js = client.get("/static/app.js")
        assert r_js.status_code == 200
        assert "EventSource" in r_js.text

        r_inc = client.get("/api/incidents")
        assert r_inc.status_code == 200
        assert "incidents" in r_inc.json()

        r_stats = client.get("/api/stats")
        assert r_stats.status_code == 200
        assert "total_incidents" in r_stats.json()

        r_vids = client.get("/api/videos")
        assert r_vids.status_code == 200
        assert "videos" in r_vids.json()

        # Non-existent source returns 404 (not 422 validation error)
        r_sw = client.post("/api/sources/cam_missing/switch", json={"uri": "0", "mode": "live", "loop": False})
        assert r_sw.status_code == 404
