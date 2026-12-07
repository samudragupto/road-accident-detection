"""FastAPI backend serving MJPEG live stream, SSE incident feed, and dashboard UI."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.alerts.notifier import AlertNotifier
from src.capture.source import ConnectionState
from src.config import AppConfig, load_config
from src.detection.tracker import DetectorTracker
from src.events.database import IncidentDatabase
from src.pipeline import SourcePipeline
from src.reporting.report_gen import generate_html_report

logger = logging.getLogger(__name__)

DASHBOARD_DIR = Path(__file__).resolve().parent.parent / "dashboard"


class SwitchRequest(BaseModel):
    uri: str
    mode: str = "simulate_live"
    loop: bool = True


class PipelineManager:
    """Manages background SourcePipeline threads and latest MJPEG frames."""

    def __init__(self, cfg: AppConfig, start_pipelines: bool = True) -> None:
        self.cfg = cfg
        self.db = IncidentDatabase(cfg.storage.db_path)
        self.notifier = AlertNotifier(cfg.alerts)
        self.pipelines: Dict[str, SourcePipeline] = {}
        self._latest_jpegs: Dict[str, bytes] = {}
        self._metrics: Dict[str, dict] = {}
        self._locks: Dict[str, threading.Lock] = {}
        self._stop_event = threading.Event()
        self._threads: Dict[str, threading.Thread] = {}
        self._switch_locks: Dict[str, threading.Lock] = {}
        self._start_pipelines = start_pipelines

    def start(self) -> None:
        if not self._start_pipelines:
            return
        shared_tracker = DetectorTracker(self.cfg.detector)
        for src_cfg in self.cfg.sources:
            if not src_cfg.enabled:
                continue
            pipe = SourcePipeline(
                app_config=self.cfg,
                source_config=src_cfg,
                tracker=shared_tracker,
                db=self.db,
                notifier=self.notifier,
            )
            self.pipelines[src_cfg.id] = pipe
            self._locks[src_cfg.id] = threading.Lock()
            self._switch_locks[src_cfg.id] = threading.Lock()
            self._metrics[src_cfg.id] = {
                "id": src_cfg.id,
                "name": src_cfg.name,
                "location": src_cfg.location,
                "state": ConnectionState.CONNECTING.value,
                "fps": 0.0,
                "latency_ms": 0.0,
                "tracks": 0,
                "debug_mode": pipe.debug_mode,
            }
            pipe.start()
            t = threading.Thread(target=self._run_loop, args=(src_cfg.id, pipe), daemon=True, name=f"Pipe-{src_cfg.id}")
            self._threads[src_cfg.id] = t
            t.start()

    def stop(self) -> None:
        self._stop_event.set()
        for t in self._threads.values():
            t.join(timeout=2.0)
        for pipe in self.pipelines.values():
            pipe.stop()

    def _run_loop(self, source_id: str, pipe: SourcePipeline) -> None:
        quality = int(np.clip(self.cfg.server.mjpeg_quality, 40, 95))
        while not self._stop_event.is_set():
            with self._switch_locks[source_id]:
                active_pipe = self.pipelines[source_id]
                out = active_pipe.step(timeout=0.05)
                state_val = active_pipe.source.state.value
                dbg_mode = active_pipe.debug_mode
            if out is None:
                with self._locks[source_id]:
                    self._metrics[source_id]["state"] = state_val
                if state_val in (ConnectionState.EOF.value, ConnectionState.OFFLINE.value):
                    time.sleep(0.2)
                continue

            ok, enc = cv2.imencode(".jpg", out.annotated, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            if ok:
                with self._locks[source_id]:
                    self._latest_jpegs[source_id] = enc.tobytes()
                    self._metrics[source_id].update(
                        {
                            "state": state_val,
                            "fps": round(out.fps, 1),
                            "latency_ms": round(out.latency_ms, 1),
                            "tracks": len(out.tracks),
                            "debug_mode": dbg_mode,
                        }
                    )

    def switch_source(self, source_id: str, uri: str, mode: str = "simulate_live", loop: bool = True) -> dict:
        if source_id not in self.pipelines:
            raise KeyError(source_id)
        with self._switch_locks[source_id]:
            old_pipe = self.pipelines[source_id]
            shared_tracker = old_pipe.tracker
            shared_tracker.tracks.clear()
            old_pipe.stop()

            new_cfg = old_pipe.source_config.model_copy()
            new_cfg.uri = int(uri) if uri.isdigit() else uri
            new_cfg.mode = mode  # type: ignore[assignment]
            new_cfg.loop = loop
            new_cfg.name = Path(uri).name if not uri.isdigit() else f"Webcam {uri}"

            new_pipe = SourcePipeline(
                app_config=self.cfg,
                source_config=new_cfg,
                tracker=shared_tracker,
                verifier=old_pipe.verifier,
                severity_analyzer=old_pipe.severity_analyzer,
                db=self.db,
                notifier=self.notifier,
            )
            new_pipe.debug_mode = old_pipe.debug_mode
            new_pipe.show_heatmap = old_pipe.show_heatmap
            new_pipe.start()
            self.pipelines[source_id] = new_pipe
            with self._locks[source_id]:
                self._metrics[source_id]["name"] = new_cfg.name
                self._metrics[source_id]["state"] = ConnectionState.CONNECTING.value
            return {"source_id": source_id, "uri": uri, "name": new_cfg.name, "mode": mode}

    def get_latest_jpeg(self, source_id: str) -> Optional[bytes]:
        lock = self._locks.get(source_id)
        if lock is None:
            return None
        with lock:
            return self._latest_jpegs.get(source_id)

    def get_sources_status(self) -> list[dict]:
        out = []
        for sid, lock in self._locks.items():
            with lock:
                out.append(dict(self._metrics[sid]))
        return out


def create_app(config_path: str = "config.yaml", start_pipelines: bool = True) -> FastAPI:
    cfg = load_config(config_path)
    manager = PipelineManager(cfg, start_pipelines=start_pipelines)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        manager.start()
        yield
        manager.stop()

    app = FastAPI(title="Road Accident Detection Dashboard", lifespan=lifespan)
    app.state.manager = manager

    if DASHBOARD_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(DASHBOARD_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def index():
        idx = DASHBOARD_DIR / "index.html"
        if not idx.exists():
            return HTMLResponse("<h1>Dashboard not found</h1>", status_code=404)
        return HTMLResponse(idx.read_text(encoding="utf-8"))

    @app.get("/api/sources")
    async def list_sources():
        return {"sources": manager.get_sources_status()}

    @app.get("/api/videos")
    async def list_videos():
        samples_dir = Path("data/samples")
        videos = []
        if samples_dir.exists():
            for p in sorted(samples_dir.glob("*.mp4")):
                if p.name == "test_traffic.mp4":
                    continue
                videos.append({"label": p.name, "uri": f"data/samples/{p.name}", "mode": "simulate_live", "loop": True})
        videos.append({"label": "Webcam 0 (Live)", "uri": "0", "mode": "live", "loop": False})
        return {"videos": videos}

    @app.post("/api/sources/{source_id}/switch")
    async def switch_source(source_id: str, req: SwitchRequest):
        if source_id not in manager.pipelines:
            raise HTTPException(status_code=404, detail="Source not found")
        return manager.switch_source(source_id, req.uri, mode=req.mode, loop=req.loop)

    @app.post("/api/sources/{source_id}/toggle-debug")
    async def toggle_debug(source_id: str):
        pipe = manager.pipelines.get(source_id)
        if pipe is None:
            raise HTTPException(status_code=404, detail="Source not found")
        pipe.debug_mode = not pipe.debug_mode
        return {"source_id": source_id, "debug_mode": pipe.debug_mode}

    @app.post("/api/sources/{source_id}/toggle-heatmap")
    async def toggle_heatmap(source_id: str):
        pipe = manager.pipelines.get(source_id)
        if pipe is None:
            raise HTTPException(status_code=404, detail="Source not found")
        pipe.show_heatmap = not pipe.show_heatmap
        return {"source_id": source_id, "show_heatmap": pipe.show_heatmap}

    @app.get("/api/stream/{source_id}")
    async def mjpeg_stream(source_id: str):
        if source_id not in manager.pipelines and start_pipelines:
            raise HTTPException(status_code=404, detail="Source not found")

        async def frame_generator():
            while True:
                jpeg = manager.get_latest_jpeg(source_id)
                if jpeg is not None:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                    )
                await asyncio.sleep(0.033)

        return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/events/stream")
    async def sse_events():
        loop = asyncio.get_running_loop()
        q = manager.notifier.subscribe(loop)

        async def event_generator():
            try:
                while True:
                    try:
                        msg = await asyncio.wait_for(q.get(), timeout=1.5)
                        yield f"event: {msg['type']}\ndata: {json.dumps(msg['data'])}\n\n"
                    except asyncio.TimeoutError:
                        # Periodic heartbeat + live source metrics
                        yield f"event: metrics\ndata: {json.dumps({'sources': manager.get_sources_status()})}\n\n"
            finally:
                manager.notifier.unsubscribe(q)

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app.get("/api/incidents")
    async def get_incidents(limit: int = 100):
        return {"incidents": manager.db.list_incidents(limit=limit)}

    @app.delete("/api/incidents")
    async def clear_incidents():
        manager.db.clear_incidents()
        return {"cleared": True}

    @app.get("/api/incidents/{event_id}")
    async def get_incident(event_id: str):
        inc = manager.db.get_incident(event_id)
        if inc is None:
            raise HTTPException(status_code=404, detail="Incident not found")
        return inc

    @app.get("/api/incidents/{event_id}/report", response_class=HTMLResponse)
    async def get_incident_report(event_id: str):
        inc = manager.db.get_incident(event_id)
        if inc is None:
            raise HTTPException(status_code=404, detail="Incident not found")
        rep = inc.get("report_path")
        if rep and Path(rep).exists():
            return HTMLResponse(Path(rep).read_text(encoding="utf-8"))
        rep_path = generate_html_report(inc, out_dir=cfg.storage.reports_dir, vlm_enabled=False)
        manager.db.update_report_path(event_id, str(rep_path))
        return HTMLResponse(rep_path.read_text(encoding="utf-8"))

    @app.get("/api/stats")
    async def get_stats():
        return manager.db.get_stats()

    @app.get("/media/snapshots/{filename}")
    async def get_snapshot(filename: str):
        p = Path(cfg.storage.snapshots_dir) / Path(filename).name
        if not p.exists():
            raise HTTPException(status_code=404, detail="Snapshot not found")
        return FileResponse(str(p), media_type="image/jpeg")

    @app.get("/media/clips/{filename}")
    async def get_clip(filename: str):
        p = Path(cfg.storage.clips_dir) / Path(filename).name
        if not p.exists():
            raise HTTPException(status_code=404, detail="Clip not found")
        return FileResponse(str(p), media_type="video/mp4")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    cfg = load_config()
    uvicorn.run("src.api.app:app", host=cfg.server.host, port=cfg.server.port, reload=False)
