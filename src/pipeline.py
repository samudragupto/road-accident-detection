"""End-to-end per-source pipeline orchestrator (Milestones 2 & 3)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from src.alerts.notifier import AlertNotifier
from src.capture.ring_buffer import RingBuffer
from src.capture.source import FramePacket, VideoSource
from src.config import AppConfig, SourceConfig
from src.detection.tracker import DetectorTracker, TrackState
from src.events.clip_saver import PostEventClipRecorder, save_snapshot
from src.events.database import IncidentDatabase
from src.events.hit_and_run import HitAndRunMonitor
from src.events.plate_ocr import extract_incident_plates
from src.events.severity import SeverityAnalyzer
from src.events.state_machine import EventPhase, EventStateMachine, IncidentEvent
from src.motion.calibration import HomographyCalibrator
from src.motion.collision import CollisionAnalyzer, CollisionCandidate
from src.motion.kinematics import KinematicsAnalyzer, TrackKinematics
from src.motion.near_miss import NearMissTracker
from src.motion.stretch import StretchMonitor
from src.overlay import draw_overlay
from src.reporting.report_gen import generate_html_report
from src.verification.localizer import AccidentLocalizer
from src.verification.verifier import CrashVerifier

logger = logging.getLogger(__name__)


@dataclass
class StepOutput:
    packet: FramePacket
    tracks: List[TrackState]
    kinematics: Dict[int, TrackKinematics]
    candidates: List[CollisionCandidate]
    newly_confirmed: List[IncidentEvent]
    annotated: np.ndarray
    fps: float
    latency_ms: float


class SourcePipeline:
    """Runs detect -> track -> motion -> verify -> respond for one VideoSource."""

    def __init__(
        self,
        app_config: AppConfig,
        source_config: SourceConfig,
        tracker: Optional[DetectorTracker] = None,
        verifier: Optional[CrashVerifier] = None,
        severity_analyzer: Optional[SeverityAnalyzer] = None,
        db: Optional[IncidentDatabase] = None,
        notifier: Optional[AlertNotifier] = None,
        on_incident_confirmed: Optional[Callable[[IncidentEvent, np.ndarray, Optional[Path]], None]] = None,
        on_clip_ready: Optional[Callable[[str, Optional[Path]], None]] = None,
    ) -> None:
        self.app_config = app_config
        self.source_config = source_config
        self.debug_mode = app_config.features.debug_overlay
        self.show_heatmap = app_config.features.near_miss
        self.db = db
        self.notifier = notifier
        self.on_incident_confirmed = on_incident_confirmed
        self.on_clip_ready = on_clip_ready

        self.source = VideoSource(source_config, max_width=app_config.capture.max_width)
        self.ring = RingBuffer(
            max_seconds=app_config.capture.pre_event_seconds,
            expected_fps=app_config.capture.buffer_fps,
            jpeg_quality=app_config.capture.jpeg_quality,
        )
        self.tracker = tracker or DetectorTracker(app_config.detector)
        self.verifier = verifier or CrashVerifier(app_config.verifier)
        self.localizer = AccidentLocalizer(
            model_path=app_config.verifier.localizer_path,
            conf=app_config.verifier.localizer_conf,
        )
        self.severity_analyzer = severity_analyzer or SeverityAnalyzer(
            pose_enabled=app_config.features.pose_severity,
            fire_enabled=app_config.features.fire_smoke,
        )

        calibrator = HomographyCalibrator.load(source_config.id, app_config.storage.calibrations_dir)
        self.kinematics = KinematicsAnalyzer(app_config.motion, calibrator=calibrator)
        self.collision = CollisionAnalyzer(app_config.motion)
        self.state_machine = EventStateMachine(source_config.id, app_config.events)
        self.near_miss = NearMissTracker() if app_config.features.near_miss else None
        self.hit_and_run = (
            HitAndRunMonitor(snapshots_dir=app_config.storage.snapshots_dir)
            if app_config.features.hit_and_run
            else None
        )
        self.stretch = (
            StretchMonitor(stationary_speed_norm=app_config.motion.stationary_speed_norm)
            if (app_config.features.secondary_warning or app_config.features.emergency_timing)
            else None
        )

        self._active_recorders: List[PostEventClipRecorder] = []
        self._ema_fps: float = 0.0
        self._last_t: float = time.monotonic()
        self._last_loop_gen: int = 0

    def start(self) -> None:
        self.source.start()

    def stop(self) -> None:
        self.source.stop()
        for rec in self._active_recorders:
            if not rec.finished:
                rec.finished = True
                rec.finalize_sync()
        self._active_recorders.clear()

    def _verify_candidate(self, ev: IncidentEvent):
        if not self.verifier.available:
            return None, None
        return self.verifier.verify(self.ring.snapshot(), ev.union_bbox)

    def _handle_clip_complete(self, event_id: str, clip_path: Optional[Path]) -> None:
        if clip_path is not None and self.db is not None:
            self.db.update_clip_path(event_id, str(clip_path))
        if clip_path is not None and self.notifier is not None:
            self.notifier.publish("clip_ready", {"event_id": event_id, "clip_path": str(clip_path)})
        if self.on_clip_ready is not None:
            self.on_clip_ready(event_id, clip_path)

    def step(self, timeout: float = 0.05) -> Optional[StepOutput]:
        pkt = self.source.read(timeout=timeout)
        if pkt is None:
            return None

        if pkt.loop_generation != self._last_loop_gen:
            self._last_loop_gen = pkt.loop_generation
            self.tracker.tracks.clear()
            self.kinematics._ema_vel.clear()
            self.state_machine.active_events.clear()
            self.state_machine.recent_confirmed.clear()
            self.ring.clear()

        t0 = time.monotonic()
        self.ring.push(pkt.frame, pkt.timestamp)

        tracks = self.tracker.update(pkt.frame, pkt.timestamp)
        kin_map = self.kinematics.compute(tracks)
        candidates = self.collision.evaluate(tracks, kin_map, pkt.timestamp, frame_shape=pkt.frame.shape[:2])

        diags = [tr.latest.diag for tr in tracks if tr.latest is not None]
        diag_ref = float(np.median(diags)) if diags else 120.0

        newly_confirmed = self.state_machine.update(
            candidates,
            pkt.timestamp,
            diag_ref=diag_ref,
            verifier_fn=self._verify_candidate,
        )

        # Feed post-event clip recorders
        still_active: List[PostEventClipRecorder] = []
        for rec in self._active_recorders:
            if not rec.push_frame(pkt.frame, pkt.timestamp):
                still_active.append(rec)
        self._active_recorders = still_active

        # Keep confirmed red box snapped onto real accident site during the 4s alert window
        if self.localizer.available:
            for active_ev in self.state_machine.active_events.values():
                if active_ev.phase == EventPhase.CONFIRMED:
                    loc = self.localizer.localize(pkt.frame, hint_bbox=active_ev.union_bbox)
                    if loc is not None:
                        active_ev.union_bbox = loc[0]
                        active_ev.cues["loc_conf"] = round(loc[1], 2)

        # Handle newly confirmed incidents
        for ev in newly_confirmed:
            if self.localizer.available:
                loc = self.localizer.localize(pkt.frame, hint_bbox=ev.union_bbox)
                if loc is not None:
                    ev.union_bbox = loc[0]
                    ev.cues["loc_conf"] = round(loc[1], 2)

            snap_path = Path(self.app_config.storage.snapshots_dir) / f"{ev.event_id}.jpg"
            save_snapshot(pkt.frame, snap_path)
            clip_path = Path(self.app_config.storage.clips_dir) / f"{ev.event_id}.mp4"

            peak_spd = max((kin_map[tid].peak_speed_norm for tid in ev.track_ids if tid in kin_map), default=0.0)
            max_ar_delta = max((kin_map[tid].aspect_ratio_delta for tid in ev.track_ids if tid in kin_map), default=0.0)
            sev = self.severity_analyzer.evaluate(
                frame=pkt.frame,
                class_names=ev.class_names,
                union_bbox=ev.union_bbox,
                peak_speed_norm=peak_spd,
                is_single_vehicle=ev.is_single_vehicle,
                aspect_ratio_delta=max_ar_delta,
            )

            plates = extract_incident_plates(
                pkt.frame,
                tracks,
                ev.track_ids,
                buffered_frames=self.ring.snapshot(),
                event_id=ev.event_id,
                snapshots_dir=self.app_config.storage.snapshots_dir,
            )

            record = {
                "event_id": ev.event_id,
                "source_id": self.source_config.id,
                "source_name": self.source_config.name,
                "location": self.source_config.location,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "accident_type": sev.accident_type,
                "severity_score": sev.score,
                "severity_label": sev.label,
                "verified": ev.verified,
                "verifier_prob": ev.verifier_prob,
                "motion_score": ev.motion_score,
                "track_ids": ev.track_ids,
                "class_names": ev.class_names,
                "cues": ev.cues,
                "plates": plates,
                "snapshot_path": str(snap_path),
                "clip_path": None,
            }
            if self.db is not None:
                self.db.insert_incident(record)
                rep_path = generate_html_report(
                    record,
                    out_dir=self.app_config.storage.reports_dir,
                    vlm_enabled=self.app_config.features.vlm_report,
                )
                self.db.update_report_path(ev.event_id, str(rep_path))
            if self.notifier is not None:
                self.notifier.publish("incident_confirmed", record)

            if self.hit_and_run is not None:
                self.hit_and_run.watch(ev.event_id, ev.center_px, ev.track_ids, pkt.timestamp, diag_ref)
            if self.stretch is not None:
                self.stretch.register_crash(ev.event_id, pkt.timestamp)

            rec = PostEventClipRecorder(
                event_id=ev.event_id,
                pre_frames=self.ring.snapshot(),
                out_path=clip_path,
                post_seconds=self.app_config.capture.post_event_seconds,
                jpeg_quality=self.app_config.capture.jpeg_quality,
                on_complete=self._handle_clip_complete,
            )
            self._active_recorders.append(rec)

            logger.warning(
                "[%s] INCIDENT CONFIRMED #%s type=%s sev=%s(%d) verified=%s",
                self.source_config.id,
                ev.event_id,
                sev.accident_type,
                sev.label,
                sev.score,
                ev.verified,
            )
            if self.on_incident_confirmed is not None:
                self.on_incident_confirmed(ev, pkt.frame, snap_path)

        # Near-miss & hit-and-run differentiators
        if self.near_miss is not None:
            cand_pairs = {tuple(sorted(c.track_ids)) for c in candidates if len(c.track_ids) == 2}
            for nm in self.near_miss.update(tracks, kin_map, pkt.frame.shape, pkt.timestamp, exclude_pairs=cand_pairs):
                if self.db is not None:
                    self.db.insert_near_miss(self.source_config.id, nm.ttc_sec, nm.center_px[0], nm.center_px[1], nm.track_ids)
                if self.notifier is not None:
                    self.notifier.publish("near_miss", {"source_id": self.source_config.id, "ttc_sec": nm.ttc_sec})

        if self.hit_and_run is not None:
            for hr_ev_id, hr_details in self.hit_and_run.update(pkt.frame, tracks, kin_map, pkt.timestamp):
                if self.db is not None:
                    self.db.update_hit_and_run(hr_ev_id, hr_details)
                    updated_inc = self.db.get_incident(hr_ev_id)
                    if updated_inc is not None:
                        rep_path = generate_html_report(
                            updated_inc,
                            out_dir=self.app_config.storage.reports_dir,
                            vlm_enabled=False,
                        )
                        self.db.update_report_path(hr_ev_id, str(rep_path))
                if self.notifier is not None:
                    self.notifier.publish("hit_and_run", {"event_id": hr_ev_id, **hr_details})

        if self.stretch is not None and self.app_config.features.secondary_warning:
            for s_alert in self.stretch.check_secondary_risk(tracks, kin_map, pkt.timestamp):
                if self.notifier is not None:
                    self.notifier.publish(
                        "secondary_risk",
                        {"event_id": s_alert.event_id, "stopped_vehicles": s_alert.stopped_vehicles},
                    )

        now = time.monotonic()
        dt = max(1e-4, now - self._last_t)
        self._last_t = now
        inst_fps = 1.0 / dt
        self._ema_fps = inst_fps if self._ema_fps == 0.0 else 0.85 * self._ema_fps + 0.15 * inst_fps
        latency_ms = (now - t0) * 1000.0

        annotated = draw_overlay(
            pkt.frame,
            tracks=tracks,
            state=self.source.state,
            fps=self._ema_fps,
            source_name=self.source_config.name,
            kinematics=kin_map,
            candidates=candidates,
            active_events=list(self.state_machine.active_events.values()),
            debug_mode=self.debug_mode,
        )
        if self.near_miss is not None and self.show_heatmap:
            annotated = self.near_miss.render_overlay(annotated)

        return StepOutput(
            packet=pkt,
            tracks=tracks,
            kinematics=kin_map,
            candidates=candidates,
            newly_confirmed=newly_confirmed,
            annotated=annotated,
            fps=self._ema_fps,
            latency_ms=latency_ms,
        )
