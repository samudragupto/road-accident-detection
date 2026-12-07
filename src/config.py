"""Configuration loader and schema validation using Pydantic + YAML."""

from __future__ import annotations

from pathlib import Path
from typing import List, Literal, Optional

import yaml
from pydantic import BaseModel, Field


class SourceConfig(BaseModel):
    id: str
    name: str = "Camera"
    location: str = "Unknown"
    uri: str | int = 0
    mode: Literal["live", "simulate_live", "offline"] = "live"
    loop: bool = False
    roi: Optional[List[float]] = None  # [x1, y1, x2, y2] normalized 0..1
    reconnect_initial_sec: float = 1.0
    reconnect_max_sec: float = 15.0
    enabled: bool = True


class CaptureConfig(BaseModel):
    pre_event_seconds: float = 10.0
    post_event_seconds: float = 10.0
    buffer_fps: float = 25.0
    jpeg_quality: int = 80
    max_width: int = 1280


class DetectorConfig(BaseModel):
    model_path: str = "models/yolo11s.pt"
    engine_path: Optional[str] = None
    half: bool = True
    imgsz: int = 640
    conf: float = 0.35
    iou: float = 0.50
    classes: List[int] = Field(default_factory=lambda: [0, 1, 2, 3, 5, 7])
    tracker: str = "bytetrack.yaml"
    track_history_seconds: float = 4.0


class MotionConfig(BaseModel):
    min_speed_for_heading: float = 0.15
    ema_alpha: float = 0.4
    convergence_dist_norm: float = 1.6
    closing_speed_norm: float = 0.35
    abrupt_decel_norm: float = 1.8
    abrupt_heading_deg: float = 35.0
    stationary_speed_norm: float = 0.12
    aspect_ratio_delta: float = 0.35
    window_seconds: float = 1.5


class VerifierConfig(BaseModel):
    enabled: bool = False
    model_path: str = "models/verifier_cls.pt"
    num_frames: int = 5
    crash_prob_threshold: float = 0.55
    localizer_path: str = "models/accident_localizer.pt"
    localizer_conf: float = 0.30


class EventsConfig(BaseModel):
    candidate_ttl_sec: float = 3.0
    confirm_frames: int = 2
    cooldown_sec: float = 15.0
    cooldown_dist_norm: float = 2.0


class FeaturesConfig(BaseModel):
    debug_overlay: bool = True
    near_miss: bool = False
    hit_and_run: bool = False
    pose_severity: bool = False
    fire_smoke: bool = False
    vlm_report: bool = False
    secondary_warning: bool = False
    emergency_timing: bool = False


class StorageConfig(BaseModel):
    db_path: str = "outputs/incidents.db"
    clips_dir: str = "outputs/clips"
    snapshots_dir: str = "outputs/snapshots"
    reports_dir: str = "outputs/reports"
    calibrations_dir: str = "data/calibrations"


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000
    mjpeg_quality: int = 80


class AlertsConfig(BaseModel):
    desktop_toast: bool = True
    sound_alarm: bool = True
    webhook_url: Optional[str] = None
    log_path: str = "outputs/alerts.log"


class AppConfig(BaseModel):
    sources: List[SourceConfig] = Field(default_factory=list)
    capture: CaptureConfig = Field(default_factory=CaptureConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    motion: MotionConfig = Field(default_factory=MotionConfig)
    verifier: VerifierConfig = Field(default_factory=VerifierConfig)
    events: EventsConfig = Field(default_factory=EventsConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    alerts: AlertsConfig = Field(default_factory=AlertsConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    """Load YAML configuration into a validated AppConfig instance."""
    config_path = Path(path)
    if not config_path.exists():
        return AppConfig()
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return AppConfig.model_validate(raw)
