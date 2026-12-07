"""CLI preview runner using SourcePipeline (detect -> track -> motion -> events -> clips)."""

from __future__ import annotations

import argparse
import logging
import time
from typing import Optional

import cv2

from src.capture.source import ConnectionState
from src.config import SourceConfig, load_config
from src.pipeline import SourcePipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("preview")


def run_preview(
    config_path: str = "config.yaml",
    source_uri: Optional[str] = None,
    mode: Optional[str] = None,
    display: bool = True,
    debug: Optional[bool] = None,
    max_frames: int = 0,
) -> dict:
    cfg = load_config(config_path)
    if not cfg.sources:
        src_cfg = SourceConfig(id="cli", name="CLI Source", uri=source_uri or 0, mode=mode or "live")
    else:
        src_cfg = cfg.sources[0].model_copy()
        if source_uri is not None:
            src_cfg.uri = int(source_uri) if source_uri.isdigit() else source_uri
        if mode is not None:
            src_cfg.mode = mode  # type: ignore[assignment]

    if debug is not None:
        cfg.features.debug_overlay = debug

    pipeline = SourcePipeline(cfg, src_cfg)
    pipeline.start()
    frames_processed = 0
    incidents_confirmed = 0
    t_start = time.monotonic()

    try:
        while True:
            if max_frames > 0 and frames_processed >= max_frames:
                break

            out = pipeline.step(timeout=0.1)
            if out is None:
                if pipeline.source.state in (ConnectionState.EOF, ConnectionState.OFFLINE):
                    break
                continue

            frames_processed += 1
            incidents_confirmed += len(out.newly_confirmed)

            if display:
                cv2.imshow(f"Accident Detection - {src_cfg.name}", out.annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("d"):
                    pipeline.debug_mode = not pipeline.debug_mode
    finally:
        pipeline.stop()
        if display:
            cv2.destroyAllWindows()

    elapsed = max(1e-4, time.monotonic() - t_start)
    avg_fps = frames_processed / elapsed
    logger.info(
        "Processed %d frames in %.2fs (avg %.1f FPS) | Confirmed incidents: %d",
        frames_processed,
        elapsed,
        avg_fps,
        incidents_confirmed,
    )
    return {
        "frames": frames_processed,
        "elapsed_sec": elapsed,
        "avg_fps": avg_fps,
        "incidents_confirmed": incidents_confirmed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Live detection, tracking & motion preview")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--source", default=None, help="Override source URI")
    parser.add_argument("--mode", choices=["live", "simulate_live", "offline"], default=None)
    parser.add_argument("--no-display", action="store_true", help="Run headless without OpenCV window")
    parser.add_argument("--debug", action="store_true", help="Enable debug cue overlay")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = unlimited)")
    args = parser.parse_args()

    run_preview(
        config_path=args.config,
        source_uri=args.source,
        mode=args.mode,
        display=not args.no_display,
        debug=True if args.debug else None,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
