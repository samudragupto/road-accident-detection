"""Offline evaluation script over a folder of labelled video clips.

CSV format (labels.csv):
  clip,has_accident,accident_time_s
  crash_01.mp4,1,4.5
  normal_01.mp4,0,

Reports:
  - Event-level Precision, Recall, F1
  - False Alarms per Hour of video
  - Mean Detection Delay (seconds from ground-truth accident_time_s)
  - Average processing FPS and per-frame latency (ms)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from src.capture.source import ConnectionState
from src.config import SourceConfig, load_config
from src.detection.tracker import DetectorTracker
from src.pipeline import SourcePipeline


def _create_sample_eval(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    clip_path = out_dir / "normal_sample.mp4"
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (640, 360))
    for i in range(30):
        frame = np.full((360, 640, 3), 45, dtype=np.uint8)
        cv2.rectangle(frame, (40 + i * 10, 160), (110 + i * 10, 210), (0, 220, 100), -1)
        writer.write(frame)
    writer.release()

    csv_path = out_dir / "labels.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip", "has_accident", "accident_time_s"])
        w.writerow(["normal_sample.mp4", "0", ""])
    return csv_path


def evaluate(clips_dir: Path, labels_csv: Path, config_path: str = "config.yaml", tolerance_sec: float = 5.0) -> Dict:
    cfg = load_config(config_path)
    # Disable slow disk/clip side-effects during offline batch eval unless needed
    cfg.capture.post_event_seconds = 0.5
    shared_tracker = DetectorTracker(cfg.detector)

    rows: List[dict] = []
    with labels_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    tp = fp = fn = 0
    delays: List[float] = []
    total_video_sec = 0.0
    total_frames = 0
    total_proc_sec = 0.0
    latencies: List[float] = []

    for row in rows:
        clip_file = clips_dir / row["clip"]
        has_acc = int(row["has_accident"]) == 1
        gt_time = float(row["accident_time_s"]) if row.get("accident_time_s") else None

        src_cfg = SourceConfig(id=clip_file.stem, name=clip_file.name, uri=str(clip_file), mode="offline")
        pipe = SourcePipeline(cfg, src_cfg, tracker=shared_tracker)
        pipe.start()

        detected_times: List[float] = []
        clip_frames = 0
        t0 = time.monotonic()
        try:
            while True:
                out = pipe.step(timeout=0.05)
                if out is None:
                    if pipe.source.state in (ConnectionState.EOF, ConnectionState.OFFLINE):
                        break
                    continue
                clip_frames += 1
                latencies.append(out.latency_ms)
                for _ev in out.newly_confirmed:
                    detected_times.append(out.packet.timestamp)
        finally:
            fps = max(1.0, pipe.source.native_fps)
            pipe.stop()

        total_proc_sec += time.monotonic() - t0
        total_frames += clip_frames
        total_video_sec += clip_frames / fps

        if has_acc:
            matched = False
            for dt in detected_times:
                if gt_time is None or abs(dt - gt_time) <= tolerance_sec:
                    matched = True
                    if gt_time is not None:
                        delays.append(dt - gt_time)
                    break
            if matched:
                tp += 1
                fp += max(0, len(detected_times) - 1)
            else:
                fn += 1
                fp += len(detected_times)
        else:
            fp += len(detected_times)

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-6, precision + recall) if (precision + recall) > 0 else 0.0
    hours = max(1e-6, total_video_sec / 3600.0)
    fa_per_hour = fp / hours
    avg_delay = float(np.mean(delays)) if delays else 0.0
    avg_fps = total_frames / max(1e-6, total_proc_sec)
    avg_lat = float(np.mean(latencies)) if latencies else 0.0

    summary = {
        "clips_evaluated": len(rows),
        "total_video_sec": round(total_video_sec, 2),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "false_alarms_per_hour": round(fa_per_hour, 2),
        "mean_detection_delay_sec": round(avg_delay, 2),
        "avg_fps": round(avg_fps, 1),
        "avg_latency_ms": round(avg_lat, 1),
    }
    out_json = Path("outputs/eval_results.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate accident detection pipeline on labelled clips")
    parser.add_argument("--clips-dir", default="data/eval_clips")
    parser.add_argument("--labels", default="data/eval_clips/labels.csv")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--tolerance", type=float, default=5.0, help="Match tolerance (seconds) around accident_time_s")
    parser.add_argument("--create-sample-eval", action="store_true", help="Create a sample eval folder and run on it")
    args = parser.parse_args()

    clips_dir = Path(args.clips_dir)
    labels_csv = Path(args.labels)
    if args.create_sample_eval:
        labels_csv = _create_sample_eval(clips_dir)

    res = evaluate(clips_dir, labels_csv, config_path=args.config, tolerance_sec=args.tolerance)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
