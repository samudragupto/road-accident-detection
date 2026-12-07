"""Prepare YOLO-cls dataset (crash vs. normal) for the CrashVerifier.

Supports:
  1. Organizing downloaded CADP / CCD / DoTA / Roboflow images into:
     <out_dir>/train/{crash,normal} and <out_dir>/val/{crash,normal}
  2. Extracting hard negatives (overlapping non-crashing vehicles) from normal
     traffic videos using the pretrained detector so the verifier learns to
     reject 2D perspective overlaps.
  3. Creating a tiny synthetic smoke-test dataset (--create-smoke-dataset) to
     verify the training script on this machine.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np


def create_smoke_dataset(out_dir: Path, count_per_split: int = 8) -> Path:
    for split in ("train", "val"):
        for cls_name, color in (("crash", (40, 40, 220)), ("normal", (60, 200, 80))):
            d = out_dir / split / cls_name
            d.mkdir(parents=True, exist_ok=True)
            for i in range(count_per_split):
                img = np.full((224, 224, 3), 50, dtype=np.uint8)
                cv2.rectangle(img, (30 + i * 3, 60), (190, 160), color, -1)
                cv2.imwrite(str(d / f"{cls_name}_{i:03d}.jpg"), img)
    return out_dir


def split_folder_into_cls(src_crash: Path, src_normal: Path, out_dir: Path, val_ratio: float = 0.2) -> None:
    rng = np.random.default_rng(42)
    for cls_name, src in (("crash", src_crash), ("normal", src_normal)):
        files: List[Path] = sorted(
            p for p in src.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        rng.shuffle(files)
        n_val = max(1, int(len(files) * val_ratio)) if files else 0
        for idx, p in enumerate(files):
            split = "val" if idx < n_val else "train"
            dest = out_dir / split / cls_name / p.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)


def extract_from_samples(samples_dir: Path, out_dir: Path, max_crops_per_clip: int = 45) -> None:
    """Extract crash crops and normal/hard-negative overlap crops from data/samples/*.mp4."""
    from src.capture.source import ConnectionState, VideoSource
    from src.config import DetectorConfig, SourceConfig
    from src.detection.tracker import DetectorTracker

    raw_crash = out_dir / "_raw" / "crash"
    raw_normal = out_dir / "_raw" / "normal"
    raw_crash.mkdir(parents=True, exist_ok=True)
    raw_normal.mkdir(parents=True, exist_ok=True)

    tracker = DetectorTracker(DetectorConfig(model_path="models/yolo11s.pt", half=True))
    clips = sorted(p for p in samples_dir.glob("*.mp4") if p.name != "test_traffic.mp4")

    for clip in clips:
        is_crash_clip = clip.name.startswith("crash_")
        dest_dir = raw_crash if is_crash_clip else raw_normal
        src = VideoSource(SourceConfig(id=clip.stem, uri=str(clip), mode="offline"), max_width=960)
        src.start()
        saved = 0
        frame_idx = 0
        try:
            while saved < max_crops_per_clip:
                pkt = src.read(timeout=0.05)
                if pkt is None:
                    if src.state in (ConnectionState.EOF, ConnectionState.OFFLINE):
                        break
                    continue
                frame_idx += 1
                if frame_idx % 5 != 0:
                    continue
                tracks = tracker.update(pkt.frame, pkt.timestamp)
                if len(tracks) < 2:
                    continue
                # Find closest pair of tracks in frame
                best_pair = None
                best_dist = 1e9
                for i in range(len(tracks)):
                    for j in range(i + 1, len(tracks)):
                        a, b = tracks[i].latest, tracks[j].latest
                        if a is None or b is None:
                            continue
                        d = float(np.hypot(a.cx - b.cx, a.y2 - b.y2)) / max(1.0, 0.5 * (a.diag + b.diag))
                        if d < best_dist:
                            best_dist = d
                            best_pair = (a.bbox, b.bbox)
                if best_pair is None or best_dist > 1.8:
                    continue
                ux1 = max(0, int(min(best_pair[0][0], best_pair[1][0]) - 25))
                uy1 = max(0, int(min(best_pair[0][1], best_pair[1][1]) - 25))
                ux2 = min(pkt.frame.shape[1], int(max(best_pair[0][2], best_pair[1][2]) + 25))
                uy2 = min(pkt.frame.shape[0], int(max(best_pair[0][3], best_pair[1][3]) + 25))
                crop = pkt.frame[uy1:uy2, ux1:ux2]
                if crop.size > 0 and crop.shape[0] >= 32 and crop.shape[1] >= 32:
                    cv2.imwrite(str(dest_dir / f"{clip.stem}_{frame_idx:04d}.jpg"), crop)
                    saved += 1
        finally:
            src.stop()
            tracker.tracks.clear()
        print(f"Extracted {saved} crops from {clip.name} -> {'crash' if is_crash_clip else 'normal'}")

    split_folder_into_cls(raw_crash, raw_normal, out_dir, val_ratio=0.2)
    shutil.rmtree(out_dir / "_raw", ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare CrashVerifier YOLO-cls dataset")
    parser.add_argument("--out", default="data/verifier_dataset", help="Output dataset directory")
    parser.add_argument("--crash-dir", default=None, help="Folder of crash crop images")
    parser.add_argument("--normal-dir", default=None, help="Folder of normal/hard-negative crop images")
    parser.add_argument("--from-samples", default=None, help="Extract crops automatically from data/samples/*.mp4")
    parser.add_argument("--create-smoke-dataset", action="store_true", help="Create tiny synthetic dataset for smoke testing")
    args = parser.parse_args()

    out_dir = Path(args.out)
    if args.create_smoke_dataset:
        create_smoke_dataset(out_dir)
        print(f"Created smoke-test classification dataset at {out_dir}")
        return

    if args.from_samples:
        extract_from_samples(Path(args.from_samples), out_dir)
        print(f"Prepared real-sample YOLO-cls dataset at {out_dir}")
        return

    if not args.crash_dir or not args.normal_dir:
        parser.error("Provide --crash-dir and --normal-dir, or use --create-smoke-dataset")

    split_folder_into_cls(Path(args.crash_dir), Path(args.normal_dir), out_dir)
    print(f"Prepared YOLO-cls dataset at {out_dir}")


if __name__ == "__main__":
    main()
