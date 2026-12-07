"""Interactive 4-point road homography calibration tool.

Usage:
  .\.venv\Scripts\python.exe scripts\calibrate_camera.py --source data/samples/test_traffic.mp4 --id cam_main
Click 4 points on the road surface in clockwise order (top-left, top-right,
bottom-right, bottom-left), then enter the real-world width and length in meters.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from src.capture.source import VideoSource
from src.config import SourceConfig
from src.motion.calibration import HomographyCalibrator


def main() -> None:
    parser = argparse.ArgumentParser(description="4-point homography calibration tool")
    parser.add_argument("--source", required=True, help="Camera index, RTSP URL, or video path")
    parser.add_argument("--id", required=True, help="Source ID matching config.yaml")
    parser.add_argument("--out-dir", default="data/calibrations")
    args = parser.parse_args()

    uri = int(args.source) if args.source.isdigit() else args.source
    src = VideoSource(SourceConfig(id=args.id, uri=uri, mode="offline" if Path(str(uri)).exists() else "live"))
    src.start()
    pkt = None
    for _ in range(30):
        pkt = src.read(timeout=0.2)
        if pkt is not None:
            break
    src.stop()

    if pkt is None:
        raise RuntimeError(f"Could not read a frame from {args.source}")

    frame = pkt.frame.copy()
    points: List[List[float]] = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append([float(x), float(y)])
            cv2.circle(frame, (x, y), 6, (0, 255, 255), -1)
            cv2.putText(frame, str(len(points)), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            if len(points) > 1:
                cv2.line(frame, tuple(map(int, points[-2])), (x, y), (0, 255, 0), 2)
            if len(points) == 4:
                cv2.line(frame, tuple(map(int, points[3])), tuple(map(int, points[0])), (0, 255, 0), 2)
            cv2.imshow("Click 4 Road Points (press any key when done)", frame)

    cv2.imshow("Click 4 Road Points (press any key when done)", frame)
    cv2.setMouseCallback("Click 4 Road Points (press any key when done)", on_mouse)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    if len(points) != 4:
        print(f"Expected 4 points, got {len(points)}. Calibration cancelled.")
        return

    width_m = float(input("Enter real-world width (meters) between point 1 & 2: "))
    length_m = float(input("Enter real-world length (meters) between point 2 & 3: "))

    cal = HomographyCalibrator(points, width_m, length_m)
    saved = cal.save(args.id, points, args.out_dir)
    print(f"Saved calibration to {saved}")


if __name__ == "__main__":
    main()
