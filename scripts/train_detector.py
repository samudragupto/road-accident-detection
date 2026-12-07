"""Optional YOLO11s object detector fine-tuning script (IDD / UA-DETRAC / D-Fire).

Hardware defaults for RTX 4060 (8 GB VRAM) + 16 GB RAM:
  - imgsz: 640, batch: 16, amp: True, workers <= 4, cache: False
"""

from __future__ import annotations

import argparse

import torch
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO11s detector on custom dataset YAML")
    parser.add_argument("--data", required=True, help="Path to Ultralytics dataset YAML (e.g., idd.yaml, dfire.yaml)")
    parser.add_argument("--model", default="models/yolo11s.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", default="detector_finetune")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=min(4, max(0, args.workers)),
        cache=False,
        amp=True,
        device=0 if torch.cuda.is_available() else "cpu",
        project="runs/detector",
        name=args.name,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
