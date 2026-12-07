"""Train the multi-frame CrashVerifier (YOLO11s-cls: crash vs. normal).

Hardware defaults tuned for RTX 4060 (8 GB VRAM) + 16 GB RAM:
  - imgsz: 224 (classification) or 640
  - batch: 16
  - amp: True (mixed precision)
  - workers: 4 (or <= 4)
  - cache: False (avoids exhausting 16 GB system RAM)
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO11s-cls crash verifier")
    parser.add_argument("--data", default="data/verifier_dataset", help="Dataset root with train/ and val/")
    parser.add_argument("--model", default="yolo11s-cls.pt", help="Base classification weights")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", default="models/verifier_cls.pt", help="Where to copy best.pt")
    args = parser.parse_args()

    workers = min(4, max(0, args.workers))
    device = 0 if torch.cuda.is_available() else "cpu"

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=workers,
        cache=False,
        amp=True,
        device=device,
        project="runs/verifier",
        name="train",
        exist_ok=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if best_pt.exists():
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, out_path)
        print(f"Saved best verifier weights to {out_path}")


if __name__ == "__main__":
    main()
