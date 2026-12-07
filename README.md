# Real-Time Road Accident Detection System

![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)
![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%2012.4-ee4c2c.svg)
![YOLO11](https://img.shields.io/badge/Ultralytics-YOLO11s-00b4d8.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-MJPEG%20%2B%20SSE-009688.svg)
![Tests](https://img.shields.io/badge/Tests-17%20Passed-2ea44f.svg)

An explainable, real-time road accident detection and authority-reporting pipeline built to run **100% locally** on a single Windows 11 laptop (**RTX 4060 8 GB VRAM, 16 GB RAM**).

Instead of a naive frame-level `"accident"` image classifier that fires constantly on overlapping traffic, **YOLO is only the eyes**, and crash decisions come from **multi-cue motion reasoning over time** followed by on-demand visual verification and pixel-accurate localization.

```mermaid
flowchart LR
    S["VideoSource<br/>(Webcam / RTSP / HTTP / YouTube / File)"] -->|latest frame + timestamp| D["Detector + Tracker<br/>(YOLO11s FP16 + ByteTrack)"]
    D -->|ground-contact tracks| M["Scale-Free Kinematics<br/>& Multi-Cue Collision"]
    S -->|JPEG frames| RB["RAM-Safe Ring Buffer<br/>(10s pre-event)"]
    M -->|candidate| V["On-Demand Verifier & Localizer<br/>(YOLO11s-cls + YOLO11s-det)"]
    M -->|TTC < thresh| NM["Near-Miss + Risk Heatmap"]
    V -->|confirmed| SM["Event State Machine<br/>(candidate→verified→confirmed→closed)"]
    SM --> OUT["H.264 Clip + Plate OCR + Severity<br/>SQLite + Desktop/UI Alerts + HTML/PDF Report"]
```

---

## Key Features

### Core Pipeline
- **Unified Live Input Layer ([source.py](src/capture/source.py)):** Single code path for laptop/USB webcam, phone IP camera (HTTP/RTSP), local looping RTSP stream ([stream_rtsp.ps1](scripts/stream_rtsp.ps1)), YouTube Live (`yt-dlp`), and saved files (`simulate_live` with frame dropping or `offline` for evaluation). Includes exponential-backoff reconnect and per-source ROI cropping.
- **RAM-Safe Pre-Event Buffer ([ring_buffer.py](src/capture/ring_buffer.py)):** Stores JPEG-compressed frames (~30–60 MB for 10s instead of ~1.9 GB raw BGR).
- **Scale-Free, Timestamp-Based Motion Analysis ([kinematics.py](src/motion/kinematics.py), [collision.py](src/motion/collision.py)):** Normalizes speed by bounding-box diagonal (`lengths/sec`) and uses capture timestamps instead of frame counts, working without camera calibration (with optional 4-point homography in [calibrate_camera.py](scripts/calibrate_camera.py) for `km/h`). Requires convergence, abrupt deceleration/heading deflection, and abnormal aftermath within a short window.
- **On-Demand Verifier & Accident Localizer ([verifier.py](src/verification/verifier.py), [localizer.py](src/verification/localizer.py)):** Runs only on motion-triggered candidates to confirm crashes and snap the red bounding box onto the exact impact site.
- **State Machine, Evidence Clips & Severity ([state_machine.py](src/events/state_machine.py), [clip_saver.py](src/events/clip_saver.py), [severity.py](src/events/severity.py)):** Prevents duplicate alerts via cooldown, encodes ~10s pre + ~10s post **H.264 MP4** clips via `ffmpeg`, and computes `low` / `medium` / `high` severity (0–100).

### Authority Reporting & Differentiators
- **Multi-Frame License Plate OCR ([plate_ocr.py](src/events/plate_ocr.py)):** Scans historical `RingBuffer` frames per involved vehicle, selects the sharpest crop, applies CLAHE + unsharp masking + upscaling, and runs CPU-only `rapidocr-onnxruntime` (zero PyTorch CUDA conflicts).
- **Near-Miss Detection & Risk Heatmap ([near_miss.py](src/motion/near_miss.py)):** Computes Time-to-Collision (TTC) and accumulates a spatial `COLORMAP_JET` risk overlay.
- **Hit-and-Run Tracking ([hit_and_run.py](src/events/hit_and_run.py)):** Flags fleeing vehicles with dominant color, exit direction, crop, and plate attempt.
- **Real-Time Alerts ([notifier.py](src/alerts/notifier.py)):** FastAPI SSE dashboard toast + Web Audio chime, Windows 11 desktop notifications + system sound, `outputs/alerts.log`, and optional webhook URL.
- **Self-Contained Web Dashboard ([app.py](src/api/app.py), [src/dashboard/](src/dashboard/)):** Live MJPEG stream, one-click video/webcam switcher, live debug & heatmap toggles, incident feed with H.264 video playback, vehicle crops, and printable HTML/PDF reports ([report_gen.py](src/reporting/report_gen.py)).

---

## Model Training & Observed Benchmarks

All training and verification ran locally on **Lenovo LOQ 15APH8 (Ryzen 7 7840HS, RTX 4060 Laptop GPU 8 GB, 16 GB RAM, Windows 11)**:

| Model | Dataset | Split Sizes | Observed Metrics |
|---|---|---|---|
| **Crash Verifier** (`models/verifier_cls.pt`, `yolo11s-cls`, 40 epochs) | [`justjuu/traffic-accident-cctv-object-detection`](https://huggingface.co/datasets/justjuu/traffic-accident-cctv-object-detection) (CC0 CCTV crops) | 4,048 train / 662 val / 601 test | **90.9% Val Top-1**, **87.19% Test Top-1** (`0.3 ms` inference) |
| **Accident Localizer** (`models/accident_localizer.pt`, `yolo11s`, 25 epochs) | `justjuu/traffic-accident-cctv-object-detection` (YOLO bbox format) | 2,122 train / 316 val / 325 test | **`accident` mAP50 = 0.826**, **Recall = 0.823** (`3.1 ms` inference) |

- **Automated Test Suite:** `pytest -v` — **17/17 tests passing**.
- **Real CCTV Clip Verification:** Tested across **18 real clips** in `data/samples/` (13 crash clips + 5 normal traffic clips) at **31–64+ FPS** (`yolo11s.pt` FP16). Normal CCTV intersection clips (`normal_hikvision.mp4`, `normal_ipcam.mp4`, `normal_traffic_ipcam2.mp4`) achieved **0 false alarms**, and **11 of 13** crash clips triggered confirmed incidents with localizer + verifier agreement.

---

## Quickstart (Windows 11)

### 1. Environment Setup
Prerequisites: **Python 3.11** (`py -3.11`), **NVIDIA CUDA drivers**, and **`ffmpeg`** on `PATH`.
```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
```

### 2. Run the Web Dashboard
```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** in Chrome or Edge. Use the topbar dropdown to switch between all sample CCTV videos or **Webcam 0 (Live)** without restarting.

### 3. CLI Preview (Optional)
```powershell
.\.venv\Scripts\python.exe -m src.run_preview --source data/samples/crash_bridge_1.mp4 --mode simulate_live --debug
```
Press `d` to toggle the debug cue overlay, `q` to quit.

### 4. Training & Offline Evaluation
```powershell
# Prepare verifier dataset from clips or downloaded folders
.\.venv\Scripts\python.exe scripts\prepare_verifier_data.py --from-samples data/samples --out data/verifier_dataset

# Train CrashVerifier (batch=16, amp=True, cache=False)
.\.venv\Scripts\python.exe scripts\train_verifier.py --data data/verifier_dataset --epochs 25 --batch 16

# Evaluate offline over labelled clips
.\.venv\Scripts\python.exe scripts\evaluate.py --clips-dir data/eval_clips --labels data/eval_clips/labels.csv
```

---

## Repository Structure
```text
├── config.yaml                 # Sources, ROI, thresholds, model paths, feature toggles
├── requirements.txt            # Python 3.11 dependencies
├── docs/
│   ├── ARCHITECTURE.md         # Plain-language guide to detection logic & thresholds
│   └── DEMO_GUIDE.md           # Webcam-at-screen setup, MediaMTX RTSP fallback, tuning
├── src/
│   ├── capture/                # VideoSource & JPEG RingBuffer
│   ├── detection/              # YOLO11s FP16 + ByteTrack/BoT-SORT
│   ├── motion/                 # Kinematics, collision cues, near-miss TTC, calibration, stretch
│   ├── verification/           # Multi-frame CrashVerifier & AccidentLocalizer
│   ├── events/                 # State machine, severity, H.264 clip saver, plate OCR, SQLite
│   ├── alerts/                 # SSE + Windows 11 desktop toast + webhook notifier
│   ├── reporting/              # Printable HTML/PDF authority report generator
│   ├── api/                    # FastAPI MJPEG + SSE + REST backend
│   └── dashboard/              # Self-contained dark-mode SPA frontend
├── scripts/                    # Setup, RTSP loop, calibration, training & evaluation scripts
├── data/samples/               # 17+ real CCTV crash & traffic sample clips
├── models/                     # Trained verifier_cls.pt & accident_localizer.pt
└── tests/                      # 17 unit & integration tests across all 7 milestones
```
