# System Architecture & Detection Logic

This document explains how each module works and why each design decision was made, so you can answer technical questions during your demo.

---

## 1. Why Motion Reasoning Instead of an "Accident" Image Classifier?
A single-frame YOLO model trained on an `"accident"` class fires constantly on:
- Heavy traffic or vehicles overlapping from a CCTV angle
- Parked/stopped cars at traffic lights
- Unusual camera angles

It also cannot tell **which** vehicles collided or **how fast** they were moving beforehand. Here, YOLO (`yolo11s.pt`) is only the **eyes**, and the decision comes from tracking road users over time and checking multiple independent physical cues.

---

## 2. Pipeline Stages

### Stage 1: Unified Capture (`src/capture/source.py`, `ring_buffer.py`)
- **Single code path** for webcam (`0`), phone IP camera (`http://...` / `rtsp://...`), MediaMTX RTSP loop, YouTube Live (`yt-dlp`), and saved files (`simulate_live` / `offline`).
- **Threaded latest-frame capture:** Live sources read in a background thread and overwrite `latest_frame`, so inference never builds a laggy queue.
- **JPEG Ring Buffer:** Holding 10 seconds of raw 1080p BGR frames in RAM takes ~1.86 GB. Storing JPEG-encoded frames (`jpeg_quality: 80`) shrinks that to ~30–60 MB on a 16 GB laptop.

### Stage 2: Detection & Tracking (`src/detection/tracker.py`)
- Runs pretrained COCO `yolo11s.pt` in **PyTorch FP16** (`half: true`) on the RTX 4060, filtering road classes: `person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`.
- **ByteTrack / BoT-SORT** assigns each road user a persistent `track_id`.
- Tracks the **ground-contact point** `(cx, y2)` (bottom center of the bounding box) because it lies on the road plane, unlike the box center which shifts with vehicle height.

### Stage 3: Scale-Free Kinematics (`src/motion/kinematics.py`)
- **Capture timestamps, not frame counts:** Live streams drop frames, so velocity is always `Δpos / (t2 - t1)`.
- **Normalized by box diagonal (`lengths / sec`):** Dividing pixel speed by `diag = sqrt(w² + h²)` makes thresholds independent of camera zoom or distance, and works without camera calibration (essential for a webcam pointed at a laptop screen).
- **Optional Homography (`src/motion/calibration.py`):** If 4 road points with known meters are calibrated via `scripts/calibrate_camera.py`, real-world `km/h` is also displayed.

### Stage 4: Multi-Cue Collision Analysis (`src/motion/collision.py`)
Two boxes overlapping in 2D means almost nothing on its own (perspective occlusion). A pair candidate requires **three cues** within `window_seconds` (`1.5s`):
1. **Convergence (`conv`):** Pair is close (`dist / mean_diag <= convergence_dist_norm`) and approaching (`closing_speed >= closing_speed_norm`) or overlapping (`IoU > 0.02`).
2. **Abrupt Kinematics (`kin`):** At least one track experiences sudden deceleration (`decel_norm >= abrupt_decel_norm`) or sharp heading deflection (`heading_change_deg >= abrupt_heading_deg`).
3. **Abnormal Aftermath (`aftermath`):** Both tracks become nearly stationary after moving, a rollover/fallen two-wheeler causes a sudden aspect-ratio shift (`aspect_ratio_delta >= 0.35`), or a pedestrian overlaps a vehicle.

Single-vehicle crashes use a stricter subset (strong kinematics + strong aftermath) at slightly lower priority.

### Stage 5: On-Demand Verification (`src/verification/verifier.py`)
- Only when a motion candidate triggers, crops the padded union box across `num_frames` (5) frames from the `RingBuffer` and runs `YOLO11s-cls` (`crash` vs. `normal`).
- If `verifier.enabled: false` or weights are not trained yet, the pipeline still works and marks incidents as `unverified`.

### Stage 6: State Machine, Clips & Severity (`src/events/`)
- **State Machine (`state_machine.py`):** `CANDIDATE → VERIFIED → CONFIRMED → CLOSED` with a spatial & track-pair cooldown (`cooldown_sec: 15.0`) so one crash produces **one** incident.
- **Evidence Clips (`clip_saver.py`):** Encodes 10s pre + 10s post frames via `ffmpeg` (`libx264`, `yuv420p`, `+faststart`) so Chrome/Edge `<video>` plays them natively.
- **Severity (`severity.py`):** `0–100` score combining pre-impact speed (`0–35`), road-user vulnerability/count (`0–30`), on-demand pose check for person-on-ground (`0` or `20`), and optional fire/smoke (`0` or `15`).

---

## 3. Threshold Reference (`config.yaml`)

| Key | Default | Meaning & Effect |
|---|---|---|
| `detector.conf` | `0.35` | Minimum YOLO confidence; lower catches distant bikes, higher cuts noise. |
| `motion.convergence_dist_norm` | `1.6` | Max distance (in vehicle diagonals) to evaluate two tracks as a pair. |
| `motion.closing_speed_norm` | `0.35` | Min approach speed (`lengths/s`) required for convergence. |
| `motion.abrupt_decel_norm` | `1.8` | Deceleration (`lengths/s²`) considered sharper than normal braking. |
| `motion.abrupt_heading_deg` | `35.0` | Sudden direction change (degrees) indicating impact deflection. |
| `motion.stationary_speed_norm` | `0.12` | Speed below which a vehicle is treated as stopped post-impact. |
| `motion.aspect_ratio_delta` | `0.35` | Relative change in `width/height` flagging a rollover or fallen bike. |
| `events.confirm_frames` | `2` | Consecutive/recent candidate hits needed before confirming. |
| `events.cooldown_sec` | `15.0` | Seconds before another incident can fire for the same tracks/location. |
