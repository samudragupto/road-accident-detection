# Demo-Day Guide

## 1. Primary Setup: Webcam Pointed at a Second Screen
1. Play your CCTV accident footage on a second monitor or phone/tablet in full-screen.
2. Position your laptop webcam squarely in front of the screen, avoiding overhead glare and reflections.
3. Crop out the monitor bezel and room background using `roi` in `config.yaml`:
   ```yaml
   sources:
     - id: cam_main
       uri: 0
       mode: "live"
       roi: [0.10, 0.10, 0.90, 0.90]  # [x1, y1, x2, y2] in 0..1
   ```
4. Start the dashboard:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
   ```
   Open `http://127.0.0.1:8000` and turn **Debug Overlay: ON** if you want to explain the live `conv`, `kin`, and `aftermath` cue values to judges.

---

## 2. Fallback Setup: Local RTSP Loop (No Glare / Moiré)
If room lighting ruins the webcam-at-screen feed, stream a saved video file as a live RTSP CCTV camera:
1. Download `mediamtx_windows_amd64.zip` from MediaMTX releases and extract `mediamtx.exe` to `tools\mediamtx\mediamtx.exe`.
2. Start the looping RTSP feed in Terminal 1:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\stream_rtsp.ps1 -VideoPath data\samples\your_crash.mp4
   ```
3. In `config.yaml`, set:
   ```yaml
   uri: "rtsp://127.0.0.1:8554/traffic"
   mode: "live"
   ```
4. Start `uvicorn src.api.app:app` in Terminal 2.

---

## 3. Phone IP Camera & YouTube Live
- **Phone (IP Webcam / DroidCam):** Set `uri: "http://<phone-ip>:8080/video"` (or `rtsp://...`) with `mode: "live"`.
- **YouTube Live Traffic Cam:** Set `uri: "https://www.youtube.com/watch?v=..."` with `mode: "live"` (resolved automatically via `yt-dlp`).

---

## 4. Day-Of Tuning Cheat Sheet
- **Missed a crash (too strict)?** Lower `motion.abrupt_decel_norm` (`1.8 → 1.3`) or `motion.abrupt_heading_deg` (`35 → 25`), or set `events.confirm_frames: 1`.
- **False alarms on normal braking / overlaps?** Raise `motion.abrupt_decel_norm` (`1.8 → 2.4`), raise `events.confirm_frames` (`2 → 3`), or enable your trained `verifier.enabled: true`.
- **Low FPS on screen?** Lower `capture.max_width` (`1280 → 960`) or keep `detector.tracker: "bytetrack.yaml"`.
