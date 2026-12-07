"""Multi-frame CPU license plate OCR & vehicle crop extraction for authority reporting.

Uses rapidocr-onnxruntime on CPU (zero PyTorch CUDA DLL conflicts).
To maximize readability on CCTV footage:
  1. Scans multiple historical frames from the RingBuffer for each involved track
     (before motion blur / occlusion at impact).
  2. Ranks candidate crops by (area * Laplacian sharpness) and saves the sharpest
     vehicle crop for the dashboard & authority report.
  3. Applies 3x upscaling + CLAHE contrast enhancement + unsharp masking before OCR.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.capture.ring_buffer import BufferedFrame
from src.detection.tracker import TrackState

logger = logging.getLogger(__name__)

_OCR_ENGINE = None
_OCR_INIT_TRIED = False
_PLATE_RE = re.compile(r"^[A-Z0-9]{4,12}$")
VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck"}


def _get_ocr():
    global _OCR_ENGINE, _OCR_INIT_TRIED
    if _OCR_INIT_TRIED:
        return _OCR_ENGINE
    _OCR_INIT_TRIED = True
    try:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR()
        logger.info("Initialized CPU RapidOCR for license plate reading.")
    except Exception as exc:
        logger.info("RapidOCR not available (%s); plates will be marked unreadable.", exc)
        _OCR_ENGINE = None
    return _OCR_ENGINE


def classify_dominant_color(crop_bgr: np.ndarray) -> str:
    """Estimate dominant vehicle paint color from the center 50% of the crop."""
    if crop_bgr is None or crop_bgr.size == 0:
        return "unknown"
    h, w = crop_bgr.shape[:2]
    center = crop_bgr[int(h * 0.25) : int(h * 0.75), int(w * 0.25) : int(w * 0.75)]
    if center.size == 0:
        center = crop_bgr
    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    med_h = float(np.median(hsv[:, :, 0]))
    med_s = float(np.median(hsv[:, :, 1]))
    med_v = float(np.median(hsv[:, :, 2]))

    if med_s < 40:
        if med_v < 65:
            return "black"
        if med_v > 180:
            return "white"
        return "silver/gray"
    if med_h < 10 or med_h >= 170:
        return "red"
    if med_h < 25:
        return "orange/yellow"
    if med_h < 38:
        return "yellow"
    if med_h < 85:
        return "green"
    if med_h < 130:
        return "blue"
    return "purple/other"


def _enhance_for_ocr(img: np.ndarray) -> np.ndarray:
    """Upscale, boost local contrast (CLAHE), and sharpen for CCTV plate OCR."""
    if img.shape[1] < 320:
        scale = min(3.5, 320.0 / max(1, img.shape[1]))
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(enhanced, (0, 0), 1.2)
    return cv2.addWeighted(enhanced, 1.45, blur, -0.45, 0)


def _crop_sharpness(crop: np.ndarray) -> float:
    if crop is None or crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _run_ocr_on_region(ocr, region: np.ndarray) -> Tuple[Optional[str], float]:
    try:
        result, _ = ocr(region)
        if not result:
            return None, 0.0
        best_text: Optional[str] = None
        best_conf = 0.0
        for item in result:
            raw_text = str(item[1]).upper()
            conf = float(item[2]) if len(item) > 2 else 0.5
            text = re.sub(r"[^A-Z0-9]", "", raw_text)
            if _PLATE_RE.match(text) and any(ch.isdigit() for ch in text):
                if conf > best_conf:
                    best_conf = conf
                    best_text = text
        return best_text, best_conf
    except Exception:
        return None, 0.0


def attempt_plate_read(crop_bgr: np.ndarray) -> str:
    """Run enhanced CPU RapidOCR on a vehicle crop. Never raises."""
    ocr = _get_ocr()
    if ocr is None or crop_bgr is None or crop_bgr.size == 0:
        return "plate not readable"
    h, w = crop_bgr.shape[:2]
    if w < 36 or h < 28:
        return "plate not readable"

    lower = crop_bgr[int(h * 0.35) :, :]
    text, _ = _run_ocr_on_region(ocr, _enhance_for_ocr(lower))
    if text:
        return text
    if lower.shape[1] < 280:
        scale = min(3.0, 280.0 / max(1, lower.shape[1]))
        lower_up = cv2.resize(lower, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    else:
        lower_up = lower
    text, _ = _run_ocr_on_region(ocr, lower_up)
    if text:
        return text
    return "plate not readable"


def extract_incident_plates(
    frame: np.ndarray,
    tracks: List[TrackState],
    involved_track_ids: Tuple[int, ...],
    buffered_frames: Optional[List[BufferedFrame]] = None,
    event_id: Optional[str] = None,
    snapshots_dir: str | Path = "outputs/snapshots",
) -> List[Dict[str, Any]]:
    """Extract sharpest vehicle crop, color, and multi-frame plate read per involved vehicle."""
    h, w = frame.shape[:2]
    track_map = {t.track_id: t for t in tracks if t.latest is not None}
    buffered_frames = buffered_frames or []
    snap_dir = Path(snapshots_dir)
    out: List[Dict[str, Any]] = []

    for tid in involved_track_ids:
        tr = track_map.get(tid)
        if tr is None or tr.latest is None or tr.class_name not in VEHICLE_CLASSES:
            continue

        candidate_crops: List[Tuple[float, np.ndarray]] = []
        x1, y1, x2, y2 = map(int, tr.latest.bbox)
        curr_crop = frame[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
        if curr_crop.size > 0:
            score = (curr_crop.shape[0] * curr_crop.shape[1]) * (1.0 + _crop_sharpness(curr_crop) / 100.0)
            candidate_crops.append((score, curr_crop))

        if buffered_frames and len(tr.history) >= 2:
            hist_list = list(tr.history)[:-1]
            step = max(1, len(hist_list) // 6)
            for obs in hist_list[::step][-6:]:
                closest_bf = min(buffered_frames, key=lambda bf: abs(bf.timestamp - obs.timestamp))
                if abs(closest_bf.timestamp - obs.timestamp) > 0.25:
                    continue
                img = cv2.imdecode(np.frombuffer(closest_bf.jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                ih, iw = img.shape[:2]
                bx1, by1, bx2, by2 = map(int, obs.bbox)
                c = img[max(0, by1) : min(ih, by2), max(0, bx1) : min(iw, bx2)]
                if c.size > 0 and c.shape[0] >= 28 and c.shape[1] >= 36:
                    sc = (c.shape[0] * c.shape[1]) * (1.0 + _crop_sharpness(c) / 100.0)
                    candidate_crops.append((sc, c))

        candidate_crops.sort(key=lambda item: item[0], reverse=True)
        best_crop = candidate_crops[0][1] if candidate_crops else curr_crop

        plate_text = "plate not readable"
        for _, c in candidate_crops[:3]:
            res = attempt_plate_read(c)
            if res != "plate not readable":
                plate_text = res
                break

        crop_path_str: Optional[str] = None
        if event_id and best_crop is not None and best_crop.size > 0:
            snap_dir.mkdir(parents=True, exist_ok=True)
            cp = snap_dir / f"{event_id}_veh_{tid}.jpg"
            cv2.imwrite(str(cp), best_crop)
            crop_path_str = str(cp)

        out.append(
            {
                "track_id": tid,
                "class_name": tr.class_name,
                "color": classify_dominant_color(best_crop),
                "plate_text": plate_text,
                "crop_path": crop_path_str,
            }
        )
    return out
