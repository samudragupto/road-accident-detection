"""Structured incident report generator (HTML template + optional on-demand VLM)."""

from __future__ import annotations

import base64
import html
import logging
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def _encode_image_b64(path_str: Optional[str]) -> str:
    if not path_str:
        return ""
    p = Path(path_str)
    if not p.exists():
        return ""
    data = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{data}"


def generate_vlm_description(snapshot_path: Optional[str]) -> Optional[str]:
    """Optional on-demand VLM scene description (Florence-2/Moondream), freed immediately.

    Off by default to protect 8 GB VRAM during live inference.
    """
    if not snapshot_path or not Path(snapshot_path).exists():
        return None
    try:
        import gc
        import torch
        from PIL import Image
        from transformers import AutoModelForCausalLM, AutoProcessor

        model_id = "microsoft/Florence-2-base"
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, trust_remote_code=True).to(device)
        img = Image.open(snapshot_path).convert("RGB")
        inputs = processor(text="<MORE_DETAILED_CAPTION>", images=img, return_tensors="pt").to(device, dtype)
        out_ids = model.generate(**inputs, max_new_tokens=120)
        text = processor.batch_decode(out_ids, skip_special_tokens=True)[0]
        del model, processor, inputs, out_ids
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return text
    except Exception as exc:
        logger.info("On-demand VLM description skipped: %s", exc)
        return None


def generate_html_report(
    incident: Dict[str, Any],
    out_dir: str | Path = "outputs/reports",
    vlm_enabled: bool = False,
) -> Path:
    """Render a self-contained HTML incident report from SQLite record."""
    out_path = Path(out_dir) / f"{incident['event_id']}.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    snap_b64 = _encode_image_b64(incident.get("snapshot_path"))
    snap_html = f'<img src="{snap_b64}" alt="Incident Snapshot" style="max-width:100%;border-radius:8px;" />' if snap_b64 else "<p>No snapshot available.</p>"

    hr_html = ""
    if incident.get("hit_and_run") and incident.get("hit_and_run_details"):
        hr = incident["hit_and_run_details"]
        flee_b64 = _encode_image_b64(hr.get("crop_path"))
        flee_img = f'<img src="{flee_b64}" style="max-width:260px;border-radius:6px;margin-top:8px;" />' if flee_b64 else ""
        hr_html = f"""
        <section class="card danger">
          <h2>Hit-and-Run Alert</h2>
          <ul>
            <li><strong>Fleeing Vehicle:</strong> {html.escape(str(hr.get('vehicle_class')))} (Track #{hr.get('fleeing_track_id')})</li>
            <li><strong>Dominant Color:</strong> {html.escape(str(hr.get('dominant_color')))}</li>
            <li><strong>Exit Direction:</strong> {html.escape(str(hr.get('exit_direction')))}</li>
            <li><strong>Plate Read:</strong> {html.escape(str(hr.get('plate_text')))}</li>
          </ul>
          {flee_img}
        </section>
        """

    vlm_html = ""
    if vlm_enabled:
        desc = generate_vlm_description(incident.get("snapshot_path"))
        if desc:
            vlm_html = f"<section class='card'><h2>AI Scene Description</h2><p>{html.escape(desc)}</p></section>"

    ver = incident.get("verified")
    ver_str = "Unverified (classifier disabled)" if ver is None else (f"Verified ({incident.get('verifier_prob')})" if ver else "Rejected")
    cues = incident.get("cues", {})

    plates = incident.get("plates") or []
    plates_rows = ""
    for p in plates:
        crop_b64 = _encode_image_b64(p.get("crop_path"))
        thumb = f'<br/><img src="{crop_b64}" style="max-height:110px;border-radius:6px;margin-top:4px;" />' if crop_b64 else ""
        plates_rows += (
            f"<li>Track #{p.get('track_id')} ({html.escape(str(p.get('class_name')))}, {html.escape(str(p.get('color')))}): "
            f"<strong>{html.escape(str(p.get('plate_text')))}</strong>{thumb}</li>"
        )
    plates_html = (
        f"<section class='card'><h2>Vehicle &amp; Number Plate Identification</h2><ul>{plates_rows}</ul></section>"
        if plates_rows
        else ""
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Incident Report #{html.escape(incident['event_id'])}</title>
  <style>
    body {{ font-family: Segoe UI, Arial, sans-serif; margin: 32px auto; max-width: 860px; color: #1f2328; line-height: 1.5; }}
    h1 {{ border-bottom: 2px solid #d0d7de; padding-bottom: 8px; }}
    .card {{ border: 1px solid #d0d7de; border-radius: 8px; padding: 16px; margin-bottom: 16px; background: #f6f8fa; }}
    .danger {{ border-color: #cf222e; background: #ffebe9; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ text-align: left; padding: 6px 10px; border-bottom: 1px solid #d0d7de; }}
    @media print {{ .no-print {{ display: none; }} }}
  </style>
</head>
<body>
  <div class="no-print" style="float:right;"><button onclick="window.print()">Print / Save PDF</button></div>
  <h1>Road Accident Incident Report — #{html.escape(incident['event_id'])}</h1>
  <section class="card">
    <table>
      <tr><th>Camera</th><td>{html.escape(str(incident.get('source_name')))} ({html.escape(str(incident.get('location')))})</td></tr>
      <tr><th>Timestamp (UTC)</th><td>{html.escape(str(incident.get('created_utc')))}</td></tr>
      <tr><th>Accident Type</th><td>{html.escape(str(incident.get('accident_type')))}</td></tr>
      <tr><th>Severity</th><td>{html.escape(str(incident.get('severity_label', '')).upper())} ({incident.get('severity_score')}/100)</td></tr>
      <tr><th>Verification</th><td>{html.escape(ver_str)}</td></tr>
      <tr><th>Involved Road Users</th><td>{html.escape(', '.join(incident.get('class_names', [])))} (Tracks: {incident.get('track_ids')})</td></tr>
      <tr><th>Motion Cues</th><td>conv={cues.get('conv', 0)} | kin={cues.get('kin', 0)} | aftermath={cues.get('aftermath', 0)} | decel={cues.get('decel', 0)} L/s&sup2;</td></tr>
    </table>
  </section>
  {plates_html}
  {hr_html}
  {vlm_html}
  <section class="card">
    <h2>Keyframe Snapshot</h2>
    {snap_html}
  </section>
</body>
</html>"""
    out_path.write_text(doc, encoding="utf-8")
    return out_path
