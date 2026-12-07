"""Real-time alert dispatcher: Dashboard SSE + Windows 11 desktop toast + sound + optional webhook."""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import AlertsConfig

logger = logging.getLogger(__name__)


def _send_windows_toast(title: str, message: str, play_sound: bool = True) -> None:
    """Show a native Windows balloon/toast notification without extra dependencies."""
    if sys.platform != "win32":
        return
    safe_title = title.replace("'", "''")
    safe_msg = message.replace("'", "''")
    sound_cmd = "[System.Media.SystemSounds]::Exclamation.Play();" if play_sound else ""
    ps_script = (
        "Add-Type -AssemblyName System.Windows.Forms;"
        "Add-Type -AssemblyName System.Drawing;"
        f"{sound_cmd}"
        "$n = New-Object System.Windows.Forms.NotifyIcon;"
        "$n.Icon = [System.Drawing.SystemIcons]::Warning;"
        "$n.Visible = $true;"
        f"$n.ShowBalloonTip(6000, '{safe_title}', '{safe_msg}', [System.Windows.Forms.ToolTipIcon]::Warning);"
        "Start-Sleep -Seconds 6;"
        "$n.Dispose();"
    )
    try:
        subprocess.Popen(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as exc:
        logger.debug("Desktop toast failed: %s", exc)


class AlertNotifier:
    """Thread-safe pub/sub broker + Windows desktop alert + file log + optional webhook."""

    def __init__(self, config: Optional[AlertsConfig] = None) -> None:
        self.config = config or AlertsConfig()
        self._lock = threading.Lock()
        self._subscribers: List[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=100)
        with self._lock:
            self._subscribers.append((loop, q))
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers = [(lp, sq) for lp, sq in self._subscribers if sq is not q]

    def publish(self, event_type: str, payload: Dict[str, Any]) -> None:
        msg = {"type": event_type, "data": payload}
        logger.info("Alert dispatched [%s]: %s", event_type, payload.get("event_id", ""))

        # 1. Push to connected dashboard SSE clients
        with self._lock:
            subs = list(self._subscribers)
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(q.put_nowait, msg)
            except Exception:
                pass

        # 2. On confirmed incident or hit-and-run: log, Windows desktop toast, optional webhook
        if event_type in ("incident_confirmed", "hit_and_run"):
            self._append_log(event_type, payload)
            if self.config.desktop_toast or self.config.sound_alarm:
                title = "ROAD ACCIDENT DETECTED" if event_type == "incident_confirmed" else "HIT-AND-RUN ALERT"
                cam = payload.get("source_name", payload.get("source_id", "Camera"))
                body = (
                    f"{cam}: {payload.get('accident_type', 'collision')} "
                    f"[{str(payload.get('severity_label', 'medium')).upper()} "
                    f"{payload.get('severity_score', '')}]"
                )
                threading.Thread(
                    target=_send_windows_toast,
                    args=(title, body, self.config.sound_alarm),
                    daemon=True,
                ).start()

            if self.config.webhook_url:
                threading.Thread(
                    target=self._post_webhook,
                    args=(self.config.webhook_url, msg),
                    daemon=True,
                ).start()

    def _append_log(self, event_type: str, payload: Dict[str, Any]) -> None:
        try:
            p = Path(self.config.log_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(
                {
                    "ts_utc": datetime.now(timezone.utc).isoformat(),
                    "event_type": event_type,
                    "event_id": payload.get("event_id"),
                    "source": payload.get("source_name", payload.get("source_id")),
                    "accident_type": payload.get("accident_type"),
                    "severity": payload.get("severity_label"),
                    "score": payload.get("severity_score"),
                }
            )
            with p.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception as exc:
            logger.debug("Failed writing alert log: %s", exc)

    @staticmethod
    def _post_webhook(url: str, msg: Dict[str, Any]) -> None:
        try:
            import httpx

            httpx.post(url, json=msg, timeout=5.0)
        except Exception as exc:
            logger.warning("Webhook POST failed: %s", exc)
