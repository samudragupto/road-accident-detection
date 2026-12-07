"""SQLite persistence for confirmed incidents and near-misses."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class IncidentDatabase:
    """Thread-safe SQLite store for incidents and near-misses."""

    def __init__(self, db_path: str | Path = "outputs/incidents.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    event_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    location TEXT NOT NULL,
                    created_utc TEXT NOT NULL,
                    accident_type TEXT NOT NULL,
                    severity_score INTEGER NOT NULL,
                    severity_label TEXT NOT NULL,
                    verified INTEGER,
                    verifier_prob REAL,
                    motion_score REAL NOT NULL,
                    track_ids TEXT NOT NULL,
                    class_names TEXT NOT NULL,
                    cues_json TEXT NOT NULL,
                    snapshot_path TEXT,
                    clip_path TEXT,
                    report_path TEXT,
                    plates_json TEXT,
                    hit_and_run INTEGER DEFAULT 0,
                    hit_and_run_json TEXT
                )
                """
            )
            # Safe migration for existing DBs
            cols = {r[1] for r in conn.execute("PRAGMA table_info(incidents)").fetchall()}
            if "plates_json" not in cols:
                conn.execute("ALTER TABLE incidents ADD COLUMN plates_json TEXT")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS near_misses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id TEXT NOT NULL,
                    created_utc TEXT NOT NULL,
                    ttc_sec REAL NOT NULL,
                    center_x REAL NOT NULL,
                    center_y REAL NOT NULL,
                    track_ids TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def insert_incident(self, record: Dict[str, Any]) -> None:
        created_utc = record.get("created_utc") or datetime.now(timezone.utc).isoformat()
        verified_int = None if record.get("verified") is None else (1 if record["verified"] else 0)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO incidents (
                    event_id, source_id, source_name, location, created_utc,
                    accident_type, severity_score, severity_label,
                    verified, verifier_prob, motion_score,
                    track_ids, class_names, cues_json, snapshot_path, clip_path, plates_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["event_id"],
                    record["source_id"],
                    record.get("source_name", record["source_id"]),
                    record.get("location", "Unknown"),
                    created_utc,
                    record["accident_type"],
                    int(record["severity_score"]),
                    record["severity_label"],
                    verified_int,
                    record.get("verifier_prob"),
                    float(record["motion_score"]),
                    json.dumps(list(record["track_ids"])),
                    json.dumps(list(record["class_names"])),
                    json.dumps(record.get("cues", {})),
                    record.get("snapshot_path"),
                    record.get("clip_path"),
                    json.dumps(record.get("plates", [])),
                ),
            )
            conn.commit()

    def update_clip_path(self, event_id: str, clip_path: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE incidents SET clip_path = ? WHERE event_id = ?", (clip_path, event_id))
            conn.commit()

    def update_report_path(self, event_id: str, report_path: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE incidents SET report_path = ? WHERE event_id = ?", (report_path, event_id))
            conn.commit()

    def update_hit_and_run(self, event_id: str, details: Dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE incidents SET hit_and_run = 1, hit_and_run_json = ? WHERE event_id = ?",
                (json.dumps(details), event_id),
            )
            conn.commit()

    def list_incidents(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM incidents ORDER BY created_utc DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def clear_incidents(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM incidents")
            conn.execute("DELETE FROM near_misses")
            conn.commit()

    def get_incident(self, event_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM incidents WHERE event_id = ?", (event_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def get_stats(self) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
            by_sev = dict(
                conn.execute("SELECT severity_label, COUNT(*) FROM incidents GROUP BY severity_label").fetchall()
            )
            by_type = dict(
                conn.execute("SELECT accident_type, COUNT(*) FROM incidents GROUP BY accident_type").fetchall()
            )
            nm_count = conn.execute("SELECT COUNT(*) FROM near_misses").fetchone()[0]
        return {
            "total_incidents": total,
            "by_severity": by_sev,
            "by_type": by_type,
            "total_near_misses": nm_count,
        }

    def insert_near_miss(self, source_id: str, ttc_sec: float, cx: float, cy: float, track_ids: tuple[int, ...]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO near_misses (source_id, created_utc, ttc_sec, center_x, center_y, track_ids)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (source_id, datetime.now(timezone.utc).isoformat(), float(ttc_sec), float(cx), float(cy), json.dumps(list(track_ids))),
            )
            conn.commit()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["track_ids"] = json.loads(d["track_ids"])
        d["class_names"] = json.loads(d["class_names"])
        d["cues"] = json.loads(d.pop("cues_json"))
        d["verified"] = None if d["verified"] is None else bool(d["verified"])
        d["hit_and_run"] = bool(d["hit_and_run"])
        d["plates"] = json.loads(d.pop("plates_json")) if d.get("plates_json") else []
        d["hit_and_run_details"] = json.loads(d.pop("hit_and_run_json")) if d.get("hit_and_run_json") else None
        return d
